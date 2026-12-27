from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
from tokenizers import Tokenizer

from app.config import EMBEDDING_DIMS, LOG_NAMESPACE, detect_cpu_avx512_vnni

from .preprocess import (
    EmbeddingGemma2SpecialTokens,
    build_image_prompt_ids,
    format_query_text,
    l2_normalize_embedding,
    load_special_tokens,
    preprocess_image,
    resolve_model_files,
)
from .rope_patch import ensure_rope_position_ids_patched

LOG = logging.getLogger(f"{LOG_NAMESPACE}.embeddinggemma")
_EMPTY_FEATURES = np.zeros((0, 512), dtype=np.float32)


class AsyncOVInferPool:
    """
    Non-blocking multi-stream OpenVINO InferRequest pool backed by native
    start_async() + C++ completion callbacks (zero polling, zero event-loop stall).
    """

    def __init__(
        self,
        compiled_model: ov.CompiledModel,
        *,
        name: str,
        num_requests: int | None = None,
    ) -> None:
        self.name = name
        self.compiled_model = compiled_model
        optimal_nireq = 1
        try:
            optimal_nireq = max(
                1, int(compiled_model.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS"))
            )
        except Exception:
            pass
        self.num_requests = max(1, int(num_requests) if num_requests else optimal_nireq)
        self._input_index_by_name: dict[str, int] = {
            port.get_any_name(): idx for idx, port in enumerate(compiled_model.inputs)
        }
        self._output_index_by_name: dict[str, int] = {}
        for idx, port in enumerate(compiled_model.outputs):
            try:
                self._output_index_by_name[port.get_any_name()] = idx
            except Exception:
                pass
        self._requests: list[ov.InferRequest] = [
            compiled_model.create_infer_request() for _ in range(self.num_requests)
        ]
        self._queue: asyncio.Queue[ov.InferRequest] | None = None
        self._bound_loop: asyncio.AbstractEventLoop | None = None
        self._sync_lock = threading.Lock()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        if self._queue is not None and self._bound_loop is loop:
            return
        self._bound_loop = loop
        queue: asyncio.Queue[ov.InferRequest] = asyncio.Queue(maxsize=self.num_requests)
        for req in self._requests:
            queue.put_nowait(req)
        self._queue = queue

    def _ensure_queue(self) -> tuple[asyncio.AbstractEventLoop, asyncio.Queue[ov.InferRequest]]:
        loop = asyncio.get_running_loop()
        if self._queue is None or self._bound_loop is not loop:
            self.bind_loop(loop)
        assert self._queue is not None
        return loop, self._queue

    def _resolve_output_index(self, preferred_output: str | None, fallback_index: int) -> int:
        if preferred_output and preferred_output in self._output_index_by_name:
            return self._output_index_by_name[preferred_output]
        return fallback_index

    async def infer_async(
        self,
        feed_by_name: dict[str, np.ndarray],
        *,
        preferred_output: str | None = None,
        fallback_output_index: int = 0,
    ) -> np.ndarray:
        loop, queue = self._ensure_queue()
        request = await queue.get()
        future: asyncio.Future[np.ndarray] = loop.create_future()
        out_idx = self._resolve_output_index(preferred_output, fallback_output_index)
        pinned_buffers: list[np.ndarray] = []

        def _finish(result: np.ndarray | None, exc: BaseException | None) -> None:
            queue.put_nowait(request)
            if future.done():
                return
            if exc is not None:
                future.set_exception(exc)
            else:
                assert result is not None
                future.set_result(result)

        def _on_complete(_userdata: Any) -> None:
            try:
                data = np.array(request.get_output_tensor(out_idx).data, copy=True)
            except BaseException as exc:
                loop.call_soon_threadsafe(_finish, None, exc)
            else:
                del pinned_buffers[:]
                loop.call_soon_threadsafe(_finish, data, None)

        try:
            for input_name, port_idx in self._input_index_by_name.items():
                if input_name not in feed_by_name:
                    raise KeyError(
                        f"Missing input {input_name!r} for {self.name}; provided={sorted(feed_by_name)}"
                    )
                buf = np.ascontiguousarray(feed_by_name[input_name])
                pinned_buffers.append(buf)
                request.set_input_tensor(port_idx, ov.Tensor(buf, shared_memory=True))
            request.set_callback(_on_complete, None)
            request.start_async()
        except BaseException:
            queue.put_nowait(request)
            raise

        return await future

    def infer_sync(
        self,
        feed_by_name: dict[str, np.ndarray],
        *,
        preferred_output: str | None = None,
        fallback_output_index: int = 0,
    ) -> np.ndarray:
        out_idx = self._resolve_output_index(preferred_output, fallback_output_index)
        with self._sync_lock:
            request = self._requests[0]
            for input_name, port_idx in self._input_index_by_name.items():
                buf = np.ascontiguousarray(feed_by_name[input_name])
                request.set_input_tensor(port_idx, ov.Tensor(buf, shared_memory=True))
            request.infer()
            return np.array(request.get_output_tensor(out_idx).data, copy=True)


@dataclass(slots=True)
class _TextBatchItem:
    ids: list[int]
    attention_mask: list[int]
    future: asyncio.Future[list[float]]


class _ContinuousTextBatcher:
    """
    vLLM-style continuous micro-batching scheduler for text embeddings.
    Fires immediately when idle; groups concurrent bursts up to `max_batch_size`
    within `batch_wait_seconds` and dispatches across all shared OpenVINO streams.
    """

    def __init__(
        self,
        model_pool: AsyncOVInferPool,
        tokenizer: Tokenizer,
        *,
        prompt_prefix: str,
        max_batch_size: int = 16,
        batch_wait_seconds: float = 0.002,
    ) -> None:
        self._model_pool = model_pool
        self._tokenizer = tokenizer
        self._prompt_prefix = prompt_prefix
        self._max_batch_size = max(1, max_batch_size)
        self._batch_wait_seconds = max(0.0, batch_wait_seconds)
        self._queue: asyncio.Queue[_TextBatchItem | None] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._inflight: set[asyncio.Task[None]] = set()
        self._stopped = False

    def start(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            return
        self._stopped = False
        self._worker_task = asyncio.create_task(self._scheduler_loop(), name="eg2-text-batcher")

    async def stop(self) -> None:
        self._stopped = True
        if self._worker_task is not None and not self._worker_task.done():
            await self._queue.put(None)
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        if self._inflight:
            await asyncio.gather(*list(self._inflight), return_exceptions=True)
        self._worker_task = None

    async def encode(self, text: str) -> list[float]:
        if self._stopped:
            raise RuntimeError("EmbeddingGemma 2 text scheduler has been stopped.")
        if self._worker_task is None or self._worker_task.done():
            self.start()
        encoded = self._tokenizer.encode(format_query_text(text, self._prompt_prefix))
        loop = asyncio.get_running_loop()
        future: asyncio.Future[list[float]] = loop.create_future()
        await self._queue.put(
            _TextBatchItem(
                ids=list(encoded.ids),
                attention_mask=list(encoded.attention_mask),
                future=future,
            )
        )
        return await future

    async def _scheduler_loop(self) -> None:
        while True:
            first = await self._queue.get()
            if first is None:
                break
            batch = [first]
            while len(batch) < self._max_batch_size:
                try:
                    nxt = self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if nxt is None:
                    self._dispatch(batch)
                    return
                batch.append(nxt)

            if len(batch) < self._max_batch_size and self._batch_wait_seconds > 0.0:
                deadline = asyncio.get_running_loop().time() + self._batch_wait_seconds
                while len(batch) < self._max_batch_size:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0.0:
                        break
                    try:
                        nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    except TimeoutError:
                        break
                    if nxt is None:
                        self._dispatch(batch)
                        return
                    batch.append(nxt)

            self._dispatch(batch)

    def _dispatch(self, batch: list[_TextBatchItem]) -> None:
        task = asyncio.create_task(self._run_batch(batch))
        self._inflight.add(task)
        task.add_done_callback(self._inflight.discard)

    async def _run_batch(self, batch: list[_TextBatchItem]) -> None:
        try:
            max_len = max(len(item.ids) for item in batch)
            batch_size = len(batch)
            input_ids = np.zeros((batch_size, max_len), dtype=np.int64)
            attention_mask = np.zeros((batch_size, max_len), dtype=np.int64)
            for idx, item in enumerate(batch):
                seq_len = len(item.ids)
                input_ids[idx, :seq_len] = item.ids
                attention_mask[idx, :seq_len] = item.attention_mask

            raw = await self._model_pool.infer_async(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "image_features": _EMPTY_FEATURES,
                    "video_features": _EMPTY_FEATURES,
                    "audio_features": _EMPTY_FEATURES,
                },
                preferred_output="sentence_embedding",
                fallback_output_index=1,
            )
            if raw.ndim == 1:
                raw = raw.reshape(1, -1)
            for idx, item in enumerate(batch):
                if not item.future.done():
                    item.future.set_result(
                        l2_normalize_embedding(raw[idx], expected_dim=EMBEDDING_DIMS)
                    )
        except BaseException as exc:
            for item in batch:
                if not item.future.done():
                    item.future.set_exception(exc)


class EmbeddingGemmaEngine:
    """
    Permanent-resident pure-CPU EmbeddingGemma 2 engine (AVX-512 VNNI / MatMulNBits).
    Shares a single compiled fusion/text backbone across /clip/img and /clip/txt.
    """

    def __init__(
        self,
        *,
        model_dir: Path,
        ov_cache_dir: Path,
        max_soft_tokens: int = 280,
        text_prompt_prefix: str = "task: search result | query: ",
        text_context_length: int = 512,
        prefer_int8: bool = True,
        num_streams: int = 2,
        text_max_batch_size: int = 16,
        text_batch_wait_seconds: float = 0.002,
    ) -> None:
        self._model_dir = model_dir
        self._ov_cache_dir = ov_cache_dir
        self._max_soft_tokens = max_soft_tokens
        self._text_prompt_prefix = text_prompt_prefix
        self._text_context_length = text_context_length
        self._prefer_int8 = prefer_int8
        self._num_streams = max(0, num_streams)
        self._text_max_batch_size = max(1, text_max_batch_size)
        self._text_batch_wait_seconds = max(0.0, text_batch_wait_seconds)

        self.has_avx512_vnni = detect_cpu_avx512_vnni()
        self.core: ov.Core | None = None
        self._vision_pool: AsyncOVInferPool | None = None
        self._fusion_pool: AsyncOVInferPool | None = None
        self._tokenizer: Tokenizer | None = None
        self._special_tokens = EmbeddingGemma2SpecialTokens()
        self._text_batcher: _ContinuousTextBatcher | None = None
        self.summary: dict[str, Any] = {}

    def load(self, *, prewarm: bool = True) -> dict[str, Any]:
        files = resolve_model_files(self._model_dir)
        if self._prefer_int8 and files["vision_int8"].is_file() and files["model_int8"].is_file():
            vision_path, model_path, mode = files["vision_int8"], files["model_int8"], "cpu_int8"
        elif files["vision_fp16"].is_file() and files["model_fp16"].is_file():
            vision_path, model_path, mode = files["vision_fp16"], files["model_fp16"], "cpu_fp16"
        else:
            raise FileNotFoundError(
                f"EmbeddingGemma 2 ONNX pair not found under {self._model_dir}"
            )
        tokenizer_path = files["tokenizer"]
        if not tokenizer_path.is_file():
            raise FileNotFoundError(
                f"EmbeddingGemma 2 tokenizer.json not found under {self._model_dir}"
            )

        self._special_tokens = load_special_tokens(self._model_dir)
        patched_model_path = ensure_rope_position_ids_patched(
            model_path,
            cache_dir=self._ov_cache_dir,
        )

        # Do NOT enable OpenVINO CPU .blob CACHE_DIR for MatMulNBits quantized ONNX:
        # OpenVINO 2026.5 CPU blob deserialization corrupts MatMulNBits weights on 2nd load.
        core = ov.Core()
        self.core = core

        ov_cfg: dict[str, Any] = {"PERFORMANCE_HINT": "THROUGHPUT"}
        if self._num_streams > 0:
            ov_cfg["NUM_STREAMS"] = str(self._num_streams)

        vision_compiled = core.compile_model(str(vision_path), "CPU", ov_cfg)
        fusion_compiled = core.compile_model(str(patched_model_path), "CPU", ov_cfg)

        self._vision_pool = AsyncOVInferPool(vision_compiled, name="eg2_vision")
        self._fusion_pool = AsyncOVInferPool(fusion_compiled, name="eg2_fusion_text")

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        tokenizer.enable_truncation(max_length=self._text_context_length)
        self._tokenizer = tokenizer

        if prewarm:
            dummy_img = np.zeros((240, 320, 3), dtype=np.uint8)
            pre = preprocess_image(dummy_img, max_soft_tokens=self._max_soft_tokens)
            feat = self._vision_pool.infer_sync(
                {"pixel_values": pre.pixel_values, "pixel_position_ids": pre.pixel_position_ids},
                preferred_output="image_features",
            )
            ids, am = build_image_prompt_ids(pre.num_soft_tokens, self._special_tokens)
            self._fusion_pool.infer_sync(
                {
                    "input_ids": ids,
                    "attention_mask": am,
                    "image_features": np.ascontiguousarray(feat, dtype=np.float32),
                    "video_features": _EMPTY_FEATURES,
                    "audio_features": _EMPTY_FEATURES,
                },
                preferred_output="sentence_embedding",
                fallback_output_index=1,
            )
            enc = tokenizer.encode(format_query_text("warmup", self._text_prompt_prefix))
            self._fusion_pool.infer_sync(
                {
                    "input_ids": np.array([enc.ids], dtype=np.int64),
                    "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
                    "image_features": _EMPTY_FEATURES,
                    "video_features": _EMPTY_FEATURES,
                    "audio_features": _EMPTY_FEATURES,
                },
                preferred_output="sentence_embedding",
                fallback_output_index=1,
            )

        self.summary = {
            "mode": mode,
            "avx512_vnni": self.has_avx512_vnni,
            "vision_nireq": self._vision_pool.num_requests,
            "fusion_text_nireq": self._fusion_pool.num_requests,
            "max_soft_tokens": self._max_soft_tokens,
            "text_max_batch_size": self._text_max_batch_size,
        }
        LOG.info("Resident EmbeddingGemma 2 ready: %s", self.summary)
        return dict(self.summary)

    def start_async_schedulers(self, loop: asyncio.AbstractEventLoop) -> None:
        assert self._vision_pool is not None and self._fusion_pool is not None and self._tokenizer is not None
        self._vision_pool.bind_loop(loop)
        self._fusion_pool.bind_loop(loop)
        self._text_batcher = _ContinuousTextBatcher(
            self._fusion_pool,
            self._tokenizer,
            prompt_prefix=self._text_prompt_prefix,
            max_batch_size=self._text_max_batch_size,
            batch_wait_seconds=self._text_batch_wait_seconds,
        )
        self._text_batcher.start()

    async def encode_text_async(self, text: str) -> list[float]:
        if self._text_batcher is None:
            raise RuntimeError("EmbeddingGemma 2 text scheduler is not initialized.")
        return await self._text_batcher.encode(text)

    async def encode_image_async(
        self,
        image: np.ndarray,
        *,
        preprocess_executor: ThreadPoolExecutor,
    ) -> list[float]:
        if self._vision_pool is None or self._fusion_pool is None:
            raise RuntimeError("EmbeddingGemma 2 vision runtime is not initialized.")
        loop = asyncio.get_running_loop()
        pre = await loop.run_in_executor(
            preprocess_executor,
            lambda: preprocess_image(image, max_soft_tokens=self._max_soft_tokens),
        )
        image_features = await self._vision_pool.infer_async(
            {
                "pixel_values": pre.pixel_values,
                "pixel_position_ids": pre.pixel_position_ids,
            },
            preferred_output="image_features",
            fallback_output_index=0,
        )
        input_ids, attention_mask = build_image_prompt_ids(
            pre.num_soft_tokens,
            self._special_tokens,
        )
        sentence_embedding = await self._fusion_pool.infer_async(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "image_features": np.ascontiguousarray(image_features, dtype=np.float32),
                "video_features": _EMPTY_FEATURES,
                "audio_features": _EMPTY_FEATURES,
            },
            preferred_output="sentence_embedding",
            fallback_output_index=1,
        )
        return l2_normalize_embedding(sentence_embedding, expected_dim=EMBEDDING_DIMS)

    async def shutdown(self) -> None:
        if self._text_batcher is not None:
            await self._text_batcher.stop()
            self._text_batcher = None
        self._vision_pool = None
        self._fusion_pool = None
        self._tokenizer = None
        self.core = None
