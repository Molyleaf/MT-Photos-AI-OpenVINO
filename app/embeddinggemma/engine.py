from __future__ import annotations

import asyncio
import logging
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
from tokenizers import Tokenizer

from app.config import (
    DEFAULT_OPENAI_TEXT_CONTEXT_LENGTH,
    DEFAULT_OPENAI_TEXT_PROMPT_PREFIX,
    DEFAULT_TEXT_CONTEXT_LENGTH,
    DEFAULT_TEXT_MAX_BATCH_TOKENS,
    EMBEDDING_DIMS,
    LOG_NAMESPACE,
    detect_cpu_avx512_vnni,
    detect_effective_cpu_count,
)

from .preprocess import (
    DEFAULT_EOS_TOKEN_ID,
    EmbeddingGemma2SpecialTokens,
    build_image_prompt_ids,
    format_query_text,
    l2_normalize_embedding,
    load_special_tokens,
    preprocess_image,
    resolve_model_files,
    truncate_token_ids,
)
from .rope_patch import ensure_rope_position_ids_patched

LOG = logging.getLogger(f"{LOG_NAMESPACE}.embeddinggemma")
_EMPTY_FEATURES = np.zeros((0, 512), dtype=np.float32)
# Sequences at or above this token length saturate CPU L2 cache and run faster at bs=1
# across all parallel streams with zero padding overhead (verified via CPU profiling).
_MULTI_STREAM_DIRECT_SEQ_LEN = 96


def _build_openvino_cpu_config(
    core: ov.Core,
    *,
    num_streams: int,
    num_threads: int,
) -> dict[str, Any]:
    """
    Build an accuracy-verified OpenVINO CPU config.
    NOTE: Do NOT enable CPU_DENORMALS_OPTIMIZATION (FTZ/DAZ corrupts multimodal image fusion
    under OpenVINO 2026.5 LATENCY mode: cosine drops from 0.99999 to 0.7567).
    Leaving NUM_STREAMS=AUTO without forcing hyper-threading lets OpenVINO's NUMA-aware
    scheduler replicate read-only weights per NUMA node and pin each stream within one node.
    """
    supported: set[str] = set()
    try:
        supported = set(core.get_property("CPU", "SUPPORTED_PROPERTIES"))
    except Exception:
        pass

    def _put(cfg: dict[str, Any], key: str, value: Any) -> None:
        if not supported or key in supported:
            cfg[key] = value

    ov_cfg: dict[str, Any] = {}
    if num_streams == 1:
        _put(ov_cfg, "PERFORMANCE_HINT", "LATENCY")
        effective_threads = num_threads if num_threads > 0 else detect_effective_cpu_count()
        _put(ov_cfg, "INFERENCE_NUM_THREADS", str(effective_threads))
    else:
        _put(ov_cfg, "PERFORMANCE_HINT", "THROUGHPUT")
        _put(ov_cfg, "NUM_STREAMS", str(num_streams) if num_streams > 0 else "AUTO")
        if num_threads > 0:
            _put(ov_cfg, "INFERENCE_NUM_THREADS", str(num_threads))

    _put(ov_cfg, "EXECUTION_MODE_HINT", "PERFORMANCE")
    return ov_cfg


class AsyncOVInferPool:
    """
    Non-blocking multi-stream double-buffered OpenVINO InferRequest pool backed by native
    start_async() + C++ completion callbacks (zero polling, zero event-loop stall).
    """

    def __init__(
        self,
        compiled_model: ov.CompiledModel,
        *,
        name: str,
        num_requests: int | None = None,
        pipeline_depth_multiplier: int = 2,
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
        self.num_streams = optimal_nireq
        mult = max(1, int(pipeline_depth_multiplier))
        default_nreq = optimal_nireq * mult if optimal_nireq > 1 else optimal_nireq
        self.num_requests = max(1, int(num_requests) if num_requests else default_nreq)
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

    def has_idle_stream(self) -> bool:
        """Return True when fewer requests are in-flight than available execution streams."""
        if self._queue is None:
            return True
        inflight = self.num_requests - self._queue.qsize()
        return inflight < self.num_streams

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
    dimensions: int | None = None


class _ContinuousTextBatcher:
    """
    vLLM-style continuous micro-batching scheduler for text embeddings.
    Fires immediately when idle; groups concurrent bursts up to `max_batch_size`
    and `max_batch_tokens` within `batch_wait_seconds`, dispatching across all
    shared OpenVINO streams while preventing full-attention memory spikes on long inputs.
    """

    def __init__(
        self,
        model_pool: AsyncOVInferPool,
        tokenizer: Tokenizer,
        *,
        prompt_prefix: str,
        text_context_length: int = DEFAULT_TEXT_CONTEXT_LENGTH,
        eos_token_id: int = DEFAULT_EOS_TOKEN_ID,
        max_batch_size: int = 16,
        max_batch_tokens: int = DEFAULT_TEXT_MAX_BATCH_TOKENS,
        batch_wait_seconds: float = 0.002,
    ) -> None:
        self._model_pool = model_pool
        self._tokenizer = tokenizer
        self._prompt_prefix = prompt_prefix
        self._text_context_length = max(1, text_context_length)
        self._eos_token_id = eos_token_id
        self._max_batch_size = max(1, max_batch_size)
        self._max_batch_tokens = max(512, max_batch_tokens)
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

    async def encode_ids(
        self,
        ids: list[int],
        *,
        dimensions: int | None = None,
    ) -> list[float]:
        if self._stopped:
            raise RuntimeError("EmbeddingGemma 2 text scheduler has been stopped.")
        if not ids:
            raise ValueError("Token ID sequence must not be empty.")
        if self._worker_task is None or self._worker_task.done():
            self.start()
        loop = asyncio.get_running_loop()
        future: asyncio.Future[list[float]] = loop.create_future()
        await self._queue.put(
            _TextBatchItem(
                ids=ids,
                attention_mask=[1] * len(ids),
                future=future,
                dimensions=dimensions,
            )
        )
        return await future

    async def encode(self, text: str) -> list[float]:
        encoded = self._tokenizer.encode(format_query_text(text, self._prompt_prefix))
        ids = truncate_token_ids(
            list(encoded.ids),
            max_length=self._text_context_length,
            eos_token_id=self._eos_token_id,
        )
        return await self.encode_ids(ids)

    async def _scheduler_loop(self) -> None:
        num_streams = max(1, int(getattr(self._model_pool, "num_streams", 1)))
        has_idle_fn = getattr(self._model_pool, "has_idle_stream", None)
        short_batch_cap = min(self._max_batch_size, 4 if num_streams >= 4 else self._max_batch_size)
        pending: _TextBatchItem | None = None

        while True:
            if pending is not None:
                first = pending
                pending = None
            else:
                first = await self._queue.get()
            if first is None:
                break

            first_len = len(first.ids)
            # On multi-stream CPU engines, medium/long sequences run fastest at bs=1 across all
            # streams (higher L2 cache locality, zero padding waste, better work-stealing).
            if num_streams >= 2 and first_len >= _MULTI_STREAM_DIRECT_SEQ_LEN:
                self._dispatch([first])
                continue

            batch = [first]
            batch_max_len = first_len
            budget_full = batch_max_len >= self._max_batch_tokens

            # Compute stream-fair batch target so concurrent bursts saturate ALL streams
            # instead of piling into a single large batch on 1 stream.
            queued = self._queue.qsize()
            if num_streams >= 2:
                fair_cap = max(1, math.ceil((1 + queued) / num_streams))
                target_max_batch = min(short_batch_cap, fair_cap)
            else:
                target_max_batch = self._max_batch_size

            while not budget_full and len(batch) < target_max_batch:
                try:
                    nxt = self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if nxt is None:
                    self._dispatch(batch)
                    return
                if num_streams >= 2 and len(nxt.ids) >= _MULTI_STREAM_DIRECT_SEQ_LEN:
                    pending = nxt
                    budget_full = True
                    break
                candidate_max_len = max(batch_max_len, len(nxt.ids))
                if (len(batch) + 1) * candidate_max_len <= self._max_batch_tokens:
                    batch.append(nxt)
                    batch_max_len = candidate_max_len
                else:
                    pending = nxt
                    budget_full = True
                    break

            # Only pause to coalesce micro-batches when streams are already busy (zero-wait when idle).
            streams_idle = callable(has_idle_fn) and bool(has_idle_fn())
            wait_batch_cap = short_batch_cap if num_streams >= 2 else self._max_batch_size
            if (
                not budget_full
                and not streams_idle
                and len(batch) < wait_batch_cap
                and self._batch_wait_seconds > 0.0
            ):
                deadline = asyncio.get_running_loop().time() + self._batch_wait_seconds
                while not budget_full and len(batch) < wait_batch_cap:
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
                    if num_streams >= 2 and len(nxt.ids) >= _MULTI_STREAM_DIRECT_SEQ_LEN:
                        pending = nxt
                        budget_full = True
                        break
                    candidate_max_len = max(batch_max_len, len(nxt.ids))
                    if (len(batch) + 1) * candidate_max_len <= self._max_batch_tokens:
                        batch.append(nxt)
                        batch_max_len = candidate_max_len
                    else:
                        pending = nxt
                        budget_full = True
                        break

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
                        l2_normalize_embedding(
                            raw[idx],
                            expected_dim=EMBEDDING_DIMS,
                            target_dim=item.dimensions,
                        )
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
        text_context_length: int = DEFAULT_TEXT_CONTEXT_LENGTH,
        openai_text_prompt_prefix: str = DEFAULT_OPENAI_TEXT_PROMPT_PREFIX,
        openai_text_context_length: int = DEFAULT_OPENAI_TEXT_CONTEXT_LENGTH,
        prefer_int8: bool = True,
        num_streams: int = 0,
        num_threads: int = 0,
        text_max_batch_size: int = 16,
        text_max_batch_tokens: int = DEFAULT_TEXT_MAX_BATCH_TOKENS,
        text_batch_wait_seconds: float = 0.002,
    ) -> None:
        self._model_dir = model_dir
        self._ov_cache_dir = ov_cache_dir
        self._max_soft_tokens = max_soft_tokens
        self._text_prompt_prefix = text_prompt_prefix
        self._text_context_length = max(1, text_context_length)
        self._openai_text_prompt_prefix = openai_text_prompt_prefix
        self._openai_text_context_length = max(1, openai_text_context_length)
        self._prefer_int8 = prefer_int8
        self._num_streams = max(0, num_streams)
        self._num_threads = max(0, num_threads)
        self._text_max_batch_size = max(1, text_max_batch_size)
        self._text_max_batch_tokens = max(512, text_max_batch_tokens)
        self._text_batch_wait_seconds = max(0.0, text_batch_wait_seconds)

        self.has_avx512_vnni = detect_cpu_avx512_vnni()
        self.core: ov.Core | None = None
        self._vision_pool: AsyncOVInferPool | None = None
        self._fusion_pool: AsyncOVInferPool | None = None
        self._tokenizer: Tokenizer | None = None
        self._vocab_size = 262144
        self._special_tokens = EmbeddingGemma2SpecialTokens()
        self._text_batcher: _ContinuousTextBatcher | None = None
        self.summary: dict[str, Any] = {}

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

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

        ov_cfg = _build_openvino_cpu_config(
            core,
            num_streams=self._num_streams,
            num_threads=self._num_threads,
        )

        vision_compiled = core.compile_model(str(vision_path), "CPU", ov_cfg)
        fusion_compiled = core.compile_model(str(patched_model_path), "CPU", ov_cfg)

        self._vision_pool = AsyncOVInferPool(vision_compiled, name="eg2_vision")
        self._fusion_pool = AsyncOVInferPool(fusion_compiled, name="eg2_fusion_text")

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        tokenizer.enable_truncation(
            max_length=max(self._text_context_length, self._openai_text_context_length)
        )
        self._tokenizer = tokenizer
        self._vocab_size = int(tokenizer.get_vocab_size())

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

        actual_threads = self._num_threads
        try:
            actual_threads = int(fusion_compiled.get_property("INFERENCE_NUM_THREADS"))
        except Exception:
            pass

        self.summary = {
            "mode": mode,
            "avx512_vnni": self.has_avx512_vnni,
            "cpu_threads": actual_threads,
            "vision_streams": self._vision_pool.num_streams,
            "vision_nireq": self._vision_pool.num_requests,
            "fusion_text_streams": self._fusion_pool.num_streams,
            "fusion_text_nireq": self._fusion_pool.num_requests,
            "max_soft_tokens": self._max_soft_tokens,
            "text_context_length": self._text_context_length,
            "openai_context_length": self._openai_text_context_length,
            "text_max_batch_size": self._text_max_batch_size,
            "text_max_batch_tokens": self._text_max_batch_tokens,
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
            text_context_length=self._text_context_length,
            eos_token_id=self._special_tokens.eos_token_id,
            max_batch_size=self._text_max_batch_size,
            max_batch_tokens=self._text_max_batch_tokens,
            batch_wait_seconds=self._text_batch_wait_seconds,
        )
        self._text_batcher.start()

    async def encode_text_async(self, text: str) -> list[float]:
        if self._text_batcher is None:
            raise RuntimeError("EmbeddingGemma 2 text scheduler is not initialized.")
        return await self._text_batcher.encode(text)

    async def encode_openai_inputs_async(
        self,
        inputs: list[str] | list[list[int]],
        *,
        dimensions: int | None = None,
    ) -> tuple[list[list[float]], int]:
        """
        Encode OpenAI `/v1/embeddings` inputs (strings or pre-tokenized token ID lists).
        Uses length-sorted dispatch to minimize batch padding waste while preserving input order.
        Returns `(embeddings, total_prompt_tokens)`.
        """
        if self._text_batcher is None or self._tokenizer is None:
            raise RuntimeError("EmbeddingGemma 2 text scheduler is not initialized.")
        if not inputs:
            raise ValueError("inputs must not be empty.")
        if dimensions is not None and (dimensions < 1 or dimensions > EMBEDDING_DIMS):
            raise ValueError(f"dimensions must be between 1 and {EMBEDDING_DIMS}, got {dimensions}.")

        tokenized: list[list[int]] = []
        if isinstance(inputs[0], str):
            if not all(isinstance(item, str) for item in inputs):
                raise ValueError("All items in string embedding input list must be strings.")
            formatted = [
                format_query_text(str(item), self._openai_text_prompt_prefix)
                for item in inputs
            ]
            # Offload large batch tokenization so Rust parallel tokenizers never stall the event loop.
            total_chars = sum(len(text) for text in formatted)
            if len(formatted) >= 16 or total_chars >= 4096:
                encoded_batch = await asyncio.to_thread(self._tokenizer.encode_batch, formatted)
            else:
                encoded_batch = self._tokenizer.encode_batch(formatted)
            for encoded in encoded_batch:
                tokenized.append(
                    truncate_token_ids(
                        list(encoded.ids),
                        max_length=self._openai_text_context_length,
                        eos_token_id=self._special_tokens.eos_token_id,
                    )
                )
        else:
            vocab_size = self._vocab_size
            for item_idx, raw_seq in enumerate(inputs):
                if not isinstance(raw_seq, list) or not raw_seq:
                    raise ValueError(f"input[{item_idx}] token list must not be empty.")
                seq: list[int] = []
                for token_id in raw_seq:
                    if isinstance(token_id, bool) or not isinstance(token_id, int):
                        raise ValueError(f"input[{item_idx}] contains non-integer token ID.")
                    if token_id < 0 or token_id >= vocab_size:
                        raise ValueError(
                            f"Token ID {token_id} in input[{item_idx}] is out of vocabulary range [0, {vocab_size - 1}]."
                        )
                    seq.append(token_id)
                tokenized.append(
                    truncate_token_ids(
                        seq,
                        max_length=self._openai_text_context_length,
                        eos_token_id=self._special_tokens.eos_token_id,
                    )
                )

        prompt_tokens = sum(len(seq) for seq in tokenized)
        if len(tokenized) == 1:
            emb = await self._text_batcher.encode_ids(tokenized[0], dimensions=dimensions)
            return [emb], prompt_tokens

        # Longest-Job-First (LJF) dispatch across parallel streams eliminates tail stragglers
        # on mixed-length batches and heterogeneous P/E-core CPUs while keeping output order intact.
        order = sorted(range(len(tokenized)), key=lambda i: len(tokenized[i]), reverse=True)
        sorted_embeddings = await asyncio.gather(
            *(
                self._text_batcher.encode_ids(tokenized[idx], dimensions=dimensions)
                for idx in order
            )
        )
        restored: list[list[float]] = [[] for _ in range(len(tokenized))]
        for pos, orig_idx in enumerate(order):
            restored[orig_idx] = sorted_embeddings[pos]
        return restored, prompt_tokens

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
