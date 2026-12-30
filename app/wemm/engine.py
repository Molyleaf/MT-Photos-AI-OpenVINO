"""WeMM-Embedding-2B OpenVINO permanent-resident engine (512d MRL, branchless Block-Schur INT8_ASYM, AUTO Intel GPU/CPU, 2x24C NUMA optimized)."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")

import numpy as np
import openvino as ov
from tokenizers import Tokenizer

from app.config import (
    DEFAULT_EMBEDDING_DEVICE,
    DEFAULT_EMBEDDING_MAX_PIXELS,
    DEFAULT_EMBEDDING_MIN_PIXELS,
    DEFAULT_OPENAI_TEXT_CONTEXT_LENGTH,
    DEFAULT_OPENAI_TEXT_PROMPT_PREFIX,
    DEFAULT_TEXT_CONTEXT_LENGTH,
    DEFAULT_TEXT_MAX_BATCH_TOKENS,
    DEFAULT_TEXT_PROMPT_PREFIX,
    EMBEDDING_DIMS,
    LOG_NAMESPACE,
    detect_cpu_avx512_vnni,
    detect_effective_cpu_count,
    detect_numa_node_count,
)

from .preprocess import (
    DEFAULT_EMBEDDING_TOKEN_ID,
    DEFAULT_PAD_TOKEN_ID,
    WeMMConfig,
    WeMMSpecialTokens,
    build_image_prompt_ids,
    build_text_3d_position_ids,
    l2_normalize_embedding,
    load_wemm_config,
    load_wemm_tokenizer,
    preprocess_image,
    render_user_text,
    resolve_wemm_model_files,
    truncate_token_ids,
)

LOG = logging.getLogger(f"{LOG_NAMESPACE}.wemm")

# Medium/long sequences run faster at bs=1 across parallel streams with zero padding overhead.
_MULTI_STREAM_DIRECT_SEQ_LEN = 96
# Sequences longer than this threshold route through a dedicated isolated InferRequest on CPU
# so occasional multi-thousand-token documents never permanently bloat scratch memory across all streams.
_LONG_SEQ_ISOLATION_THRESHOLD = 512


def plan_cpu_embedding_streams(cpu_count: int, numa_nodes: int) -> int:
    """
    NUMA-aware safe CPU stream planner for WeMM-Embedding-2B (18x GatedDeltaNet + 6x FullAttn).
    Caps default streams at min(numa_nodes * 4, max(2, cpu_count // 6)) so dual-socket 2x24C (2 NUMA)
    stays within 4..8 streams, saturating both sockets without GDN scratch memory explosion.
    """
    eff_cpus = max(1, int(cpu_count))
    eff_numa = max(1, int(numa_nodes))
    if eff_cpus < 4:
        return 1
    return max(2, min(eff_numa * 4, max(2, eff_cpus // 6)))


def _find_intel_gpu_device(core: ov.Core) -> str | None:
    """Return preferred Intel GPU device name (e.g. 'GPU.0'), ignoring NVIDIA/AMD OpenCL GPUs."""
    integrated: list[str] = []
    discrete_intel: list[str] = []
    for dev in core.available_devices:
        if not dev.startswith("GPU"):
            continue
        try:
            full_name = str(core.get_property(dev, "FULL_DEVICE_NAME"))
        except Exception:
            continue
        if "intel" not in full_name.lower():
            continue
        dev_type_str = ""
        try:
            dev_type_str = str(core.get_property(dev, "DEVICE_TYPE")).upper()
        except Exception:
            pass
        if "INTEGRATED" in dev_type_str:
            integrated.append(dev)
        else:
            discrete_intel.append(dev)
    if integrated:
        return sorted(integrated)[0]
    if discrete_intel:
        return sorted(discrete_intel)[0]
    return None


def resolve_openvino_device(core: ov.Core, requested: str) -> tuple[str, bool, str | None]:
    """
    Resolve OpenVINO compile target from user configuration.
    Returns `(compile_device_spec, uses_intel_gpu, detected_intel_gpu)`.
    - When `requested` is "AUTO" (default):
        - If an Intel GPU is present, bind `AUTO:<intel_gpu>,CPU` (avoids non-Intel dGPUs such as NVIDIA).
        - Otherwise fall back directly to `CPU` (optimal for dual-socket Xeon servers without /dev/dri).
    - Explicit values (`CPU`, `GPU`, `GPU.0`, `AUTO:GPU.0,CPU`, etc.) are respected verbatim.
    """
    raw = str(requested or DEFAULT_EMBEDDING_DEVICE).strip()
    upper = raw.upper()
    intel_gpu = _find_intel_gpu_device(core)

    if not upper or upper == "AUTO":
        if intel_gpu:
            return f"AUTO:{intel_gpu},CPU", True, intel_gpu
        return "CPU", False, None

    if upper == "GPU":
        if intel_gpu:
            return intel_gpu, True, intel_gpu
        return "GPU", True, None

    uses_gpu = "GPU" in upper
    return raw, uses_gpu, intel_gpu if uses_gpu else None


def _build_compile_config(
    core: ov.Core,
    *,
    device_spec: str,
    uses_gpu: bool,
    role: str,
    num_streams: int,
    num_threads: int,
    cpu_count: int,
    numa_nodes: int,
    gpu_cache_dir: Path | None,
) -> tuple[dict[str, Any], str]:
    """
    Build verified OpenVINO compile config & effective precision label enforcing:
      - Backbone precision is HARD-LOCKED to 'f32' on ALL devices (18x GDN requires float32, 0 NaN).
      - Vision precision is 'f16' on Intel GPU (4.3x speedup, 0 NaN), and 'f32' on CPU (works around
        OpenVINO 2026.5 CPU plugin multi-stream NUM_STREAMS>=2 + f16 All-NaN bug and preserves 14/14 accuracy).
      - Under AUTO:<intel_gpu>,CPU, disables startup CPU fallback (saves duplicate RAM & guarantees
        deterministic GPU execution) while passing per-device DEVICE_PROPERTIES so any runtime CPU
        fallback remains strictly f32.
      - NEVER enables CPU_DENORMALS_OPTIMIZATION.
      - Enables CACHE_DIR only on Intel GPU path; keeps CPU .blob caching disabled.
    """
    if role not in {"vision", "backbone"}:
        raise ValueError(f"Unsupported model role={role!r}; expected 'vision' or 'backbone'.")

    if uses_gpu:
        gpu_prec = "f16" if role == "vision" else "f32"
        cfg: dict[str, Any] = {
            "PERFORMANCE_HINT": "LATENCY" if num_streams == 1 else "THROUGHPUT",
        }
        if device_spec.upper().startswith("AUTO"):
            cfg["ENABLE_STARTUP_FALLBACK"] = False
            cfg["DEVICE_PROPERTIES"] = {
                "GPU": {"INFERENCE_PRECISION_HINT": gpu_prec},
                "CPU": {"INFERENCE_PRECISION_HINT": "f32"},
            }
        else:
            cfg["INFERENCE_PRECISION_HINT"] = gpu_prec
        if gpu_cache_dir is not None:
            gpu_cache_dir.mkdir(parents=True, exist_ok=True)
            cfg["CACHE_DIR"] = str(gpu_cache_dir.resolve())
        return cfg, gpu_prec

    # Pure CPU path (e.g. dual-socket 2x24C / 2 NUMA):
    # Both vision and backbone run strictly at f32 on CPU (avoids OpenVINO 2026.5 CPU multi-stream
    # f16 NaN bug on ViT and preserves full GDN accuracy; INT8_ASYM weights still use AVX-VNNI/VNNI).
    supported: set[str] = set()
    try:
        supported = set(core.get_property("CPU", "SUPPORTED_PROPERTIES"))
    except Exception:
        pass

    cfg = {}

    def _put(key: str, value: Any) -> None:
        if not supported or key in supported:
            cfg[key] = value

    _put("INFERENCE_PRECISION_HINT", "f32")
    if num_streams == 1:
        _put("PERFORMANCE_HINT", "LATENCY")
        _put("NUM_STREAMS", "1")
        effective_threads = num_threads if num_threads > 0 else cpu_count
        _put("INFERENCE_NUM_THREADS", str(effective_threads))
    else:
        planned = num_streams if num_streams > 0 else plan_cpu_embedding_streams(cpu_count, numa_nodes)
        _put("PERFORMANCE_HINT", "THROUGHPUT")
        _put("NUM_STREAMS", str(planned))
        if num_threads > 0:
            _put("INFERENCE_NUM_THREADS", str(num_threads))

    _put("EXECUTION_MODE_HINT", "PERFORMANCE")
    return cfg, "f32"


def _validate_backbone_ir(ov_model: ov.Model) -> dict[str, int]:
    """Assert branchless (If == 0), 18-Loop GDN, and native 512-dim MRL output before compiling."""
    counts = Counter(op.get_type_name() for op in ov_model.get_ops())
    if_count = int(counts.get("If", 0))
    loop_count = int(counts.get("Loop", 0))
    if if_count != 0:
        raise RuntimeError(
            f"WeMM backbone IR validation failed: expected 0 If nodes (branchless), found {if_count}."
        )
    if loop_count != 18:
        raise RuntimeError(
            f"WeMM backbone IR validation failed: expected 18 Loop nodes, found {loop_count}."
        )
    out_pshape = ov_model.outputs[0].get_partial_shape()
    if not (out_pshape.rank.is_static and out_pshape.rank.get_length() == 2 and out_pshape[1].is_static):
        raise RuntimeError(f"WeMM backbone IR output shape must be [B, {EMBEDDING_DIMS}], got {out_pshape}.")
    out_dim = int(out_pshape[1].get_length())
    if out_dim != EMBEDDING_DIMS:
        raise RuntimeError(
            f"WeMM backbone IR output dim must be {EMBEDDING_DIMS} (official 512d MRL), got {out_dim}."
        )
    return {"if_count": if_count, "loop_count": loop_count, "output_dim": out_dim}


class AsyncOVInferPool:
    """
    Non-blocking multi-stream double-buffered OpenVINO InferRequest pool backed by native
    start_async() + C++ completion callbacks, plus an isolated long-sequence request lane
    to prevent occasional long documents from bloating scratch memory across all streams.
    """

    def __init__(
        self,
        compiled_model: ov.CompiledModel,
        *,
        name: str,
        num_requests: int | None = None,
        pipeline_depth_multiplier: int = 2,
        enable_long_seq_lane: bool = False,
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

        self._input_ports: list[tuple[int, frozenset[str]]] = [
            (idx, frozenset(port.get_names())) for idx, port in enumerate(compiled_model.inputs)
        ]
        self._output_index_by_name: dict[str, int] = {}
        for idx, port in enumerate(compiled_model.outputs):
            try:
                for out_name in port.get_names():
                    self._output_index_by_name[out_name] = idx
            except Exception:
                pass

        self._requests: list[ov.InferRequest] = [
            compiled_model.create_infer_request() for _ in range(self.num_requests)
        ]
        self._queue: asyncio.Queue[ov.InferRequest] | None = None
        self._bound_loop: asyncio.AbstractEventLoop | None = None
        self._sync_lock = threading.Lock()
        self._enable_long_seq_lane = enable_long_seq_lane
        self._long_seq_lock: asyncio.Lock | None = None

    def has_idle_stream(self) -> bool:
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
        if self._enable_long_seq_lane:
            self._long_seq_lock = asyncio.Lock()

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

    async def _run_on_request(
        self,
        loop: asyncio.AbstractEventLoop,
        request: ov.InferRequest,
        feed_by_name: dict[str, np.ndarray],
        out_idx: int,
    ) -> np.ndarray:
        future: asyncio.Future[np.ndarray] = loop.create_future()
        pinned_buffers: list[np.ndarray] = []

        def _finish(result: np.ndarray | None, exc: BaseException | None) -> None:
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

        for port_idx, port_names in self._input_ports:
            matched_key = next((k for k in port_names if k in feed_by_name), None)
            if matched_key is None:
                raise KeyError(
                    f"Missing input {sorted(port_names)} for {self.name}; provided={sorted(feed_by_name)}"
                )
            buf = np.ascontiguousarray(feed_by_name[matched_key])
            pinned_buffers.append(buf)
            request.set_input_tensor(port_idx, ov.Tensor(buf, shared_memory=True))
        request.set_callback(_on_complete, None)
        request.start_async()
        return await future

    async def infer_async(
        self,
        feed_by_name: dict[str, np.ndarray],
        *,
        preferred_output: str | None = None,
        fallback_output_index: int = 0,
        isolate_long_seq: bool = False,
    ) -> np.ndarray:
        loop, queue = self._ensure_queue()
        out_idx = self._resolve_output_index(preferred_output, fallback_output_index)

        if isolate_long_seq and self._enable_long_seq_lane and self._long_seq_lock is not None:
            # Use an ephemeral InferRequest serialized by lock so multi-K token scratch buffers
            # are freed immediately upon request completion instead of lingering on pooled streams.
            async with self._long_seq_lock:
                ephemeral_req = self.compiled_model.create_infer_request()
                try:
                    return await self._run_on_request(loop, ephemeral_req, feed_by_name, out_idx)
                finally:
                    del ephemeral_req

        request = await queue.get()
        try:
            return await self._run_on_request(loop, request, feed_by_name, out_idx)
        finally:
            queue.put_nowait(request)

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
            for port_idx, port_names in self._input_ports:
                matched_key = next((k for k in port_names if k in feed_by_name), None)
                if matched_key is None:
                    raise KeyError(
                        f"Missing input {sorted(port_names)} for {self.name}; provided={sorted(feed_by_name)}"
                    )
                buf = np.ascontiguousarray(feed_by_name[matched_key])
                request.set_input_tensor(port_idx, ov.Tensor(buf, shared_memory=True))
            request.infer()
            return np.array(request.get_output_tensor(out_idx).data, copy=True)


@dataclass(slots=True)
class _TextBatchItem:
    ids: list[int]
    future: asyncio.Future[list[float]]
    dimensions: int | None = None


class _ContinuousTextBatcher:
    """
    vLLM-style continuous micro-batching scheduler for WeMM-Embedding-2B text embeddings.
    - Strictly uses right-padding (attention_mask=0, pad_token_id=248044, position_ids=0).
    - Performs on-the-fly uint16 BF16 embedding table lookup (no 1.94 GB FP32 expansion).
    - Dispatches medium/long sequences (>= 96 tokens) at bs=1 across parallel streams with zero padding,
      and routes > 512 token sequences to the CPU isolated long-sequence lane to prevent RSS bloat.
    """

    def __init__(
        self,
        backbone_pool: AsyncOVInferPool,
        tokenizer: Tokenizer,
        embed_table_u16: np.ndarray,
        *,
        prompt_prefix: str = DEFAULT_TEXT_PROMPT_PREFIX,
        text_context_length: int = DEFAULT_TEXT_CONTEXT_LENGTH,
        pad_token_id: int = DEFAULT_PAD_TOKEN_ID,
        embedding_token_id: int = DEFAULT_EMBEDDING_TOKEN_ID,
        max_batch_size: int = 16,
        max_batch_tokens: int = DEFAULT_TEXT_MAX_BATCH_TOKENS,
        batch_wait_seconds: float = 0.002,
        long_seq_threshold: int = _LONG_SEQ_ISOLATION_THRESHOLD,
    ) -> None:
        self._backbone_pool = backbone_pool
        self._tokenizer = tokenizer
        self._embed_table_u16 = embed_table_u16
        self._prompt_prefix = prompt_prefix
        self._text_context_length = max(1, text_context_length)
        self._pad_token_id = pad_token_id
        self._embedding_token_id = embedding_token_id
        self._max_batch_size = max(1, max_batch_size)
        self._max_batch_tokens = max(512, max_batch_tokens)
        self._batch_wait_seconds = max(0.0, batch_wait_seconds)
        self._long_seq_threshold = max(128, long_seq_threshold)
        self._queue: asyncio.Queue[_TextBatchItem | None] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._inflight: set[asyncio.Task[None]] = set()
        self._stopped = False

    def start(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            return
        self._stopped = False
        self._worker_task = asyncio.create_task(self._scheduler_loop(), name="wemm-text-batcher")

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
            raise RuntimeError("WeMM text scheduler has been stopped.")
        if not ids:
            raise ValueError("Token ID sequence must not be empty.")
        if self._worker_task is None or self._worker_task.done():
            self.start()
        loop = asyncio.get_running_loop()
        future: asyncio.Future[list[float]] = loop.create_future()
        await self._queue.put(_TextBatchItem(ids=ids, future=future, dimensions=dimensions))
        return await future

    async def encode(self, text: str) -> list[float]:
        rendered = render_user_text(text, prefix=self._prompt_prefix)
        encoded = self._tokenizer.encode(rendered)
        ids = truncate_token_ids(
            list(encoded.ids),
            max_length=self._text_context_length,
            embedding_token_id=self._embedding_token_id,
        )
        return await self.encode_ids(ids)

    async def _scheduler_loop(self) -> None:
        num_streams = max(1, int(getattr(self._backbone_pool, "num_streams", 1)))
        has_idle_fn = getattr(self._backbone_pool, "has_idle_stream", None)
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
            if first_len > self._long_seq_threshold or (
                num_streams >= 2 and first_len >= _MULTI_STREAM_DIRECT_SEQ_LEN
            ):
                self._dispatch([first])
                continue

            batch = [first]
            batch_max_len = first_len
            budget_full = batch_max_len >= self._max_batch_tokens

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
                nxt_len = len(nxt.ids)
                if nxt_len > self._long_seq_threshold or (
                    num_streams >= 2 and nxt_len >= _MULTI_STREAM_DIRECT_SEQ_LEN
                ):
                    pending = nxt
                    budget_full = True
                    break
                candidate_max_len = max(batch_max_len, nxt_len)
                if (len(batch) + 1) * candidate_max_len <= self._max_batch_tokens:
                    batch.append(nxt)
                    batch_max_len = candidate_max_len
                else:
                    pending = nxt
                    budget_full = True
                    break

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
                    nxt_len = len(nxt.ids)
                    if nxt_len > self._long_seq_threshold or (
                        num_streams >= 2 and nxt_len >= _MULTI_STREAM_DIRECT_SEQ_LEN
                    ):
                        pending = nxt
                        budget_full = True
                        break
                    candidate_max_len = max(batch_max_len, nxt_len)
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

    def _lookup_embeds(self, input_ids: np.ndarray) -> np.ndarray:
        sliced = self._embed_table_u16[input_ids]
        return np.ascontiguousarray((sliced.astype(np.uint32) << 16).view(np.float32))

    async def _run_batch(self, batch: list[_TextBatchItem]) -> None:
        try:
            max_len = max(len(item.ids) for item in batch)
            batch_size = len(batch)
            input_ids = np.full((batch_size, max_len), self._pad_token_id, dtype=np.int64)
            attention_mask = np.zeros((batch_size, max_len), dtype=np.int64)
            for idx, item in enumerate(batch):
                seq_len = len(item.ids)
                input_ids[idx, :seq_len] = item.ids
                attention_mask[idx, :seq_len] = 1

            position_ids = build_text_3d_position_ids(attention_mask)
            inputs_embeds = self._lookup_embeds(input_ids)

            raw = await self._backbone_pool.infer_async(
                {
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                },
                preferred_output="embedding",
                fallback_output_index=0,
                isolate_long_seq=(max_len > self._long_seq_threshold),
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


class WeMMEngine:
    """
    Permanent-resident WeMM-Embedding-2B OpenVINO engine:
      - Official 512-dim MRL native IR output (L2-normalized), supporting further MRL slicing 1..512.
      - Device-aware precision lock: Backbone is hard-locked to f32 on all devices (18x GDN requires fp32);
        Vision Encoder compiles as f16 on Intel GPU (4.3x speedup, 0 NaN) and f32 on CPU (avoids OpenVINO
        2026.5 CPU multi-stream f16 All-NaN bug).
      - AUTO device scheduling: prefers Intel GPU (`AUTO:<intel_gpu>,CPU` with `ENABLE_STARTUP_FALLBACK=False`,
        per-device `DEVICE_PROPERTIES`, and OpenCL disk cache) when available, and seamlessly falls back to
        NUMA-optimized multi-stream CPU (without CPU .blob cache) otherwise.
      - In-place uint16 BF16 embedding table lookup (saves ~1 GB RAM vs full FP32 expansion).
    """

    def __init__(
        self,
        *,
        model_dir: Path,
        ov_cache_dir: Path,
        device: str = DEFAULT_EMBEDDING_DEVICE,
        vision_device: str = "",
        backbone_device: str = "",
        min_pixels: int = DEFAULT_EMBEDDING_MIN_PIXELS,
        max_pixels: int = DEFAULT_EMBEDDING_MAX_PIXELS,
        text_prompt_prefix: str = DEFAULT_TEXT_PROMPT_PREFIX,
        text_context_length: int = DEFAULT_TEXT_CONTEXT_LENGTH,
        openai_text_prompt_prefix: str = DEFAULT_OPENAI_TEXT_PROMPT_PREFIX,
        openai_text_context_length: int = DEFAULT_OPENAI_TEXT_CONTEXT_LENGTH,
        num_streams: int = 0,
        num_threads: int = 0,
        text_max_batch_size: int = 16,
        text_max_batch_tokens: int = DEFAULT_TEXT_MAX_BATCH_TOKENS,
        text_batch_wait_seconds: float = 0.002,
    ) -> None:
        self._model_dir = model_dir
        self._ov_cache_dir = ov_cache_dir
        self._device = device or DEFAULT_EMBEDDING_DEVICE
        self._vision_device_req = vision_device.strip() or self._device
        self._backbone_device_req = backbone_device.strip() or self._device
        self._min_pixels = max(1024, int(min_pixels))
        self._max_pixels = max(self._min_pixels, int(max_pixels))
        self._text_prompt_prefix = text_prompt_prefix
        self._text_context_length = max(1, text_context_length)
        self._openai_text_prompt_prefix = openai_text_prompt_prefix
        self._openai_text_context_length = max(1, openai_text_context_length)
        self._num_streams = max(0, num_streams)
        self._num_threads = max(0, num_threads)
        self._text_max_batch_size = max(1, text_max_batch_size)
        self._text_max_batch_tokens = max(512, text_max_batch_tokens)
        self._text_batch_wait_seconds = max(0.0, text_batch_wait_seconds)

        self.has_avx512_vnni = detect_cpu_avx512_vnni()
        self.core: ov.Core | None = None
        self._vision_pool: AsyncOVInferPool | None = None
        self._backbone_pool: AsyncOVInferPool | None = None
        self._tokenizer: Tokenizer | None = None
        self._embed_table_u16: np.ndarray | None = None
        self._config: WeMMConfig = WeMMConfig()
        self._vocab_size = 248078
        self._text_batcher: _ContinuousTextBatcher | None = None
        self.summary: dict[str, Any] = {}

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def _lookup_embeds(self, input_ids: np.ndarray) -> np.ndarray:
        assert self._embed_table_u16 is not None
        sliced = self._embed_table_u16[input_ids]
        return np.ascontiguousarray((sliced.astype(np.uint32) << 16).view(np.float32))

    def load(self, *, prewarm: bool = True) -> dict[str, Any]:
        files = resolve_wemm_model_files(self._model_dir)
        for key in ("vision_xml", "vision_bin", "backbone_xml", "backbone_bin", "embed_table", "tokenizer"):
            if not files[key].is_file():
                raise FileNotFoundError(
                    f"WeMM-Embedding-2B required artifact {key!r} missing at {files[key]}"
                )

        self._config = load_wemm_config(self._model_dir)
        tokenizer = load_wemm_tokenizer(
            files["tokenizer"],
            max_length=max(self._text_context_length, self._openai_text_context_length),
        )
        self._tokenizer = tokenizer
        self._vocab_size = int(tokenizer.get_vocab_size())

        # Resolve special token IDs dynamically from tokenizer where possible
        tok_prefix_ids = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False).ids
        tok_end_ids = tokenizer.encode("<|im_end|>\n", add_special_tokens=False).ids
        emb_tok_id = tokenizer.token_to_id("<embedding>")
        vis_start_id = tokenizer.token_to_id("<|vision_start|>")
        vis_end_id = tokenizer.token_to_id("<|vision_end|>")
        img_pad_id = tokenizer.token_to_id("<|image_pad|>")
        eos_id = tokenizer.token_to_id("<|endoftext|>")
        if len(tok_prefix_ids) == 3 and len(tok_end_ids) == 2:
            self._config = WeMMConfig(
                patch_size=self._config.patch_size,
                spatial_merge_size=self._config.spatial_merge_size,
                temporal_patch_size=self._config.temporal_patch_size,
                num_grid_per_side=self._config.num_grid_per_side,
                vocab_size=self._vocab_size,
                tokens=WeMMSpecialTokens(
                    eos_token_id=int(eos_id if eos_id is not None else self._config.tokens.eos_token_id),
                    pad_token_id=int(eos_id if eos_id is not None else self._config.tokens.pad_token_id),
                    im_start_token_id=int(tok_prefix_ids[0]),
                    user_token_id=int(tok_prefix_ids[1]),
                    newline_token_id=int(tok_prefix_ids[2]),
                    im_end_token_id=int(tok_end_ids[0]),
                    vision_start_token_id=int(
                        vis_start_id if vis_start_id is not None else self._config.tokens.vision_start_token_id
                    ),
                    vision_end_token_id=int(
                        vis_end_id if vis_end_id is not None else self._config.tokens.vision_end_token_id
                    ),
                    image_token_id=int(
                        img_pad_id if img_pad_id is not None else self._config.tokens.image_token_id
                    ),
                    embedding_token_id=int(
                        emb_tok_id if emb_tok_id is not None else DEFAULT_EMBEDDING_TOKEN_ID
                    ),
                ),
            )

        # Keep BF16 embedding table strictly in uint16 (~969 MB) — never expand to 1.94 GB FP32!
        embed_u16 = np.load(files["embed_table"])
        if embed_u16.dtype != np.uint16 or embed_u16.ndim != 2:
            raise RuntimeError(
                f"Invalid embed_tokens_bf16_u16.npy: expected 2D uint16, got shape={embed_u16.shape} dtype={embed_u16.dtype}"
            )
        self._embed_table_u16 = embed_u16
        self._vocab_size = min(self._vocab_size, int(embed_u16.shape[0]))

        core = ov.Core()
        self.core = core
        cpu_count = detect_effective_cpu_count()
        numa_nodes = detect_numa_node_count()

        vis_dev_spec, vis_uses_gpu, vis_igpu = resolve_openvino_device(core, self._vision_device_req)
        bb_dev_spec, bb_uses_gpu, bb_igpu = resolve_openvino_device(core, self._backbone_device_req)

        # Validate branchless zero-If & 512d MRL IR before compiling
        ov_bb_model = core.read_model(str(files["backbone_xml"]))
        ir_audit = _validate_backbone_ir(ov_bb_model)

        gpu_cache_dir = self._ov_cache_dir / "wemm_gpu"
        vis_cfg, vis_prec = _build_compile_config(
            core,
            device_spec=vis_dev_spec,
            uses_gpu=vis_uses_gpu,
            role="vision",
            num_streams=self._num_streams,
            num_threads=self._num_threads,
            cpu_count=cpu_count,
            numa_nodes=numa_nodes,
            gpu_cache_dir=gpu_cache_dir if vis_uses_gpu else None,
        )
        bb_cfg, bb_prec = _build_compile_config(
            core,
            device_spec=bb_dev_spec,
            uses_gpu=bb_uses_gpu,
            role="backbone",
            num_streams=self._num_streams,
            num_threads=self._num_threads,
            cpu_count=cpu_count,
            numa_nodes=numa_nodes,
            gpu_cache_dir=gpu_cache_dir if bb_uses_gpu else None,
        )

        vision_compiled = core.compile_model(str(files["vision_xml"]), vis_dev_spec, vis_cfg)
        backbone_compiled = core.compile_model(ov_bb_model, bb_dev_spec, bb_cfg)
        del ov_bb_model

        self._vision_pool = AsyncOVInferPool(
            vision_compiled,
            name="wemm_vision",
            pipeline_depth_multiplier=1 if vis_uses_gpu else 2,
        )
        self._backbone_pool = AsyncOVInferPool(
            backbone_compiled,
            name="wemm_backbone",
            pipeline_depth_multiplier=1 if bb_uses_gpu else 2,
            enable_long_seq_lane=(not bb_uses_gpu),
        )

        if prewarm:
            dummy_img = np.zeros((320, 480, 3), dtype=np.uint8)
            pre = preprocess_image(
                dummy_img,
                min_pixels=self._min_pixels,
                max_pixels=self._max_pixels,
                config=self._config,
            )
            img_feats = self._vision_pool.infer_sync(
                {
                    "pixel_values": pre.pixel_values,
                    "interp_indices": pre.interp_indices,
                    "interp_weights": pre.interp_weights,
                    "vision_pos_ids": pre.vision_pos_ids,
                },
                preferred_output="image_embeds",
            )
            img_ids, img_am, img_pos = build_image_prompt_ids(
                pre.grid_h,
                pre.grid_w,
                spatial_merge_size=self._config.spatial_merge_size,
                tokens=self._config.tokens,
            )
            embeds = self._lookup_embeds(img_ids)
            embeds[img_ids == self._config.tokens.image_token_id] = img_feats
            out_img = self._backbone_pool.infer_sync(
                {
                    "inputs_embeds": np.ascontiguousarray(embeds, dtype=np.float32),
                    "attention_mask": img_am,
                    "position_ids": img_pos,
                },
                preferred_output="embedding",
            )
            l2_normalize_embedding(out_img[0], expected_dim=EMBEDDING_DIMS)

            enc = tokenizer.encode(render_user_text("warmup", prefix=self._text_prompt_prefix))
            t_ids = np.array([enc.ids], dtype=np.int64)
            t_am = np.ones_like(t_ids, dtype=np.int64)
            t_pos = build_text_3d_position_ids(t_am)
            out_txt = self._backbone_pool.infer_sync(
                {
                    "inputs_embeds": self._lookup_embeds(t_ids),
                    "attention_mask": t_am,
                    "position_ids": t_pos,
                },
                preferred_output="embedding",
            )
            l2_normalize_embedding(out_txt[0], expected_dim=EMBEDDING_DIMS)

        def _exec_devices(compiled: ov.CompiledModel, fallback: str) -> list[str]:
            try:
                devs = compiled.get_property("EXECUTION_DEVICES")
                return [str(d) for d in devs] if isinstance(devs, (list, tuple)) else [str(devs)]
            except Exception:
                return [fallback]

        actual_threads = self._num_threads
        if not bb_uses_gpu:
            try:
                actual_threads = int(backbone_compiled.get_property("INFERENCE_NUM_THREADS"))
            except Exception:
                pass

        self.summary = {
            "model": "tencent/WeMM-Embedding-2B",
            "embedding_dims": EMBEDDING_DIMS,
            "precision": {"vision": vis_prec, "backbone": bb_prec},
            "requested_device": self._device,
            "vision_device": vis_dev_spec,
            "vision_execution_devices": _exec_devices(vision_compiled, vis_dev_spec),
            "backbone_device": bb_dev_spec,
            "backbone_execution_devices": _exec_devices(backbone_compiled, bb_dev_spec),
            "intel_gpu_detected": vis_igpu or bb_igpu,
            "gpu_cache_enabled": bool(vis_uses_gpu or bb_uses_gpu),
            "avx512_vnni": self.has_avx512_vnni,
            "numa_nodes": numa_nodes,
            "cpu_threads": actual_threads,
            "vision_streams": self._vision_pool.num_streams,
            "vision_nireq": self._vision_pool.num_requests,
            "backbone_streams": self._backbone_pool.num_streams,
            "backbone_nireq": self._backbone_pool.num_requests,
            "min_pixels": self._min_pixels,
            "max_pixels": self._max_pixels,
            "ir_audit": ir_audit,
            "embed_table_dtype": str(self._embed_table_u16.dtype),
            "text_context_length": self._text_context_length,
            "openai_context_length": self._openai_text_context_length,
            "text_max_batch_size": self._text_max_batch_size,
            "text_max_batch_tokens": self._text_max_batch_tokens,
        }
        LOG.info("Resident WeMM-Embedding-2B (512d MRL) ready: %s", self.summary)
        return dict(self.summary)

    def start_async_schedulers(self, loop: asyncio.AbstractEventLoop) -> None:
        assert (
            self._vision_pool is not None
            and self._backbone_pool is not None
            and self._tokenizer is not None
            and self._embed_table_u16 is not None
        )
        self._vision_pool.bind_loop(loop)
        self._backbone_pool.bind_loop(loop)
        self._text_batcher = _ContinuousTextBatcher(
            self._backbone_pool,
            self._tokenizer,
            self._embed_table_u16,
            prompt_prefix=self._text_prompt_prefix,
            text_context_length=self._text_context_length,
            pad_token_id=self._config.tokens.pad_token_id,
            embedding_token_id=self._config.tokens.embedding_token_id,
            max_batch_size=self._text_max_batch_size,
            max_batch_tokens=self._text_max_batch_tokens,
            batch_wait_seconds=self._text_batch_wait_seconds,
        )
        self._text_batcher.start()

    async def encode_text_async(self, text: str) -> list[float]:
        if self._text_batcher is None:
            raise RuntimeError("WeMM text scheduler is not initialized.")
        return await self._text_batcher.encode(text)

    async def encode_openai_inputs_async(
        self,
        inputs: list[str] | list[list[int]],
        *,
        dimensions: int | None = None,
    ) -> tuple[list[list[float]], int]:
        """
        Encode OpenAI `/v1/embeddings` inputs (strings or pre-tokenized token ID lists).
        Uses LJF (Longest-Job-First) dispatch to minimize padding waste and tail latency while
        preserving caller order. Returns `(embeddings, total_prompt_tokens)`.
        """
        if self._text_batcher is None or self._tokenizer is None:
            raise RuntimeError("WeMM text scheduler is not initialized.")
        if not inputs:
            raise ValueError("inputs must not be empty.")
        if dimensions is not None and (dimensions < 1 or dimensions > EMBEDDING_DIMS):
            raise ValueError(f"dimensions must be between 1 and {EMBEDDING_DIMS}, got {dimensions}.")

        emb_tok_id = self._config.tokens.embedding_token_id
        tokenized: list[list[int]] = []
        if isinstance(inputs[0], str):
            if not all(isinstance(item, str) for item in inputs):
                raise ValueError("All items in string embedding input list must be strings.")
            rendered = [
                render_user_text(str(item), prefix=self._openai_text_prompt_prefix)
                for item in inputs
            ]
            total_chars = sum(len(text) for text in rendered)
            if len(rendered) >= 16 or total_chars >= 4096:
                encoded_batch = await asyncio.to_thread(self._tokenizer.encode_batch, rendered)
            else:
                encoded_batch = self._tokenizer.encode_batch(rendered)
            for encoded in encoded_batch:
                tokenized.append(
                    truncate_token_ids(
                        list(encoded.ids),
                        max_length=self._openai_text_context_length,
                        embedding_token_id=emb_tok_id,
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
                        embedding_token_id=emb_tok_id,
                    )
                )

        prompt_tokens = sum(len(seq) for seq in tokenized)
        if len(tokenized) == 1:
            emb = await self._text_batcher.encode_ids(tokenized[0], dimensions=dimensions)
            return [emb], prompt_tokens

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
        if self._vision_pool is None or self._backbone_pool is None or self._embed_table_u16 is None:
            raise RuntimeError("WeMM vision runtime is not initialized.")
        loop = asyncio.get_running_loop()
        pre = await loop.run_in_executor(
            preprocess_executor,
            lambda: preprocess_image(
                image,
                min_pixels=self._min_pixels,
                max_pixels=self._max_pixels,
                config=self._config,
            ),
        )
        img_feats = await self._vision_pool.infer_async(
            {
                "pixel_values": pre.pixel_values,
                "interp_indices": pre.interp_indices,
                "interp_weights": pre.interp_weights,
                "vision_pos_ids": pre.vision_pos_ids,
            },
            preferred_output="image_embeds",
            fallback_output_index=0,
        )
        input_ids, attention_mask, position_ids = build_image_prompt_ids(
            pre.grid_h,
            pre.grid_w,
            spatial_merge_size=self._config.spatial_merge_size,
            tokens=self._config.tokens,
        )
        inputs_embeds = self._lookup_embeds(input_ids)
        inputs_embeds[input_ids == self._config.tokens.image_token_id] = img_feats
        raw_embedding = await self._backbone_pool.infer_async(
            {
                "inputs_embeds": np.ascontiguousarray(inputs_embeds, dtype=np.float32),
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            },
            preferred_output="embedding",
            fallback_output_index=0,
        )
        return l2_normalize_embedding(raw_embedding[0], expected_dim=EMBEDDING_DIMS)

    async def shutdown(self) -> None:
        if self._text_batcher is not None:
            await self._text_batcher.stop()
            self._text_batcher = None
        self._vision_pool = None
        self._backbone_pool = None
        self._tokenizer = None
        self._embed_table_u16 = None
        self.core = None
