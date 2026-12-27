from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import openvino as ov

from .common import NonTextFamily, _as_contiguous_bgr_uint8, _ClipImageTask, _ManagedLease
from .constants import (
    _CLIP_IMAGE_MEAN,
    _CLIP_IMAGE_STD,
    CLIP_EMBEDDING_DIMS,
    CLIP_IMAGE_RESOLUTION,
    LOG,
)


class ClipImageMixin(ABC):
    core: ov.Core | None
    qa_clip_path: Path
    _clip_inference_device: str
    _clip_remote_context: Any
    _stopping: bool
    _clip_image_dispatch_loop: asyncio.AbstractEventLoop | None
    _clip_image_queue: asyncio.Queue[_ClipImageTask | None] | None
    _clip_image_loop_ready: Any
    _shared_cpu_executor: ThreadPoolExecutor | None
    _clip_image_batch_size: int
    _clip_image_batch_wait_seconds: float
    _queue_capacity: int
    _queue_timeout_seconds: int
    _execution_timeout_seconds: int
    _clip_vision_load_lock: Any
    _clip_vision_model: ov.CompiledModel | None
    _clip_vision_ppp: Any
    _clip_vision_request: ov.InferRequest | None

    @abstractmethod
    def _acquire_image_request_slot(self, label: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def _release_image_request_slot(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def _load_family_serialized(self, family: NonTextFamily, loader: Any) -> None:
        raise NotImplementedError

    @abstractmethod
    def _build_openvino_preprocess_runner(
        self,
        runner_name: str,
        device_name: str,
        output_height: int,
        output_width: int,
        mean_values: list[float],
        std_values: list[float],
    ) -> Any:
        raise NotImplementedError

    @abstractmethod
    def _ensure_openvino_runtime(self) -> ov.Core:
        raise NotImplementedError

    @abstractmethod
    def _ensure_non_text_task_executors_ready(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def _safe_set_result(self, future: Future[Any], value: Any) -> None:
        raise NotImplementedError

    @abstractmethod
    def _safe_set_exception(self, future: Future[Any], exc: Exception) -> None:
        raise NotImplementedError

    @abstractmethod
    def _submit_clip_image_task(self, payload: Any) -> _ClipImageTask:
        raise NotImplementedError

    @abstractmethod
    def _wait_clip_image_task(self, task: _ClipImageTask) -> Any:
        raise NotImplementedError

    @abstractmethod
    async def _await_clip_image_task(self, task: _ClipImageTask) -> Any:
        raise NotImplementedError

    @abstractmethod
    def _acquire_non_text_family_lease(self, family: NonTextFamily) -> bool:
        raise NotImplementedError

    @abstractmethod
    async def _acquire_non_text_family_lease_async(self, family: NonTextFamily) -> bool:
        raise NotImplementedError

    @abstractmethod
    def _release_non_text_family_lease(self, family: NonTextFamily) -> None:
        raise NotImplementedError

    @abstractmethod
    def _run_control(self, func: Any, *args: Any) -> asyncio.Future[Any]:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def _run_in_executor(
        executor: ThreadPoolExecutor,
        func: Any,
        *args: Any,
    ) -> asyncio.Future[Any]:
        raise NotImplementedError

    def _require_clip_image_dispatch_loop(self) -> asyncio.AbstractEventLoop:
        loop = self._clip_image_dispatch_loop
        if loop is None:
            raise RuntimeError("CLIP image queue loop is not initialized.")
        return loop

    def _require_clip_image_queue(self) -> asyncio.Queue[_ClipImageTask | None]:
        queue = self._clip_image_queue
        if queue is None:
            raise RuntimeError("CLIP image queue is not initialized.")
        return queue

    def _clip_image_worker_thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._clip_image_dispatch_loop = loop
        self._clip_image_queue = asyncio.Queue(maxsize=self._queue_capacity)
        self._clip_image_loop_ready.set()
        worker_task = loop.create_task(self._worker_loop())
        try:
            loop.run_forever()
        finally:
            worker_task.cancel()
            loop.run_until_complete(asyncio.gather(worker_task, return_exceptions=True))
            self._clip_image_queue = None
            self._clip_image_dispatch_loop = None
            loop.close()

    async def _worker_loop(self) -> None:
        queue = self._require_clip_image_queue()
        stop_after_batch = False
        while True:
            task = await queue.get()
            if task is None:
                queue.task_done()
                break
            if task.cancel_requested.is_set():
                queue.task_done()
                continue
            task.started_at = time.monotonic()
            task.started_event.set()
            batch, stop_after_batch = await self._collect_clip_image_batch(task)
            try:
                self._handle_clip_image_tasks(batch)
            finally:
                for _ in batch:
                    queue.task_done()
            if stop_after_batch:
                break

    async def _collect_clip_image_batch(
        self,
        first_task: _ClipImageTask,
    ) -> tuple[list[_ClipImageTask], bool]:
        batch = [first_task]
        if self._clip_image_batch_size <= 1:
            return batch, False

        queue = self._require_clip_image_queue()
        deadline = asyncio.get_running_loop().time() + self._clip_image_batch_wait_seconds
        stop_after_batch = False

        while len(batch) < self._clip_image_batch_size:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0.0:
                break
            try:
                popped = await asyncio.wait_for(queue.get(), timeout=remaining)
            except TimeoutError:
                break
            if popped is None:
                queue.task_done()
                stop_after_batch = True
                break
            if popped.cancel_requested.is_set():
                queue.task_done()
                continue
            popped.started_at = time.monotonic()
            popped.started_event.set()
            batch.append(popped)
        return batch, stop_after_batch

    def _handle_clip_image_tasks(self, tasks: list[_ClipImageTask]) -> None:
        if not tasks:
            return
        try:
            if (
                self._clip_vision_model is None
                or self._clip_vision_request is None
                or self._clip_vision_ppp is None
            ):
                raise RuntimeError("CLIP vision model is not fully loaded.")
            payloads = [task.payload for task in tasks]
            results = self._infer_clip_image_tensor_batch(payloads)
            for task, result in zip(tasks, results, strict=True):
                self._set_clip_task_result(task, result)
        except Exception as exc:
            LOG.error("Task clip_img failed: %s", exc, exc_info=True)
            for task in tasks:
                self._set_clip_task_exception(task, exc)

    def _set_clip_task_result(self, task: _ClipImageTask, value: Any) -> None:
        task.payload = None
        self._safe_set_result(task.future, value)

    def _set_clip_task_exception(self, task: _ClipImageTask, exc: Exception) -> None:
        task.payload = None
        self._safe_set_exception(task.future, exc)

    def _unload_clip_vision_model_locked(self) -> None:
        if self._clip_vision_ppp is not None:
            self._clip_vision_ppp.release()
        self._clip_vision_request = None
        self._clip_vision_model = None
        self._clip_vision_ppp = None

    def _unload_clip_vision_model(self) -> None:
        with self._clip_vision_load_lock:
            self._unload_clip_vision_model_locked()

    def _ensure_clip_vision_loaded(self) -> None:
        with self._clip_vision_load_lock:
            if (
                self._clip_vision_model is not None
                and self._clip_vision_request is not None
                and self._clip_vision_ppp is not None
            ):
                return
            self._load_family_serialized("vision", self._load_clip_vision_locked)

    def _compile_clip_model(
        self,
        model_or_path: Any,
        performance_hint: str,
    ) -> ov.CompiledModel:
        core = self._ensure_openvino_runtime()
        config = {
            "PERFORMANCE_HINT": performance_hint,
        }

        if self._clip_remote_context is not None:
            model = core.read_model(str(model_or_path)) if isinstance(model_or_path, Path) else model_or_path
            return core.compile_model(model, self._clip_remote_context, config)

        if isinstance(model_or_path, Path):
            return core.compile_model(str(model_or_path), self._clip_inference_device, config)
        return core.compile_model(model_or_path, self._clip_inference_device, config)

    def _load_clip_vision_locked(self) -> None:
        vision_model_path = self.qa_clip_path / "openvino_image_fp16.xml"
        if not vision_model_path.exists():
            raise FileNotFoundError(f"Missing vision model: {vision_model_path}")

        core = self._ensure_openvino_runtime()
        model = core.read_model(str(vision_model_path))
        model.reshape(
            {
                model.input(0): ov.PartialShape(
                    [ov.Dimension.dynamic(), 3, CLIP_IMAGE_RESOLUTION, CLIP_IMAGE_RESOLUTION]
                )
            }
        )
        compiled_model = self._compile_clip_model(
            model_or_path=model,
            performance_hint="THROUGHPUT",
        )
        output_dim = compiled_model.outputs[0].get_partial_shape()[1].get_length()
        if output_dim != CLIP_EMBEDDING_DIMS:
            raise RuntimeError(
                f"Vision embedding dims mismatch: expected={CLIP_EMBEDDING_DIMS}, got={output_dim}"
            )

        self._clip_vision_model = compiled_model
        self._clip_vision_request = compiled_model.create_infer_request()
        self._clip_vision_ppp = self._build_openvino_preprocess_runner(
            runner_name="clip_vision",
            device_name=self._clip_inference_device,
            output_height=CLIP_IMAGE_RESOLUTION,
            output_width=CLIP_IMAGE_RESOLUTION,
            mean_values=_CLIP_IMAGE_MEAN.tolist(),
            std_values=_CLIP_IMAGE_STD.tolist(),
        )
        LOG.info(
            "CLIP Vision model loaded on %s with post-preprocess batching (batch=%s).",
            self._clip_inference_device,
            self._clip_image_batch_size,
        )

    @staticmethod
    def _resize_and_center_crop_clip_image(image: np.ndarray) -> np.ndarray:
        image_bgr = _as_contiguous_bgr_uint8(image, context="CLIP vision")
        height, width = image_bgr.shape[:2]
        if height <= 0 or width <= 0:
            raise ValueError(f"CLIP vision expects non-empty image, got shape={image_bgr.shape}")

        scale = float(CLIP_IMAGE_RESOLUTION) / float(min(height, width))
        resized_width = max(CLIP_IMAGE_RESOLUTION, int(round(width * scale)))
        resized_height = max(CLIP_IMAGE_RESOLUTION, int(round(height * scale)))
        resized = cv2.resize(
            image_bgr,
            (resized_width, resized_height),
            interpolation=cv2.INTER_CUBIC,
        )
        top = max(0, (resized_height - CLIP_IMAGE_RESOLUTION) // 2)
        left = max(0, (resized_width - CLIP_IMAGE_RESOLUTION) // 2)
        cropped = resized[
            top : top + CLIP_IMAGE_RESOLUTION,
            left : left + CLIP_IMAGE_RESOLUTION,
        ]
        if cropped.shape[:2] != (CLIP_IMAGE_RESOLUTION, CLIP_IMAGE_RESOLUTION):
            cropped = cv2.resize(
                cropped,
                (CLIP_IMAGE_RESOLUTION, CLIP_IMAGE_RESOLUTION),
                interpolation=cv2.INTER_CUBIC,
            )
        return np.ascontiguousarray(cropped, dtype=np.uint8)

    def _preprocess_clip_image_tensor(self, image: np.ndarray) -> np.ndarray:
        runner = self._clip_vision_ppp
        if runner is None:
            raise RuntimeError("CLIP vision preprocess runner is not loaded.")
        cropped = self._resize_and_center_crop_clip_image(image)
        normalized = runner.run(cropped[np.newaxis, ...])
        if normalized.shape != (1, 3, CLIP_IMAGE_RESOLUTION, CLIP_IMAGE_RESOLUTION):
            raise RuntimeError(
                "CLIP preprocess output shape mismatch: "
                f"got={tuple(normalized.shape)}"
            )
        return np.ascontiguousarray(normalized[0], dtype=np.float32)

    def _infer_clip_image_tensor_batch(self, tensors: list[np.ndarray]) -> list[list[float]]:
        if not self._clip_vision_model or not self._clip_vision_request:
            raise RuntimeError("CLIP vision model is not loaded.")
        if not tensors:
            return []

        batch = np.ascontiguousarray(np.stack(tensors, axis=0), dtype=np.float32)
        self._clip_vision_request.set_input_tensor(0, ov.Tensor(batch, shared_memory=True))
        self._clip_vision_request.infer()
        embeddings = np.asarray(self._clip_vision_request.get_output_tensor(0).data)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        if embeddings.shape != (len(tensors), CLIP_EMBEDDING_DIMS):
            raise RuntimeError(
                "Invalid image embedding dims for CLIP vision batch: "
                f"expected={(len(tensors), CLIP_EMBEDDING_DIMS)}, got={tuple(embeddings.shape)}"
            )
        return [
            embeddings[index].astype(np.float32, copy=False).tolist()
            for index in range(len(tensors))
        ]

    def _acquire_clip_image_lease(self) -> _ManagedLease:
        lease = _ManagedLease("CLIP")
        self._acquire_image_request_slot("CLIP")
        lease.push(self._release_image_request_slot)
        self._acquire_non_text_family_lease("vision")
        lease.push(lambda: self._release_non_text_family_lease("vision"))
        return lease

    async def _acquire_clip_image_lease_async(self) -> _ManagedLease:
        lease = _ManagedLease("CLIP")
        self._acquire_image_request_slot("CLIP")
        lease.push(self._release_image_request_slot)
        await self._acquire_non_text_family_lease_async("vision")
        lease.push(lambda: self._release_non_text_family_lease("vision"))
        return lease

    def get_image_embedding(self, image: np.ndarray) -> list[float]:
        lease = self._acquire_clip_image_lease()
        try:
            self._ensure_clip_vision_loaded()
            payload = self._preprocess_clip_image_tensor(image)
            task = self._submit_clip_image_task(payload=payload)
            lease.bind_future(task.future)
            return self._wait_clip_image_task(task)
        except Exception:
            lease.release()
            raise

    async def get_image_embedding_async(self, image: np.ndarray) -> list[float]:
        lease = await self._acquire_clip_image_lease_async()
        try:
            await self._run_control(self._ensure_clip_vision_loaded)
            self._ensure_non_text_task_executors_ready()
            executor = self._shared_cpu_executor
            if executor is None:
                raise RuntimeError("Shared CPU executor is not initialized.")
            payload = await self._run_in_executor(
                executor,
                self._preprocess_clip_image_tensor,
                image,
            )
            task = self._submit_clip_image_task(payload=payload)
            lease.bind_future(task.future)
            return await self._await_clip_image_task(task)
        except Exception:
            await lease.release_async()
            raise
