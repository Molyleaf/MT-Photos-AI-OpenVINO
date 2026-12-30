from __future__ import annotations

import asyncio
import gc
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np

from app.config import (
    LOG,
    EngineSettings,
    load_engine_settings,
    prepare_windows_openvino_runtime,
)
from app.insightface import InsightFaceEngine
from app.rapidocr import RapidOCREngine
from app.schemas import OCRResult, RepresentResult
from app.wemm import WeMMEngine


class ResidentAIEngine:
    """
    Unified single-process, permanent-memory-resident high-concurrency AI engine (v3.0.0):
      - app.wemm:        WeMM-Embedding-2B (512d MRL, branchless Block-Schur INT8_ASYM,
                         GPU: V=f16/B=f32, CPU: V=f32/B=f32, AUTO Intel GPU / CPU)
      - app.rapidocr:    multi-instance OpenVINO CPU OCR pool
      - app.insightface: multi-worker ORT + OpenVINO EP CPU face pool (antelopev2)
    """

    def __init__(self, settings: EngineSettings | None = None) -> None:
        prepare_windows_openvino_runtime()
        # Prevent OpenCV's internal thread pool from oversubscribing OpenVINO TBB workers
        # when multiple image decode/resize tasks run concurrently on preprocess_executor.
        try:
            cv2.setNumThreads(1)
        except Exception:
            pass
        self.settings = settings or load_engine_settings()
        self.embedding = WeMMEngine(
            model_dir=self.settings.embedding_model_dir,
            ov_cache_dir=self.settings.ov_cache_dir,
            device=self.settings.embedding_device,
            vision_device=self.settings.embedding_vision_device,
            backbone_device=self.settings.embedding_backbone_device,
            min_pixels=self.settings.embedding_min_pixels,
            max_pixels=self.settings.embedding_max_pixels,
            text_prompt_prefix=self.settings.text_prompt_prefix,
            text_context_length=self.settings.text_context_length,
            openai_text_prompt_prefix=self.settings.openai_text_prompt_prefix,
            openai_text_context_length=self.settings.openai_text_context_length,
            num_streams=self.settings.embedding_num_streams,
            num_threads=self.settings.embedding_num_threads,
            text_max_batch_size=self.settings.text_max_batch_size,
            text_max_batch_tokens=self.settings.text_max_batch_tokens,
            text_batch_wait_seconds=self.settings.text_batch_wait_seconds,
        )
        self.ocr = RapidOCREngine(
            num_workers=self.settings.ocr_num_workers,
            intra_op_threads=self.settings.ocr_intra_op_threads,
        )
        self.face = InsightFaceEngine(
            insightface_root=self.settings.insightface_root,
            insightface_model_root=self.settings.insightface_model_root,
            ov_cache_dir=self.settings.ov_cache_dir,
            num_workers=self.settings.face_num_workers,
            intra_op_threads=self.settings.face_intra_op_threads,
        )
        self._preprocess_executor: ThreadPoolExecutor | None = None
        self._admission_sem: asyncio.Semaphore | None = None
        self._ready = False
        self._startup_summary: dict[str, Any] = {}

    async def startup(self) -> None:
        if self._ready:
            return
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        self._preprocess_executor = ThreadPoolExecutor(
            max_workers=self.settings.preprocess_workers,
            thread_name_prefix="preproc",
        )
        self._admission_sem = asyncio.Semaphore(self.settings.max_concurrent_requests)

        async def _load_ocr_resilient() -> dict[str, Any]:
            try:
                return await asyncio.to_thread(self.ocr.load, prewarm=self.settings.prewarm_models)
            except Exception as exc:
                LOG.warning("RapidOCR startup preload deferred: %s", exc)
                return {"workers": self.ocr.num_workers, "status": "deferred"}

        emb_info, face_info, ocr_info = await asyncio.gather(
            asyncio.to_thread(self.embedding.load, prewarm=self.settings.prewarm_models),
            asyncio.to_thread(self.face.load, prewarm=self.settings.prewarm_models),
            _load_ocr_resilient(),
        )
        self.embedding.start_async_schedulers(loop)
        self._ready = True
        elapsed = time.perf_counter() - started
        self._startup_summary = {
            "embedding": emb_info,
            "face": face_info,
            "ocr": ocr_info,
            "startup_seconds": round(elapsed, 2),
        }
        LOG.info("ResidentAIEngine all models resident in %.2fs: %s", elapsed, self._startup_summary)

    @property
    def startup_summary(self) -> dict[str, Any]:
        return dict(self._startup_summary)

    async def get_text_embedding_async(self, text: str) -> list[float]:
        if not self._ready or self._admission_sem is None:
            raise RuntimeError("模型实例尚未初始化")
        async with self._admission_sem:
            return await self.embedding.encode_text_async(text)

    async def get_openai_embeddings_async(
        self,
        inputs: list[str] | list[list[int]],
        *,
        dimensions: int | None = None,
    ) -> tuple[list[list[float]], int]:
        if not self._ready or self._admission_sem is None:
            raise RuntimeError("模型实例尚未初始化")
        async with self._admission_sem:
            return await self.embedding.encode_openai_inputs_async(
                inputs,
                dimensions=dimensions,
            )

    async def get_image_embedding_async(self, image: np.ndarray) -> list[float]:
        if not self._ready or self._admission_sem is None or self._preprocess_executor is None:
            raise RuntimeError("模型实例尚未初始化")
        async with self._admission_sem:
            return await self.embedding.encode_image_async(
                image,
                preprocess_executor=self._preprocess_executor,
            )

    async def get_ocr_results_async(self, image: np.ndarray) -> OCRResult:
        if not self._ready or self._admission_sem is None:
            raise RuntimeError("模型实例尚未初始化")
        async with self._admission_sem:
            return await self.ocr.infer_async(image)

    async def get_face_representation_async(self, image: np.ndarray) -> list[RepresentResult]:
        if not self._ready or self._admission_sem is None:
            raise RuntimeError("模型实例尚未初始化")
        async with self._admission_sem:
            return await self.face.infer_async(image)

    def release_models_for_restart(self) -> None:
        # Permanent-resident high-performance mode: keep all models warm in RAM.
        gc.collect()

    async def shutdown(self) -> None:
        self._ready = False
        await self.embedding.shutdown()
        if self._preprocess_executor is not None:
            self._preprocess_executor.shutdown(wait=True, cancel_futures=True)
            self._preprocess_executor = None
        self.ocr.shutdown()
        self.face.shutdown()
        gc.collect()
