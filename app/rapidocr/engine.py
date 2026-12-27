from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np

from app.config import LOG_NAMESPACE, resolve_log_level
from app.image_io import as_contiguous_bgr_uint8
from app.schemas import OCRBox, OCRResult

LOG = logging.getLogger(f"{LOG_NAMESPACE}.rapidocr")


class _SuppressExpectedNoTextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return record.getMessage().strip() != "The text detection result is empty"


def _configure_rapidocr_logger() -> None:
    from rapidocr.utils.log import logger as rapidocr_logger

    _, log_level = resolve_log_level()
    rapidocr_logger.setLevel(log_level)
    if getattr(rapidocr_logger, "_mt_expected_no_text_filter", None) is not None:
        return
    msg_filter = _SuppressExpectedNoTextFilter()
    rapidocr_logger.addFilter(msg_filter)
    for handler in rapidocr_logger.handlers:
        handler.addFilter(msg_filter)
    rapidocr_logger._mt_expected_no_text_filter = msg_filter


def _validate_openvino_backend(engine: Any) -> None:
    from rapidocr import EngineType

    cfg = getattr(engine, "cfg", None)
    if cfg is None:
        raise RuntimeError("RapidOCR initialized without runtime cfg metadata.")

    expected = str(EngineType.OPENVINO.value).strip().lower()
    errors: list[str] = []
    for section_name in ("Det", "Cls", "Rec"):
        section = getattr(cfg, section_name, None)
        val = getattr(section, "engine_type", None)
        normalized = str(getattr(val, "value", val)).strip().lower()
        if normalized != expected:
            errors.append(f"{section_name}.engine_type={normalized or 'missing'}")
    if errors:
        raise RuntimeError(
            f"RapidOCR backend validation failed: {', '.join(errors)}. No silent fallback is allowed."
        )


def ocr_result_from_raw(raw_result: Any) -> OCRResult:
    """Convert RapidOCR 3.x output into MT-Photos OCRResult schema."""
    ocr_items: Any
    if all(hasattr(raw_result, field) for field in ("boxes", "txts", "scores")):
        boxes_data = getattr(raw_result, "boxes", None)
        txts_data = getattr(raw_result, "txts", None) or ()
        scores_data = getattr(raw_result, "scores", None) or ()
        if boxes_data is None:
            ocr_items = []
        else:
            count = min(len(boxes_data), len(txts_data), len(scores_data))
            ocr_items = [
                (boxes_data[idx], txts_data[idx], scores_data[idx]) for idx in range(count)
            ]
    elif isinstance(raw_result, tuple):
        ocr_items = raw_result[0]
    else:
        ocr_items = raw_result

    if not ocr_items:
        return OCRResult(texts=[], scores=[], boxes=[])

    texts: list[str] = []
    scores: list[str] = []
    boxes: list[OCRBox] = []
    for item in ocr_items:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        points = np.array(item[0], dtype=np.float32)
        if points.shape != (4, 2):
            continue
        x_min, y_min = np.min(points, axis=0)
        x_max, y_max = np.max(points, axis=0)
        boxes.append(
            OCRBox(
                x=str(round(float(x_min), 2)),
                y=str(round(float(y_min), 2)),
                width=str(round(float(x_max - x_min), 2)),
                height=str(round(float(y_max - y_min), 2)),
            )
        )
        texts.append(str(item[1]))
        scores.append(f"{float(item[2]):.2f}")

    return OCRResult(texts=texts, scores=scores, boxes=boxes)


class RapidOCREngine:
    """Multi-instance permanent-resident RapidOCR (OpenVINO CPU) parallel pool."""

    def __init__(self, *, num_workers: int = 2, intra_op_threads: int = 0) -> None:
        self.num_workers = max(1, num_workers)
        self.intra_op_threads = max(0, intra_op_threads)
        self._engines: list[Any] = []
        self._executor: ThreadPoolExecutor | None = None
        self._queue: asyncio.Queue[Any] | None = None
        self._bound_loop: asyncio.AbstractEventLoop | None = None
        self._init_lock = threading.Lock()

    def load(self, *, prewarm: bool = True) -> dict[str, Any]:
        with self._init_lock:
            if self._engines:
                return {
                    "workers": len(self._engines),
                    "intra_op_threads": self.intra_op_threads,
                    "status": "resident",
                }
            from rapidocr import EngineType, RapidOCR

            _configure_rapidocr_logger()
            init_params: dict[str, Any] = {
                "Det.engine_type": EngineType.OPENVINO,
                "Cls.engine_type": EngineType.OPENVINO,
                "Rec.engine_type": EngineType.OPENVINO,
                "EngineConfig.openvino.performance_hint": "LATENCY",
            }
            if self.intra_op_threads > 0:
                init_params["EngineConfig.openvino.inference_num_threads"] = self.intra_op_threads
            engines: list[Any] = []
            for _ in range(self.num_workers):
                engine = RapidOCR(params=init_params)
                _configure_rapidocr_logger()
                _validate_openvino_backend(engine)
                engines.append(engine)

            if prewarm:
                warmup = np.full((256, 512, 3), 255, dtype=np.uint8)
                cv2.putText(
                    warmup,
                    "warmup 2026",
                    (24, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA,
                )
                for engine in engines:
                    engine(warmup)

            self._engines = engines
            self._executor = ThreadPoolExecutor(
                max_workers=self.num_workers,
                thread_name_prefix="ocr-pool",
            )
            LOG.info(
                "Resident RapidOCR ready: workers=%s intra_threads=%s backend=openvino(CPU)",
                self.num_workers,
                self.intra_op_threads or "auto",
            )
            return {
                "workers": self.num_workers,
                "intra_op_threads": self.intra_op_threads,
                "status": "resident",
            }

    def _ensure_ready(self) -> tuple[asyncio.Queue[Any], ThreadPoolExecutor]:
        if not self._engines:
            self.load(prewarm=False)
        loop = asyncio.get_running_loop()
        if self._queue is None or self._bound_loop is not loop:
            self._bound_loop = loop
            queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=len(self._engines))
            for eng in self._engines:
                queue.put_nowait(eng)
            self._queue = queue
        assert self._executor is not None
        return self._queue, self._executor

    async def infer_async(self, image: np.ndarray) -> OCRResult:
        prepared = as_contiguous_bgr_uint8(image, context="OCR")
        queue, executor = self._ensure_ready()
        engine = await queue.get()
        try:
            loop = asyncio.get_running_loop()
            raw = await loop.run_in_executor(executor, engine, prepared)
            return ocr_result_from_raw(raw)
        finally:
            queue.put_nowait(engine)

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        self._engines.clear()
        self._queue = None
