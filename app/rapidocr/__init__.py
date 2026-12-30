"""RapidOCR 3.10+ OpenVINO CPU multi-instance permanent-resident pool."""

from .engine import RapidOCREngine, ocr_result_from_raw

__all__ = ["RapidOCREngine", "ocr_result_from_raw"]
