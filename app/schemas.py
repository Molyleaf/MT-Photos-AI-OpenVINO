"""MT-Photos 客户端契约对应的全部 Pydantic Schema。"""

from __future__ import annotations

from pydantic import BaseModel


class CheckResponse(BaseModel):
    result: str
    title: str = "mt-photos-ai服务"
    help: str = "https://mtmt.tech/docs/advanced/ocr_api"


class OCRBox(BaseModel):
    x: str
    y: str
    width: str
    height: str


class OCRResult(BaseModel):
    texts: list[str]
    scores: list[str]
    boxes: list[OCRBox]


class FacialArea(BaseModel):
    x: int
    y: int
    w: int
    h: int


class RepresentResult(BaseModel):
    embedding: list[float]
    facial_area: FacialArea
    face_confidence: float


class RestartResponse(BaseModel):
    result: str


class TextClipRequest(BaseModel):
    text: str
