"""MT-Photos 客户端契约及 OpenAI 兼容 Embeddings API 对应的全部 Pydantic Schema。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, field_validator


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


class OpenAIErrorDetail(BaseModel):
    message: str
    type: str = "invalid_request_error"
    param: str | None = None
    code: str | None = None


class OpenAIErrorResponse(BaseModel):
    error: OpenAIErrorDetail


class OpenAIEmbeddingRequest(BaseModel):
    model: str
    input: Any
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: int | None = None
    user: str | None = None

    @field_validator("dimensions", mode="before")
    @classmethod
    def _reject_bool_dimensions(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("dimensions must be an integer, not a boolean")
        return value


class OpenAIEmbeddingData(BaseModel):
    object: Literal["embedding"] = "embedding"
    embedding: list[float] | str
    index: int


class OpenAIEmbeddingUsage(BaseModel):
    prompt_tokens: int
    total_tokens: int


class OpenAIEmbeddingResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[OpenAIEmbeddingData]
    model: str
    usage: OpenAIEmbeddingUsage


class OpenAIModelObject(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "tencent"


class OpenAIModelListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[OpenAIModelObject]
