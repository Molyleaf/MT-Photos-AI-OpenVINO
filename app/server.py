"""FastAPI unified entrypoint (`uvicorn app.server:app`) for MT-Photos and OpenAI-compatible Embeddings APIs."""

from __future__ import annotations

import asyncio
import html
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from app import __version__
from app.config import (
    EMBEDDING_DIMS,
    INSIGHTFACE_MODEL_NAME,
    LOG_NAMESPACE,
    OPENAI_MAX_EMBEDDING_INPUTS,
    configure_logging,
    load_server_settings,
)
from app.engine import ResidentAIEngine
from app.image_io import read_image_from_upload
from app.schemas import (
    CheckResponse,
    OpenAIEmbeddingData,
    OpenAIEmbeddingRequest,
    OpenAIEmbeddingResponse,
    OpenAIEmbeddingUsage,
    OpenAIModelListResponse,
    OpenAIModelObject,
    RestartResponse,
    TextClipRequest,
)
from app.wemm import encode_embedding_base64

configure_logging()

LOGGER = logging.getLogger(f"{LOG_NAMESPACE}.server")
API_KEY_NAME = "api-key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)
openai_bearer_auth = HTTPBearer(auto_error=False)
_SERVICE_STARTED_AT = int(time.time())

def _render_status_page() -> str:
    model_name = html.escape(load_server_settings().openai_embedding_model)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>MT Photos AI Server v{__version__}</title>
    <style>p{{text-align: center;}}</style>
</head>
<body>
<p style="font-weight: 600;">MT Photos 智能识别服务 v{__version__} (OpenVINO AUTO Intel GPU / CPU 常驻高并发单容器版)</p>
<p>服务状态：运行中（WeMM-Embedding-2B 512d MRL + RapidOCR + InsightFace 全模型常驻并行推理）</p>
<p>OpenAI 兼容接口：<code>/v1/embeddings</code> &amp; <code>/v1/models</code>（模型名：<code>{model_name}</code>，官方 512 维 MRL，复用 <code>API_AUTH_KEY</code>）</p>
<p>使用方法：<a href="https://mtmt.tech/docs/advanced/ocr_api">https://mtmt.tech/docs/advanced/ocr_api</a></p>
<p>作者：https://github.com/Molyleaf/MT-Photos-AI-OpenVINO</p>
</body>
</html>"""

engine_instance: ResidentAIEngine | None = None


class OpenAIAPIError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.param = param
        self.code = code
        self.headers = headers


def _is_openai_path(path: str) -> bool:
    return (
        path.startswith("/v1/")
        or path in {"/embeddings", "/models"}
        or path.startswith("/models/")
    )


async def get_api_key(api_key_value: str | None = Depends(api_key_header)) -> None:
    api_auth_key = load_server_settings().api_auth_key
    if not api_auth_key or api_auth_key == "no-key":
        return
    if api_key_value != api_auth_key:
        LOGGER.warning("拒绝了无效的 API 密钥。")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
        )


async def verify_openai_api_key(
    bearer: HTTPAuthorizationCredentials | None = Depends(openai_bearer_auth),
    api_key_value: str | None = Depends(api_key_header),
) -> None:
    api_auth_key = load_server_settings().api_auth_key
    if not api_auth_key or api_auth_key == "no-key":
        return
    provided = bearer.credentials if bearer is not None else api_key_value
    if provided != api_auth_key:
        LOGGER.warning("拒绝了无效的 OpenAI API 密钥。")
        raise OpenAIAPIError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            message="Incorrect API key provided.",
            error_type="invalid_request_error",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _require_engine() -> ResidentAIEngine:
    if engine_instance is None:
        raise HTTPException(status_code=503, detail="模型实例尚未初始化")
    return engine_instance


def _require_openai_engine() -> ResidentAIEngine:
    if engine_instance is None:
        raise OpenAIAPIError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            message="Embedding model is not initialized yet.",
            error_type="server_error",
            code="service_unavailable",
        )
    return engine_instance


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _normalize_openai_embedding_input(raw_input: Any) -> list[str] | list[list[int]]:
    if isinstance(raw_input, str):
        return [raw_input]

    if not isinstance(raw_input, list):
        raise OpenAIAPIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            message="'input' must be a string, array of strings, array of token IDs, or array of token ID arrays.",
            param="input",
        )

    if len(raw_input) == 0:
        raise OpenAIAPIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            message="'input' must not be an empty array.",
            param="input",
        )

    first = raw_input[0]
    if isinstance(first, str):
        if len(raw_input) > OPENAI_MAX_EMBEDDING_INPUTS:
            raise OpenAIAPIError(
                status_code=status.HTTP_400_BAD_REQUEST,
                message=f"'input' supports at most {OPENAI_MAX_EMBEDDING_INPUTS} items per request.",
                param="input",
            )
        if not all(isinstance(item, str) for item in raw_input):
            raise OpenAIAPIError(
                status_code=status.HTTP_400_BAD_REQUEST,
                message="All elements of 'input' string array must be strings.",
                param="input",
            )
        return raw_input

    if _is_strict_int(first):
        if not all(_is_strict_int(tok) and tok >= 0 for tok in raw_input):
            raise OpenAIAPIError(
                status_code=status.HTTP_400_BAD_REQUEST,
                message="All token IDs in 'input' must be non-negative integers.",
                param="input",
            )
        return [raw_input]

    if isinstance(first, list):
        if len(raw_input) > OPENAI_MAX_EMBEDDING_INPUTS:
            raise OpenAIAPIError(
                status_code=status.HTTP_400_BAD_REQUEST,
                message=f"'input' supports at most {OPENAI_MAX_EMBEDDING_INPUTS} items per request.",
                param="input",
            )
        normalized_batches: list[list[int]] = []
        for idx, seq in enumerate(raw_input):
            if not isinstance(seq, list) or len(seq) == 0:
                raise OpenAIAPIError(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    message=f"'input[{idx}]' must be a non-empty array of non-negative integer token IDs.",
                    param="input",
                )
            if not all(_is_strict_int(tok) and tok >= 0 for tok in seq):
                raise OpenAIAPIError(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    message=f"All token IDs in 'input[{idx}]' must be non-negative integers.",
                    param="input",
                )
            normalized_batches.append(seq)
        return normalized_batches

    raise OpenAIAPIError(
        status_code=status.HTTP_400_BAD_REQUEST,
        message="'input' must be a string, array of strings, array of token IDs, or array of token ID arrays.",
        param="input",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    del app
    global engine_instance
    configure_logging()
    LOGGER.info(
        "应用启动 v%s：加载并预热常驻并行引擎（WeMM-Embedding-2B 512d MRL + RapidOCR + InsightFace）。",
        __version__,
    )
    instance = ResidentAIEngine()
    await instance.startup()
    engine_instance = instance
    try:
        yield
    finally:
        LOGGER.info("应用关闭：正在停止并行引擎并释放常驻模型。")
        to_close = engine_instance
        engine_instance = None
        if to_close is not None:
            await to_close.shutdown()


app = FastAPI(
    title="MT-Photos AI 统一服务",
    description="单容器常驻内存高并发 AI 服务（WeMM-Embedding-2B 512d MRL AUTO Intel GPU/CPU + RapidOCR + InsightFace + OpenAI Embeddings 兼容）。",
    version=__version__,
    lifespan=lifespan,
)


@app.exception_handler(OpenAIAPIError)
async def openai_api_error_handler(_request: Request, exc: OpenAIAPIError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "message": exc.message,
                "type": exc.error_type,
                "param": exc.param,
                "code": exc.code,
            }
        },
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    if not _is_openai_path(request.url.path):
        return await request_validation_exception_handler(request, exc)

    errors = exc.errors()
    param: str | None = None
    message = "Invalid request payload."
    if errors:
        first_err = errors[0]
        loc = [str(part) for part in first_err.get("loc", ()) if part != "body"]
        param = ".".join(loc) if loc else None
        err_msg = str(first_err.get("msg") or "Invalid value")
        message = f"Invalid value for '{param}': {err_msg}" if param else err_msg
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": param,
                "code": None,
            }
        },
    )


@app.get("/", response_class=HTMLResponse)
async def top_info():
    return HTMLResponse(content=_render_status_page())


@app.post("/check", response_model=CheckResponse, dependencies=[Depends(get_api_key)])
async def check_service():
    return {
        "result": "pass",
        "title": "mt-photos-ai服务",
        "help": "https://mtmt.tech/docs/advanced/ocr_api",
    }


@app.post("/restart", response_model=RestartResponse, dependencies=[Depends(get_api_key)])
@app.post("/restart_v2", response_model=RestartResponse, dependencies=[Depends(get_api_key)])
@app.post("/restartV2", response_model=RestartResponse, dependencies=[Depends(get_api_key)])
@app.post("/restartv2", response_model=RestartResponse, dependencies=[Depends(get_api_key)])
async def restart_non_text_models(request: Request):
    LOGGER.info("收到 %s 请求：常驻高性能模式仅执行轻量 GC，保持全部模型热态。", request.url.path)
    if engine_instance is not None:
        await asyncio.to_thread(engine_instance.release_models_for_restart)
    return {"result": "pass"}


@app.post("/clip/txt", dependencies=[Depends(get_api_key)])
async def clip_text_endpoint(request: TextClipRequest):
    engine = _require_engine()
    try:
        embedding = await engine.get_text_embedding_async(request.text)
        return {"result": [f"{value:.16f}" for value in embedding]}
    except Exception as exc:
        LOGGER.error("处理文本向量请求失败: '%s...', 错误: %s", request.text[:50], exc, exc_info=True)
        return {"result": [], "msg": str(exc)}


@app.post("/clip/img", dependencies=[Depends(get_api_key)])
async def clip_image_endpoint(file: UploadFile = File(...)):
    engine = _require_engine()
    image, error_msg = await read_image_from_upload(file, logger=LOGGER)
    if image is None:
        return {"result": [], "msg": error_msg}
    try:
        embedding = await engine.get_image_embedding_async(image)
        return {"result": [f"{value:.16f}" for value in embedding]}
    except Exception as exc:
        LOGGER.error("处理图像向量请求失败: %s, 错误: %s", file.filename, exc, exc_info=True)
        return {"result": [], "msg": str(exc)}


@app.post("/ocr", dependencies=[Depends(get_api_key)])
async def ocr_endpoint(file: UploadFile = File(...)):
    engine = _require_engine()
    image, error_msg = await read_image_from_upload(file, logger=LOGGER)
    if image is None:
        return {"result": [], "msg": error_msg}
    try:
        ocr_results = await engine.get_ocr_results_async(image)
        return {"result": ocr_results.model_dump()}
    except Exception as exc:
        LOGGER.error("处理 OCR 请求失败: %s, 错误: %s", file.filename, exc, exc_info=True)
        return {"result": [], "msg": str(exc)}


@app.post("/represent", dependencies=[Depends(get_api_key)])
async def represent_endpoint(file: UploadFile = File(...)):
    engine = _require_engine()
    image, error_msg = await read_image_from_upload(file, logger=LOGGER)
    if image is None:
        return {"result": [], "msg": error_msg}
    try:
        face_results = await engine.get_face_representation_async(image)
        return {
            "detector_backend": "insightface",
            "recognition_model": INSIGHTFACE_MODEL_NAME,
            "result": [item.model_dump() for item in face_results],
        }
    except Exception as exc:
        LOGGER.error("处理人脸识别请求失败: %s, 错误: %s", file.filename, exc, exc_info=True)
        if "set enforce_detection" in str(exc) or "Face could not be detected" in str(exc):
            return {"result": []}
        return {"result": [], "msg": str(exc)}


@app.get(
    "/v1/models",
    response_model=OpenAIModelListResponse,
    dependencies=[Depends(verify_openai_api_key)],
)
@app.get(
    "/models",
    response_model=OpenAIModelListResponse,
    dependencies=[Depends(verify_openai_api_key)],
    include_in_schema=False,
)
async def list_openai_models():
    model_name = load_server_settings().openai_embedding_model
    return OpenAIModelListResponse(
        data=[
            OpenAIModelObject(
                id=model_name,
                created=_SERVICE_STARTED_AT,
                owned_by="tencent",
            )
        ]
    )


@app.get(
    "/v1/models/{model_id:path}",
    response_model=OpenAIModelObject,
    dependencies=[Depends(verify_openai_api_key)],
)
@app.get(
    "/models/{model_id:path}",
    response_model=OpenAIModelObject,
    dependencies=[Depends(verify_openai_api_key)],
    include_in_schema=False,
)
async def retrieve_openai_model(model_id: str):
    model_name = load_server_settings().openai_embedding_model
    if model_id != model_name:
        raise OpenAIAPIError(
            status_code=status.HTTP_404_NOT_FOUND,
            message=f"The model '{model_id}' does not exist.",
            param="model",
            code="model_not_found",
        )
    return OpenAIModelObject(
        id=model_name,
        created=_SERVICE_STARTED_AT,
        owned_by="tencent",
    )


@app.post(
    "/v1/embeddings",
    response_model=OpenAIEmbeddingResponse,
    dependencies=[Depends(verify_openai_api_key)],
)
@app.post(
    "/embeddings",
    response_model=OpenAIEmbeddingResponse,
    dependencies=[Depends(verify_openai_api_key)],
    include_in_schema=False,
)
async def create_openai_embeddings(payload: OpenAIEmbeddingRequest):
    model_name = load_server_settings().openai_embedding_model
    if payload.model != model_name:
        raise OpenAIAPIError(
            status_code=status.HTTP_404_NOT_FOUND,
            message=(
                f"The model '{payload.model}' does not exist. "
                f"Available embedding model: '{model_name}'."
            ),
            param="model",
            code="model_not_found",
        )

    if payload.dimensions is not None and (
        payload.dimensions < 1 or payload.dimensions > EMBEDDING_DIMS
    ):
        raise OpenAIAPIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            message=f"'dimensions' must be an integer between 1 and {EMBEDDING_DIMS}.",
            param="dimensions",
        )

    normalized_inputs = _normalize_openai_embedding_input(payload.input)
    engine = _require_openai_engine()

    try:
        embeddings, prompt_tokens = await engine.get_openai_embeddings_async(
            normalized_inputs,
            dimensions=payload.dimensions,
        )
    except ValueError as exc:
        raise OpenAIAPIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            message=str(exc),
            param="input",
        ) from exc
    except Exception as exc:
        LOGGER.error("处理 OpenAI Embedding 请求失败: %s", exc, exc_info=True)
        raise OpenAIAPIError(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            message=f"Failed to generate embeddings: {exc}",
            error_type="server_error",
            code="internal_error",
        ) from exc

    as_base64 = payload.encoding_format == "base64"
    data = [
        OpenAIEmbeddingData(
            index=idx,
            embedding=encode_embedding_base64(vec) if as_base64 else vec,
        )
        for idx, vec in enumerate(embeddings)
    ]
    return OpenAIEmbeddingResponse(
        data=data,
        model=model_name,
        usage=OpenAIEmbeddingUsage(
            prompt_tokens=prompt_tokens,
            total_tokens=prompt_tokens,
        ),
    )


if __name__ == "__main__":
    # Guard against `python app/server.py` putting `app/` on sys.path[0] and shadowing
    # third-party `rapidocr` / `insightface`.
    repo_root = str(Path(__file__).resolve().parent.parent)
    app_dir = str(Path(__file__).resolve().parent)
    sys.path = [p for p in sys.path if Path(p).resolve() != Path(app_dir).resolve()]
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    import uvicorn

    configure_logging()
    settings = load_server_settings()
    uvicorn.run(
        "app.server:app",
        host="0.0.0.0",
        port=settings.port,
        reload=False,
        workers=1,
        log_level=settings.log_level_name.lower(),
        access_log=False,
    )
