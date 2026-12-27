from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse
from fastapi.security import APIKeyHeader

from app import __version__
from app.config import (
    INSIGHTFACE_MODEL_NAME,
    LOG_NAMESPACE,
    configure_logging,
    load_server_settings,
)
from app.engine import ResidentAIEngine
from app.image_io import read_image_from_upload
from app.schemas import CheckResponse, RestartResponse, TextClipRequest

configure_logging()

LOGGER = logging.getLogger(f"{LOG_NAMESPACE}.server")
API_KEY_NAME = "api-key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

STATUS_PAGE_HTML = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>MT Photos AI Server v{__version__}</title>
    <style>p{{text-align: center;}}</style>
</head>
<body>
<p style="font-weight: 600;">MT Photos 智能识别服务 v{__version__} (OpenVINO 纯 CPU 常驻高并发单容器版)</p>
<p>服务状态：运行中（EmbeddingGemma 2 + RapidOCR + InsightFace 全模型常驻并行推理）</p>
<p>使用方法：<a href="https://mtmt.tech/docs/advanced/ocr_api">https://mtmt.tech/docs/advanced/ocr_api</a></p>
<p>作者：https://github.com/Molyleaf/MT-Photos-AI-OpenVINO</p>
</body>
</html>"""

engine_instance: ResidentAIEngine | None = None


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


def _require_engine() -> ResidentAIEngine:
    if engine_instance is None:
        raise HTTPException(status_code=503, detail="模型实例尚未初始化")
    return engine_instance


@asynccontextmanager
async def lifespan(app: FastAPI):
    del app
    global engine_instance
    configure_logging()
    LOGGER.info(
        "应用启动 v%s：加载并预热常驻并行引擎（EmbeddingGemma 2 + RapidOCR + InsightFace）。",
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
    description="单容器纯 CPU 常驻内存高并发 AI 服务（EmbeddingGemma 2 + RapidOCR + InsightFace）。",
    version=__version__,
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse)
async def top_info():
    return HTMLResponse(content=STATUS_PAGE_HTML)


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
