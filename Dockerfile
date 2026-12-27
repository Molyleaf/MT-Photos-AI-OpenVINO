# syntax=docker/dockerfile:1.7
# molyleaf/mt-photos-ai-openvino:2.1.0
# Single-container, pure-CPU, permanent-memory-resident high-concurrency AI service:
#   - app/embeddinggemma: EmbeddingGemma 2 (INT8 MatMulNBits / AVX-512 VNNI), 8K context, OpenAI /v1/embeddings + MT-Photos /clip/*
#   - app/rapidocr:       RapidOCR (>=3.10.1, OpenVINO CPU multi-instance pool, models baked into image)
#   - app/insightface:    InsightFace (>=2.2, antelopev2, ORT + OpenVINO EP CPU multi-worker pool)

FROM python:3.14-slim-trixie AS builder

WORKDIR /srv

ARG DEBIAN_FRONTEND=noninteractive
ARG APP_UID=1000
ARG APP_GID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_DEFAULT_INDEX=https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple \
    UV_COMPILE_BYTECODE=0 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/home/appuser/.venv \
    APP_HOME=/home/appuser \
    VIRTUAL_ENV=/home/appuser/.venv \
    PATH=/home/appuser/.venv/bin:/home/appuser/.local/bin:$PATH

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN rm -f /etc/apt/sources.list \
    && rm -rf /etc/apt/sources.list.d/*

COPY sources.list /etc/apt/sources.list

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        ca-certificates; \
    groupadd --gid "${APP_GID}" appgroup; \
    useradd --uid "${APP_UID}" --gid "${APP_GID}" --create-home --home-dir "${APP_HOME}" --shell /usr/sbin/nologin appuser

COPY pyproject.toml uv.lock .python-version /srv/

RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    set -eux; \
    uv sync --frozen --no-dev --no-install-project; \
    rm -rf "${VIRTUAL_ENV}"/include "${VIRTUAL_ENV}"/share; \
    find "${VIRTUAL_ENV}" -type d -name '__pycache__' -prune -exec rm -rf '{}' +; \
    find "${VIRTUAL_ENV}" -type d \( -name 'tests' -o -name 'test' \) -prune -exec rm -rf '{}' +; \
    find "${VIRTUAL_ENV}" -type f \( -name '*.a' -o -name '*.h' -o -name '*.pyc' -o -name '*.pyo' \) -delete; \
    python -c "from importlib import metadata as m; names = sorted({(dist.metadata.get('Name') or '').lower() for dist in m.distributions() if (dist.metadata.get('Name') or '').lower().startswith('opencv')}); assert names == ['opencv-python-headless'], names"; \
    python -c "from importlib import metadata as m; names = {(dist.metadata.get('Name') or '').lower() for dist in m.distributions()}; assert {'fastapi', 'insightface', 'onnx', 'onnxruntime', 'onnxruntime-ep-openvino', 'openvino', 'rapidocr', 'tokenizers', 'uvicorn'}.issubset(names), sorted(names); assert not (names & {'albumentations', 'transitions', 'torch'}), sorted(names)"; \
    rm -f /srv/pyproject.toml /srv/uv.lock /srv/.python-version; \
    chown -R appuser:appgroup "${APP_HOME}"

FROM python:3.14-slim-trixie

LABEL org.opencontainers.image.title="mt-photos-ai-openvino" \
      org.opencontainers.image.version="2.1.0" \
      org.opencontainers.image.source="https://github.com/Molyleaf/MT-Photos-AI-OpenVINO"

WORKDIR /srv

ARG DEBIAN_FRONTEND=noninteractive
ARG APP_UID=1000
ARG APP_GID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NO_ALBUMENTATIONS_UPDATE=1 \
    OPENVINO_TELEMETRY_OPTOUT=1 \
    APP_HOME=/home/appuser \
    VIRTUAL_ENV=/home/appuser/.venv \
    PATH=/home/appuser/.venv/bin:/home/appuser/.local/bin:$PATH \
    EMBEDDING_MAX_SOFT_TOKENS=280 \
    EMBEDDING_NUM_STREAMS=auto \
    EMBEDDING_NUM_THREADS=0 \
    TEXT_CLIP_PREFER_INT8=true \
    TEXT_CLIP_CONTEXT_LENGTH=8192 \
    TEXT_BATCH_MAX_SIZE=16 \
    TEXT_BATCH_MAX_TOKENS=8192 \
    TEXT_BATCH_WAIT_MS=2 \
    OPENAI_EMBEDDING_MODEL_NAME=embeddinggemma-2 \
    OPENAI_EMBEDDING_CONTEXT_LENGTH=8192 \
    OCR_NUM_WORKERS=0 \
    FACE_NUM_WORKERS=0 \
    MAX_CONCURRENT_REQUESTS=64 \
    PREWARM_MODELS=true \
    MODEL_PATH=/models \
    EMBEDDING_GEMMA2_MODEL_DIR=/models/embeddinggemma-2/onnx \
    OV_CACHE_DIR=/cache/openvino

RUN rm -f /etc/apt/sources.list \
    && rm -rf /etc/apt/sources.list.d/*

COPY sources.list /etc/apt/sources.list

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        libglib2.0-0 \
        libgomp1; \
    groupadd --gid "${APP_GID}" appgroup; \
    useradd --uid "${APP_UID}" --gid "${APP_GID}" --create-home --home-dir "${APP_HOME}" --shell /usr/sbin/nologin appuser; \
    mkdir -p /cache/openvino /models/embeddinggemma-2/onnx /models/insightface/models/antelopev2 "${APP_HOME}"; \
    chmod -R 777 /cache; \
    chown -R appuser:appgroup /srv /cache /models "${APP_HOME}"

COPY --from=builder --chown=appuser:appgroup /home/appuser/.venv /home/appuser/.venv

RUN set -eux; \
    RAPIDOCR_MODEL_ROOT="$(python -c "import pathlib, rapidocr; print(pathlib.Path(rapidocr.__file__).resolve().parent / 'models')")"; \
    mkdir -p "${RAPIDOCR_MODEL_ROOT}"; \
    python -c "from rapidocr import EngineType, RapidOCR; RapidOCR(params={'Det.engine_type': EngineType.OPENVINO, 'Cls.engine_type': EngineType.OPENVINO, 'Rec.engine_type': EngineType.OPENVINO})"; \
    ls -lh "${RAPIDOCR_MODEL_ROOT}"; \
    chown -R appuser:appgroup "${RAPIDOCR_MODEL_ROOT}"

COPY --chown=appuser:appgroup models/embeddinggemma-2/onnx/vision_encoder_quantized.onnx /models/embeddinggemma-2/onnx/vision_encoder_quantized.onnx
COPY --chown=appuser:appgroup models/embeddinggemma-2/onnx/vision_encoder_quantized.onnx_data /models/embeddinggemma-2/onnx/vision_encoder_quantized.onnx_data
COPY --chown=appuser:appgroup models/embeddinggemma-2/onnx/model_quantized.onnx /models/embeddinggemma-2/onnx/model_quantized.onnx
COPY --chown=appuser:appgroup models/embeddinggemma-2/onnx/model_quantized.onnx_data /models/embeddinggemma-2/onnx/model_quantized.onnx_data
COPY --chown=appuser:appgroup models/embeddinggemma-2/onnx/config.json /models/embeddinggemma-2/onnx/config.json
COPY --chown=appuser:appgroup models/embeddinggemma-2/onnx/tokenizer.json /models/embeddinggemma-2/onnx/tokenizer.json
COPY --chown=appuser:appgroup models/insightface/models/antelopev2 /models/insightface/models/antelopev2
COPY --chown=appuser:appgroup app /srv/app

RUN set -eux; \
    test -f /models/embeddinggemma-2/onnx/vision_encoder_quantized.onnx; \
    test -f /models/embeddinggemma-2/onnx/vision_encoder_quantized.onnx_data; \
    test -f /models/embeddinggemma-2/onnx/model_quantized.onnx; \
    test -f /models/embeddinggemma-2/onnx/model_quantized.onnx_data; \
    test -f /models/embeddinggemma-2/onnx/config.json; \
    test -f /models/embeddinggemma-2/onnx/tokenizer.json; \
    python -c "from pathlib import Path; raw = Path('/models/embeddinggemma-2/onnx/model_quantized.onnx').read_bytes(); assert b'_mt_ov_rope_pos_2d' in raw, 'model_quantized.onnx must have OpenVINO 2D RoPE position_ids patch'"; \
    test -f /models/insightface/models/antelopev2/glintr100.onnx; \
    test -f /models/insightface/models/antelopev2/scrfd_10g_bnkps.onnx; \
    test ! -e /models/qa-clip; \
    test ! -e /models/insightface/models/buffalo_l; \
    python -c "import app.server, rapidocr, insightface; assert hasattr(app.server, 'app')"; \
    python -c "from importlib import metadata as m; names = sorted({(dist.metadata.get('Name') or '').lower() for dist in m.distributions() if (dist.metadata.get('Name') or '').lower().startswith('opencv')}); assert names == ['opencv-python-headless'], names"; \
    for unwanted_pkg in clinfo intel-opencl-icd intel-media-va-driver-non-free libdrm2 libze1 libze-intel-gpu1 mesa-opencl-icd mesa-vulkan-drivers ocl-icd-libopencl1 xserver-xorg-video-intel; do ! dpkg-query -W "${unwanted_pkg}" >/dev/null 2>&1; done

USER appuser

EXPOSE 8060

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD sh -c "python -c \"import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8060') + '/', timeout=3)\" || exit 1"

CMD ["sh", "-c", "uvicorn app.server:app --host 0.0.0.0 --port ${PORT:-8060} --log-level $(printf '%s' \"${LOG_LEVEL:-warning}\" | tr '[:upper:]' '[:lower:]')"]
