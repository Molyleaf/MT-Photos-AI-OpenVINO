# syntax=docker/dockerfile:1.7
# molyleaf/mt-photos-ai-openvino:3.0.0
# Single-container, permanent-memory-resident high-concurrency AI service:
#   - app/wemm:        WeMM-Embedding-2B (official 512d MRL, branchless Block-Schur zero-If INT8_ASYM,
#                      GPU: V=f16 / B=f32, CPU: V=f32 / B=f32, AUTO Intel GPU / CPU),
#                      8K context, dynamic res_256 aspect-ratio vision, OpenAI /v1/embeddings + MT-Photos /clip/*
#   - app/rapidocr:    RapidOCR (>=3.10.1, OpenVINO CPU multi-instance pool, models baked into image)
#   - app/insightface: InsightFace (>=2.2, antelopev2, ORT + OpenVINO EP CPU multi-worker pool)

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
    python -c "from importlib import metadata as m; names = {(dist.metadata.get('Name') or '').lower() for dist in m.distributions()}; assert {'fastapi', 'insightface', 'onnx', 'onnxruntime', 'onnxruntime-ep-openvino', 'openvino', 'rapidocr', 'tokenizers', 'uvicorn'}.issubset(names), sorted(names); assert not (names & {'albumentations', 'qwen-vl-utils', 'torch', 'transformers', 'transitions'}), sorted(names)"; \
    rm -f /srv/pyproject.toml /srv/uv.lock /srv/.python-version; \
    chown -R appuser:appgroup "${APP_HOME}"

FROM python:3.14-slim-trixie

LABEL org.opencontainers.image.title="mt-photos-ai-openvino" \
      org.opencontainers.image.version="3.0.0" \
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
    EMBEDDING_DEVICE=AUTO \
    EMBEDDING_MIN_PIXELS=4096 \
    EMBEDDING_MAX_PIXELS=262144 \
    EMBEDDING_NUM_STREAMS=auto \
    EMBEDDING_NUM_THREADS=0 \
    TEXT_CLIP_CONTEXT_LENGTH=8192 \
    TEXT_BATCH_MAX_SIZE=16 \
    TEXT_BATCH_MAX_TOKENS=8192 \
    TEXT_BATCH_WAIT_MS=2 \
    OPENAI_EMBEDDING_MODEL_NAME=wemm-embedding-2b \
    OPENAI_EMBEDDING_CONTEXT_LENGTH=8192 \
    OCR_NUM_WORKERS=0 \
    FACE_NUM_WORKERS=0 \
    MAX_CONCURRENT_REQUESTS=64 \
    PREWARM_MODELS=true \
    MODEL_PATH=/models \
    WEMM_MODEL_DIR=/models/wemm-embedding-2b/ov \
    OV_CACHE_DIR=/cache/openvino

RUN rm -f /etc/apt/sources.list \
    && rm -rf /etc/apt/sources.list.d/*

COPY sources.list /etc/apt/sources.list
COPY sources.sid.list /etc/apt/sources.list.d/sid.list
COPY intel-gpu-runtime.pref /etc/apt/preferences.d/intel-gpu-runtime

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        libdrm2 \
        libglib2.0-0 \
        libgomp1 \
        libze1 \
        ocl-icd-libopencl1; \
    apt-get install -y --no-install-recommends -t sid \
        intel-opencl-icd \
        libze-intel-gpu1; \
    rm -f /etc/apt/sources.list.d/sid.list /etc/apt/preferences.d/intel-gpu-runtime; \
    groupadd --gid "${APP_GID}" appgroup; \
    useradd --uid "${APP_UID}" --gid "${APP_GID}" --create-home --home-dir "${APP_HOME}" --shell /usr/sbin/nologin appuser; \
    mkdir -p /cache/openvino /models/wemm-embedding-2b/ov /models/insightface/models/antelopev2 "${APP_HOME}"; \
    chmod -R 777 /cache; \
    chown -R appuser:appgroup /srv /cache /models "${APP_HOME}"

COPY --from=builder --chown=appuser:appgroup /home/appuser/.venv /home/appuser/.venv

RUN set -eux; \
    RAPIDOCR_MODEL_ROOT="$(python -c "import pathlib, rapidocr; print(pathlib.Path(rapidocr.__file__).resolve().parent / 'models')")"; \
    mkdir -p "${RAPIDOCR_MODEL_ROOT}"; \
    python -c "from rapidocr import EngineType, RapidOCR; RapidOCR(params={'Det.engine_type': EngineType.OPENVINO, 'Cls.engine_type': EngineType.OPENVINO, 'Rec.engine_type': EngineType.OPENVINO})"; \
    ls -lh "${RAPIDOCR_MODEL_ROOT}"; \
    chown -R appuser:appgroup "${RAPIDOCR_MODEL_ROOT}"

COPY --chown=appuser:appgroup models/wemm-embedding-2b/ov/vision_encoder.xml /models/wemm-embedding-2b/ov/vision_encoder.xml
COPY --chown=appuser:appgroup models/wemm-embedding-2b/ov/vision_encoder.bin /models/wemm-embedding-2b/ov/vision_encoder.bin
COPY --chown=appuser:appgroup models/wemm-embedding-2b/ov/backbone.xml /models/wemm-embedding-2b/ov/backbone.xml
COPY --chown=appuser:appgroup models/wemm-embedding-2b/ov/backbone.bin /models/wemm-embedding-2b/ov/backbone.bin
COPY --chown=appuser:appgroup models/wemm-embedding-2b/ov/embed_tokens_bf16_u16.npy /models/wemm-embedding-2b/ov/embed_tokens_bf16_u16.npy
COPY --chown=appuser:appgroup models/wemm-embedding-2b/ov/config.json /models/wemm-embedding-2b/ov/config.json
COPY --chown=appuser:appgroup models/wemm-embedding-2b/ov/tokenizer.json /models/wemm-embedding-2b/ov/tokenizer.json
COPY --chown=appuser:appgroup models/insightface/models/antelopev2 /models/insightface/models/antelopev2
COPY --chown=appuser:appgroup app /srv/app

RUN set -eux; \
    test -f /models/wemm-embedding-2b/ov/vision_encoder.xml; \
    test -f /models/wemm-embedding-2b/ov/vision_encoder.bin; \
    test -f /models/wemm-embedding-2b/ov/backbone.xml; \
    test -f /models/wemm-embedding-2b/ov/backbone.bin; \
    test -f /models/wemm-embedding-2b/ov/embed_tokens_bf16_u16.npy; \
    test -f /models/wemm-embedding-2b/ov/config.json; \
    test -f /models/wemm-embedding-2b/ov/tokenizer.json; \
    python -c "from collections import Counter; import openvino as ov; m = ov.Core().read_model('/models/wemm-embedding-2b/ov/backbone.xml'); c = Counter(op.get_type_name() for op in m.get_ops()); assert c.get('If', 0) == 0, f'Expected 0 If nodes, got {c.get(\"If\", 0)}'; assert c.get('Loop', 0) == 18, f'Expected 18 Loop nodes, got {c.get(\"Loop\", 0)}'; ps = m.outputs[0].get_partial_shape(); assert ps.rank.is_static and ps.rank.get_length() == 2 and ps[1].is_static and ps[1].get_length() == 512, f'Expected [B, 512] output, got {ps}'"; \
    test -f /models/insightface/models/antelopev2/glintr100.onnx; \
    test -f /models/insightface/models/antelopev2/scrfd_10g_bnkps.onnx; \
    test ! -e /models/embeddinggemma-2; \
    test ! -e /models/qa-clip; \
    test ! -e /models/insightface/models/buffalo_l; \
    python -c "import app, app.server, rapidocr, insightface; assert app.__version__ == '3.0.0'; assert hasattr(app.server, 'app')"; \
    python -c "from importlib import metadata as m; names = sorted({(dist.metadata.get('Name') or '').lower() for dist in m.distributions() if (dist.metadata.get('Name') or '').lower().startswith('opencv')}); assert names == ['opencv-python-headless'], names"; \
    python -c "from importlib import metadata as m; names = {(dist.metadata.get('Name') or '').lower() for dist in m.distributions()}; assert not (names & {'qwen-vl-utils', 'torch', 'transformers'}), sorted(names)"; \
    python -c "import ast, pathlib; banned = {'PIL', 'torch', 'transformers', 'qwen_vl_utils'}; [(_ for _ in ()).throw(AssertionError(f'{p} imports {mod}')) for p in pathlib.Path('/srv/app').rglob('*.py') for node in ast.walk(ast.parse(p.read_text('utf-8'))) for mod in ([a.name.split('.')[0] for a in node.names] if isinstance(node, ast.Import) else ([node.module.split('.')[0]] if isinstance(node, ast.ImportFrom) and node.module else [])) if mod in banned]"; \
    for required_pkg in intel-opencl-icd libze-intel-gpu1 libze1 ocl-icd-libopencl1; do dpkg-query -W "${required_pkg}" >/dev/null 2>&1; done; \
    for unwanted_pkg in clinfo intel-media-va-driver-non-free mesa-vulkan-drivers xserver-xorg-video-intel; do ! dpkg-query -W "${unwanted_pkg}" >/dev/null 2>&1; done

USER appuser

EXPOSE 8060

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD sh -c "python -c \"import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8060') + '/', timeout=3)\" || exit 1"

CMD ["sh", "-c", "uvicorn app.server:app --host 0.0.0.0 --port ${PORT:-8060} --log-level $(printf '%s' \"${LOG_LEVEL:-warning}\" | tr '[:upper:]' '[:lower:]')"]
