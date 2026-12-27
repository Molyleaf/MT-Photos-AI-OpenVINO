from __future__ import annotations

import importlib
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
LOG_FILE = PROJECT_ROOT / "server.log"
LOG_NAMESPACE = "mt_photos_ai"
LOG_FORMAT = "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
_HANDLER_FLAG = "_mt_photos_ai_handler"

API_AUTH_KEY_DEFAULT = "mt_photos_ai_extra"
DEFAULT_SERVER_PORT = 8060
INSIGHTFACE_MODEL_NAME = "antelopev2"
EMBEDDING_DIMS = 768
DEFAULT_MAX_SOFT_TOKENS = 280
DEFAULT_TEXT_PROMPT_PREFIX = "task: search result | query: "
DEFAULT_TEXT_CONTEXT_LENGTH = 512

_KNOWN_LOGGER_NAMES = (
    LOG_NAMESPACE,
    f"{LOG_NAMESPACE}.server",
    f"{LOG_NAMESPACE}.engine",
    f"{LOG_NAMESPACE}.embeddinggemma",
    f"{LOG_NAMESPACE}.rapidocr",
    f"{LOG_NAMESPACE}.insightface",
    "uvicorn",
    "uvicorn.error",
    "uvicorn.access",
    "rapidocr",
    "rapidocr.utils.log",
    "RapidOCR",
)

_WINDOWS_DLL_HANDLES: list[Any] = []
_WINDOWS_DLL_PATHS: set[str] = set()
_PF_AVX512F_INSTRUCTIONS_AVAILABLE = 41

LOG = logging.getLogger(f"{LOG_NAMESPACE}.engine")


def as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def detect_cpu_avx512_vnni() -> bool:
    """Detect AVX-512 VNNI support on Linux (/proc/cpuinfo) or best-effort on Windows."""
    if sys.platform.startswith("linux"):
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            try:
                for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("flags"):
                        _, _, raw_flags = line.partition(":")
                        return "avx512_vnni" in set(raw_flags.strip().split())
            except OSError:
                return False
        return False

    if os.name == "nt":
        try:
            import ctypes

            is_present = ctypes.windll.kernel32.IsProcessorFeaturePresent
            is_present.argtypes = [ctypes.c_uint]
            is_present.restype = ctypes.c_bool
            return bool(is_present(_PF_AVX512F_INSTRUCTIONS_AVAILABLE))
        except Exception:
            return False

    return False


def prepare_windows_openvino_runtime() -> None:
    if os.name != "nt":
        return
    add_dll_directory = getattr(os, "add_dll_directory", None)
    if not callable(add_dll_directory):
        return

    candidate_dirs: list[Path] = []
    try:
        ov_mod = importlib.import_module("openvino")
        ov_root = Path(getattr(ov_mod, "__file__", "")).resolve().parent
        candidate_dirs.extend([ov_root, ov_root / "libs", ov_root / "lib"])
    except Exception:
        return

    for candidate in candidate_dirs:
        resolved = candidate.expanduser().resolve()
        normalized = str(resolved)
        if not resolved.is_dir() or normalized in _WINDOWS_DLL_PATHS:
            continue
        _WINDOWS_DLL_HANDLES.append(add_dll_directory(normalized))
        _WINDOWS_DLL_PATHS.add(normalized)

    if _WINDOWS_DLL_PATHS:
        existing = {
            entry.strip().lower()
            for entry in os.environ.get("PATH", "").split(os.pathsep)
            if entry.strip()
        }
        missing = [p for p in _WINDOWS_DLL_PATHS if p.lower() not in existing]
        if missing:
            os.environ["PATH"] = os.pathsep.join([*missing, os.environ.get("PATH", "")])


@dataclass(frozen=True, slots=True)
class ServerSettings:
    api_auth_key: str
    log_level_name: str
    log_level_value: int
    port: int


@dataclass(frozen=True, slots=True)
class EngineSettings:
    model_base_path: Path
    embedding_model_dir: Path
    insightface_root: Path
    insightface_model_root: Path
    ov_cache_dir: Path
    max_soft_tokens: int
    text_prompt_prefix: str
    text_context_length: int
    prefer_int8: bool
    embedding_num_streams: int
    text_max_batch_size: int
    text_batch_wait_seconds: float
    ocr_num_workers: int
    face_num_workers: int
    face_intra_op_threads: int
    preprocess_workers: int
    max_concurrent_requests: int
    prewarm_models: bool


def resolve_log_level() -> tuple[str, int]:
    configured = str(os.environ.get("LOG_LEVEL", "WARNING")).strip().upper() or "WARNING"
    level_value = getattr(logging, configured, logging.WARNING)
    level_name = logging.getLevelName(level_value)
    if not isinstance(level_name, str):
        return "WARNING", int(logging.WARNING)
    return level_name, int(level_value)


def load_server_settings() -> ServerSettings:
    level_name, level_value = resolve_log_level()
    return ServerSettings(
        api_auth_key=os.environ.get("API_AUTH_KEY", API_AUTH_KEY_DEFAULT),
        log_level_name=level_name,
        log_level_value=level_value,
        port=as_int(os.environ.get("PORT"), DEFAULT_SERVER_PORT),
    )


def load_engine_settings() -> EngineSettings:
    cpu_count = max(1, os.cpu_count() or 4)
    model_base_path = Path(
        os.environ.get("MODEL_PATH", str(PROJECT_ROOT / "models"))
    ).expanduser().resolve()

    emb_dir_raw = str(os.environ.get("EMBEDDING_GEMMA2_MODEL_DIR", "")).strip()
    embedding_model_dir = (
        Path(emb_dir_raw).expanduser().resolve()
        if emb_dir_raw
        else (model_base_path / "embeddinggemma-2" / "onnx").resolve()
    )

    ov_cache_raw = str(os.environ.get("OV_CACHE_DIR", "")).strip()
    ov_cache_dir = (
        Path(ov_cache_raw).expanduser().resolve()
        if ov_cache_raw
        else (PROJECT_ROOT / "cache" / "openvino").resolve()
    )
    ov_cache_dir.mkdir(parents=True, exist_ok=True)

    default_parallel = 2 if cpu_count >= 4 else 1
    ocr_workers = max(1, as_int(os.environ.get("OCR_NUM_WORKERS"), default_parallel))
    face_workers = max(1, as_int(os.environ.get("FACE_NUM_WORKERS"), default_parallel))
    default_face_threads = max(2, min(8, cpu_count // max(1, face_workers)))
    face_threads = max(1, as_int(os.environ.get("FACE_INTRA_OP_THREADS"), default_face_threads))

    return EngineSettings(
        model_base_path=model_base_path,
        embedding_model_dir=embedding_model_dir,
        insightface_root=model_base_path / "insightface",
        insightface_model_root=model_base_path / "insightface" / "models",
        ov_cache_dir=ov_cache_dir,
        max_soft_tokens=max(
            70,
            as_int(os.environ.get("EMBEDDING_MAX_SOFT_TOKENS"), DEFAULT_MAX_SOFT_TOKENS),
        ),
        text_prompt_prefix=os.environ.get("TEXT_CLIP_PROMPT_PREFIX", DEFAULT_TEXT_PROMPT_PREFIX),
        text_context_length=max(
            32,
            as_int(os.environ.get("TEXT_CLIP_CONTEXT_LENGTH"), DEFAULT_TEXT_CONTEXT_LENGTH),
        ),
        prefer_int8=as_bool(os.environ.get("TEXT_CLIP_PREFER_INT8"), True),
        embedding_num_streams=max(
            0,
            as_int(os.environ.get("EMBEDDING_NUM_STREAMS"), default_parallel),
        ),
        text_max_batch_size=max(1, as_int(os.environ.get("TEXT_BATCH_MAX_SIZE"), 16)),
        text_batch_wait_seconds=max(
            0.0,
            as_float(os.environ.get("TEXT_BATCH_WAIT_MS"), 2.0) / 1000.0,
        ),
        ocr_num_workers=ocr_workers,
        face_num_workers=face_workers,
        face_intra_op_threads=face_threads,
        preprocess_workers=max(2, min(16, as_int(os.environ.get("PREPROCESS_WORKERS"), cpu_count))),
        max_concurrent_requests=max(8, as_int(os.environ.get("MAX_CONCURRENT_REQUESTS"), 64)),
        prewarm_models=as_bool(os.environ.get("PREWARM_MODELS"), True),
    )


def configure_logging() -> None:
    settings = load_server_settings()
    root_ns = logging.getLogger(LOG_NAMESPACE)
    root_ns.setLevel(settings.log_level_value)
    root_ns.propagate = False
    for name in _KNOWN_LOGGER_NAMES:
        logging.getLogger(name).setLevel(settings.log_level_value)

    formatter = logging.Formatter(LOG_FORMAT)
    existing = [h for h in root_ns.handlers if getattr(h, _HANDLER_FLAG, False)]
    if existing:
        for handler in existing:
            handler.setLevel(settings.log_level_value)
            handler.setFormatter(formatter)
        return

    console = logging.StreamHandler()
    console.setLevel(settings.log_level_value)
    console.setFormatter(formatter)
    setattr(console, _HANDLER_FLAG, True)
    root_ns.addHandler(console)

    if sys.platform == "win32":
        try:
            file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8", mode="a")
        except OSError:
            return
        file_handler.setLevel(settings.log_level_value)
        file_handler.setFormatter(formatter)
        setattr(file_handler, _HANDLER_FLAG, True)
        root_ns.addHandler(file_handler)
