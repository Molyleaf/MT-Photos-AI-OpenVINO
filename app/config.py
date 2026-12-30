"""Runtime configuration, hardware topology detection (NUMA/cgroup/AVX-512 VNNI), logging, and Windows OpenVINO DLL setup."""

from __future__ import annotations

import importlib
import logging
import math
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
EMBEDDING_DIMS = 512
DEFAULT_EMBEDDING_DEVICE = "AUTO"
DEFAULT_EMBEDDING_MIN_PIXELS = 4096
DEFAULT_EMBEDDING_MAX_PIXELS = 262144  # res_256: 512x512 -> 256 merged vision tokens
DEFAULT_TEXT_PROMPT_PREFIX = ""
EMBEDDING_NATIVE_MAX_CONTEXT_LENGTH = 8192
EMBEDDING_ARCH_MAX_CONTEXT_LENGTH = 262144
DEFAULT_TEXT_CONTEXT_LENGTH = EMBEDDING_NATIVE_MAX_CONTEXT_LENGTH
DEFAULT_OPENAI_EMBEDDING_MODEL = "wemm-embedding-2b"
DEFAULT_OPENAI_TEXT_PROMPT_PREFIX = ""
DEFAULT_OPENAI_TEXT_CONTEXT_LENGTH = EMBEDDING_NATIVE_MAX_CONTEXT_LENGTH
DEFAULT_TEXT_MAX_BATCH_TOKENS = 8192
OPENAI_MAX_EMBEDDING_INPUTS = 2048

_KNOWN_LOGGER_NAMES = (
    LOG_NAMESPACE,
    f"{LOG_NAMESPACE}.server",
    f"{LOG_NAMESPACE}.engine",
    f"{LOG_NAMESPACE}.wemm",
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


def as_context_length(value: Any, default: int) -> int:
    """Parse context length env value; supports integers as well as 'max'/'auto'."""
    if value is None:
        return default
    raw = str(value).strip().lower()
    if not raw or raw in {"auto", "default"}:
        return default
    if raw == "max":
        return EMBEDDING_NATIVE_MAX_CONTEXT_LENGTH
    return max(32, as_int(raw, default))


def as_streams_setting(value: Any, default: int = 0) -> int:
    """Parse stream count setting; 'auto' or <=0 means NUMA-aware automatic stream planning."""
    if value is None:
        return default
    raw = str(value).strip().lower()
    if not raw or raw == "auto":
        return 0
    return max(0, as_int(raw, default))


def detect_numa_node_count() -> int:
    """Detect online NUMA node count on Linux (returns 1 on Windows or single-socket hosts)."""
    if not sys.platform.startswith("linux"):
        return 1
    online_path = Path("/sys/devices/system/node/online")
    if not online_path.is_file():
        return 1
    try:
        raw = online_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not raw:
            return 1
        nodes = 0
        for part in raw.split(","):
            part = part.strip()
            if "-" in part:
                lo_s, hi_s = part.split("-", 1)
                nodes += max(0, int(hi_s) - int(lo_s) + 1)
            elif part:
                nodes += 1
        return max(1, nodes)
    except (OSError, ValueError):
        return 1


def detect_effective_cpu_count() -> int:
    """
    Detect usable CPU threads, honoring Linux sched_getaffinity and Docker cgroup v1/v2 quotas.
    """
    detected = max(1, os.cpu_count() or 4)
    if sys.platform.startswith("linux"):
        try:
            affinity = os.sched_getaffinity(0)
            if affinity:
                detected = min(detected, len(affinity))
        except (AttributeError, OSError):
            pass

        # cgroup v2: /sys/fs/cgroup/cpu.max -> "<quota> <period>" or "max <period>"
        cgroup_v2 = Path("/sys/fs/cgroup/cpu.max")
        if cgroup_v2.is_file():
            try:
                parts = cgroup_v2.read_text(encoding="utf-8", errors="ignore").strip().split()
                if len(parts) >= 2 and parts[0] != "max":
                    quota = int(parts[0])
                    period = int(parts[1])
                    if quota > 0 and period > 0:
                        detected = min(detected, max(1, math.ceil(quota / period)))
            except (OSError, ValueError):
                pass
        else:
            # cgroup v1 fallback
            quota_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
            period_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
            if quota_path.is_file() and period_path.is_file():
                try:
                    quota = int(quota_path.read_text(encoding="utf-8", errors="ignore").strip())
                    period = int(period_path.read_text(encoding="utf-8", errors="ignore").strip())
                    if quota > 0 and period > 0:
                        detected = min(detected, max(1, math.ceil(quota / period)))
                except (OSError, ValueError):
                    pass

    return max(1, detected)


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
    openai_embedding_model: str = DEFAULT_OPENAI_EMBEDDING_MODEL


@dataclass(frozen=True, slots=True)
class EngineSettings:
    model_base_path: Path
    embedding_model_dir: Path
    insightface_root: Path
    insightface_model_root: Path
    ov_cache_dir: Path
    embedding_device: str
    embedding_vision_device: str
    embedding_backbone_device: str
    embedding_min_pixels: int
    embedding_max_pixels: int
    text_prompt_prefix: str
    text_context_length: int
    embedding_num_streams: int
    text_max_batch_size: int
    text_batch_wait_seconds: float
    ocr_num_workers: int
    face_num_workers: int
    face_intra_op_threads: int
    preprocess_workers: int
    max_concurrent_requests: int
    prewarm_models: bool
    openai_text_prompt_prefix: str = DEFAULT_OPENAI_TEXT_PROMPT_PREFIX
    openai_text_context_length: int = DEFAULT_OPENAI_TEXT_CONTEXT_LENGTH
    text_max_batch_tokens: int = DEFAULT_TEXT_MAX_BATCH_TOKENS
    embedding_num_threads: int = 0
    ocr_intra_op_threads: int = 0


def resolve_log_level() -> tuple[str, int]:
    configured = str(os.environ.get("LOG_LEVEL", "WARNING")).strip().upper() or "WARNING"
    level_value = getattr(logging, configured, logging.WARNING)
    level_name = logging.getLevelName(level_value)
    if not isinstance(level_name, str):
        return "WARNING", int(logging.WARNING)
    return level_name, int(level_value)


def load_server_settings() -> ServerSettings:
    level_name, level_value = resolve_log_level()
    openai_model = (
        str(os.environ.get("OPENAI_EMBEDDING_MODEL_NAME", DEFAULT_OPENAI_EMBEDDING_MODEL)).strip()
        or DEFAULT_OPENAI_EMBEDDING_MODEL
    )
    return ServerSettings(
        api_auth_key=os.environ.get("API_AUTH_KEY", API_AUTH_KEY_DEFAULT),
        log_level_name=level_name,
        log_level_value=level_value,
        port=as_int(os.environ.get("PORT"), DEFAULT_SERVER_PORT),
        openai_embedding_model=openai_model,
    )


def load_engine_settings() -> EngineSettings:
    host_cpu_count = max(1, os.cpu_count() or 4)
    cpu_count = detect_effective_cpu_count()
    numa_nodes = detect_numa_node_count()
    per_numa_cpus = max(1, cpu_count // numa_nodes)
    model_base_path = Path(
        os.environ.get("MODEL_PATH", str(PROJECT_ROOT / "models"))
    ).expanduser().resolve()

    emb_dir_raw = str(os.environ.get("WEMM_MODEL_DIR", "")).strip()
    embedding_model_dir = (
        Path(emb_dir_raw).expanduser().resolve()
        if emb_dir_raw
        else (model_base_path / "wemm-embedding-2b" / "ov").resolve()
    )

    ov_cache_raw = str(os.environ.get("OV_CACHE_DIR", "")).strip()
    ov_cache_dir = (
        Path(ov_cache_raw).expanduser().resolve()
        if ov_cache_raw
        else (PROJECT_ROOT / "cache" / "openvino").resolve()
    )
    ov_cache_dir.mkdir(parents=True, exist_ok=True)

    # Adaptive NUMA-aware worker & thread caps for dual-socket 2x24C (48C96T, 2 NUMA):
    # - Cap OCR <= 8 workers, Face <= 6 workers; keep per-worker intra_op_threads <= 8 and
    #   within a single NUMA node so OCR/Face never cause cross-socket traffic or starve WeMM bandwidth.
    default_ocr_workers = max(2, min(8, cpu_count // 4)) if cpu_count >= 4 else 1
    ocr_raw = as_streams_setting(os.environ.get("OCR_NUM_WORKERS"), 0)
    ocr_workers = ocr_raw if ocr_raw > 0 else default_ocr_workers
    ocr_per_numa = max(1, math.ceil(ocr_workers / numa_nodes))
    default_ocr_threads = max(2, min(8, per_numa_cpus // ocr_per_numa))
    ocr_threads_raw = as_int(os.environ.get("OCR_INTRA_OP_THREADS"), 0)
    ocr_threads = ocr_threads_raw if ocr_threads_raw > 0 else default_ocr_threads

    default_face_workers = max(2, min(6, cpu_count // 4)) if cpu_count >= 4 else 1
    face_raw = as_streams_setting(os.environ.get("FACE_NUM_WORKERS"), 0)
    face_workers = face_raw if face_raw > 0 else default_face_workers
    face_per_numa = max(1, math.ceil(face_workers / numa_nodes))
    default_face_threads = max(2, min(8, per_numa_cpus // face_per_numa))
    face_threads_raw = as_int(os.environ.get("FACE_INTRA_OP_THREADS"), 0)
    face_threads = face_threads_raw if face_threads_raw > 0 else default_face_threads

    # 0 = let OpenVINO NUMA-aware topology planner pick optimal physical core threads;
    # honor cgroup container quota if capped below host cores.
    emb_threads_raw = as_int(os.environ.get("EMBEDDING_NUM_THREADS"), 0)
    if emb_threads_raw > 0:
        emb_threads = emb_threads_raw
    elif cpu_count < host_cpu_count:
        emb_threads = cpu_count
    else:
        emb_threads = 0

    emb_device = (
        str(os.environ.get("EMBEDDING_DEVICE", DEFAULT_EMBEDDING_DEVICE)).strip()
        or DEFAULT_EMBEDDING_DEVICE
    )
    emb_vision_device = str(os.environ.get("EMBEDDING_VISION_DEVICE", "")).strip()
    emb_backbone_device = str(os.environ.get("EMBEDDING_BACKBONE_DEVICE", "")).strip()

    min_pixels = max(
        1024,
        as_int(os.environ.get("EMBEDDING_MIN_PIXELS"), DEFAULT_EMBEDDING_MIN_PIXELS),
    )
    max_pixels = max(
        min_pixels,
        as_int(os.environ.get("EMBEDDING_MAX_PIXELS"), DEFAULT_EMBEDDING_MAX_PIXELS),
    )

    return EngineSettings(
        model_base_path=model_base_path,
        embedding_model_dir=embedding_model_dir,
        insightface_root=model_base_path / "insightface",
        insightface_model_root=model_base_path / "insightface" / "models",
        ov_cache_dir=ov_cache_dir,
        embedding_device=emb_device,
        embedding_vision_device=emb_vision_device,
        embedding_backbone_device=emb_backbone_device,
        embedding_min_pixels=min_pixels,
        embedding_max_pixels=max_pixels,
        text_prompt_prefix=os.environ.get("TEXT_CLIP_PROMPT_PREFIX", DEFAULT_TEXT_PROMPT_PREFIX),
        text_context_length=as_context_length(
            os.environ.get("TEXT_CLIP_CONTEXT_LENGTH"),
            DEFAULT_TEXT_CONTEXT_LENGTH,
        ),
        embedding_num_streams=as_streams_setting(os.environ.get("EMBEDDING_NUM_STREAMS"), 0),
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
        openai_text_prompt_prefix=os.environ.get(
            "OPENAI_EMBEDDING_PROMPT_PREFIX",
            DEFAULT_OPENAI_TEXT_PROMPT_PREFIX,
        ),
        openai_text_context_length=as_context_length(
            os.environ.get("OPENAI_EMBEDDING_CONTEXT_LENGTH"),
            DEFAULT_OPENAI_TEXT_CONTEXT_LENGTH,
        ),
        text_max_batch_tokens=max(
            512,
            as_int(os.environ.get("TEXT_BATCH_MAX_TOKENS"), DEFAULT_TEXT_MAX_BATCH_TOKENS),
        ),
        embedding_num_threads=emb_threads,
        ocr_intra_op_threads=ocr_threads,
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
