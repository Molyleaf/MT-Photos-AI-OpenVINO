from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from app.config import INSIGHTFACE_MODEL_NAME, LOG_NAMESPACE
from app.image_io import as_contiguous_bgr_uint8
from app.schemas import FacialArea, RepresentResult

from .align import align_face_bgr

LOG = logging.getLogger(f"{LOG_NAMESPACE}.insightface")

_EP_LOCK = threading.Lock()
_REGISTERED_EP_NAME: str | None = None
_BATCH_DIM_PARAM = "batch"


def _ensure_ort_openvino_ep_registered(ort_mod: Any) -> tuple[str, bool]:
    """Register standalone `onnxruntime-ep-openvino` plugin EP (or use bundled EP). No fallback."""
    global _REGISTERED_EP_NAME
    with _EP_LOCK:
        if _REGISTERED_EP_NAME is not None:
            return _REGISTERED_EP_NAME, True

        try:
            import onnxruntime_ep_openvino as ov_ep
        except ImportError:
            ov_ep = None

        if ov_ep is not None:
            ep_name = str(ov_ep.get_ep_name())
            lib_path = str(ov_ep.get_library_path())
            register_fn = getattr(ort_mod, "register_execution_provider_library", None)
            if not callable(register_fn):
                raise RuntimeError(
                    "onnxruntime does not expose register_execution_provider_library(). "
                    "No silent fallback is allowed."
                )
            try:
                register_fn(ep_name, lib_path)
            except Exception as exc:
                if "already registered" not in str(exc).lower():
                    raise RuntimeError(
                        f"Failed to register OpenVINO plugin EP from {lib_path}: {exc}"
                    ) from exc
            _REGISTERED_EP_NAME = ep_name
            return ep_name, True

        if "OpenVINOExecutionProvider" in [str(p) for p in ort_mod.get_available_providers()]:
            return "OpenVINOExecutionProvider", False

        raise RuntimeError(
            "OpenVINOExecutionProvider is unavailable in ONNX Runtime. "
            "Install onnxruntime-ep-openvino. No silent fallback is allowed."
        )


def select_ort_openvino_cpu_devices(ort_mod: Any, ep_name: str) -> tuple[list[Any], list[str]]:
    """Bind strictly to OpenVINO CPU device under the registered plugin EP."""
    ep_devices = [
        dev for dev in ort_mod.get_ep_devices() if str(getattr(dev, "ep_name", "")) == ep_name
    ]

    def _ov_name(device: Any) -> str:
        meta = getattr(device, "ep_metadata", {}) or {}
        return str(meta.get("ov_device", "")).strip().upper()

    matched = [
        dev for dev in ep_devices if _ov_name(dev) == "CPU" or _ov_name(dev).startswith("CPU.")
    ][:1]
    if not matched:
        available = [_ov_name(d) for d in ep_devices]
        raise RuntimeError(
            f"OpenVINO plugin EP has no CPU device (available={available}). "
            "No silent fallback is allowed."
        )
    return matched, [_ov_name(d) for d in matched]


def _copy_model_file(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"InsightFace required model missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size == src.stat().st_size and dst.stat().st_mtime_ns >= src.stat().st_mtime_ns:
        return
    tmp = dst.with_suffix(f"{dst.suffix}.tmp")
    try:
        shutil.copyfile(src, tmp)
        shutil.copystat(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def _prepare_dynamic_batch_recognition_model(src: Path, dst: Path) -> None:
    """Ensure glintr100.onnx output dim 0 is dynamic so batched recognition runs warning-free."""
    if not src.is_file():
        raise FileNotFoundError(f"InsightFace recognition model missing: {src}")
    import onnx

    if dst.is_file() and dst.stat().st_mtime_ns >= src.stat().st_mtime_ns:
        try:
            existing = onnx.load(str(dst))
            dims = existing.graph.output[0].type.tensor_type.shape.dim
            if dims and not dims[0].HasField("dim_value"):
                return
        except Exception:
            pass

    model = onnx.load(str(src))
    dims = model.graph.output[0].type.tensor_type.shape.dim
    if not dims or not dims[0].HasField("dim_value"):
        _copy_model_file(src, dst)
        return

    dims[0].ClearField("dim_value")
    dims[0].dim_param = _BATCH_DIM_PARAM
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(f"{dst.suffix}.tmp")
    try:
        onnx.save(model, str(tmp))
        shutil.copystat(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def _validate_and_lock_face_app(face_app: Any) -> None:
    models_map = getattr(face_app, "models", {})
    loaded_tasks = set(models_map.keys())
    if loaded_tasks != {"detection", "recognition"}:
        raise RuntimeError(f"Unexpected InsightFace modules loaded: {sorted(loaded_tasks)}")

    det_model = face_app.det_model
    rec_model = models_map["recognition"]
    det_model.prepare(0, input_size=(640, 640), det_thresh=0.5)
    rec_model.prepare(0)
    face_app.det_thresh = 0.5
    face_app.det_size = (640, 640)

    for task_name in ("detection", "recognition"):
        session = getattr(models_map[task_name], "session", None)
        if session is None:
            raise RuntimeError(f"InsightFace {task_name} session missing.")
        providers = [str(p) for p in session.get_providers()]
        if not providers or providers[0] != "OpenVINOExecutionProvider":
            raise RuntimeError(
                f"InsightFace {task_name} primary provider must be OpenVINOExecutionProvider, "
                f"got {providers}. No silent fallback is allowed."
            )
        session.disable_fallback()


class InsightFaceEngine:
    """
    Multi-worker permanent-resident InsightFace (antelopev2 + ORT OpenVINO EP CPU) pool
    with high-performance ORT arena/mem-pattern enabled and batched recognition per image.
    """

    def __init__(
        self,
        *,
        insightface_root: Path,
        insightface_model_root: Path,
        ov_cache_dir: Path,
        num_workers: int = 2,
        intra_op_threads: int = 4,
    ) -> None:
        self._insightface_root = insightface_root
        self._insightface_model_root = insightface_model_root
        self._ov_cache_dir = ov_cache_dir
        self.num_workers = max(1, num_workers)
        self.intra_op_threads = max(1, intra_op_threads)
        self._workers: list[Any] = []
        self._executor: ThreadPoolExecutor | None = None
        self._queue: asyncio.Queue[Any] | None = None
        self._bound_loop: asyncio.AbstractEventLoop | None = None
        self._init_lock = threading.Lock()

    def _prepare_runtime_root(self) -> Path:
        source_dir = self._insightface_model_root / INSIGHTFACE_MODEL_NAME
        if not source_dir.is_dir():
            raise FileNotFoundError(
                f"InsightFace {INSIGHTFACE_MODEL_NAME} model directory missing: {source_dir}"
            )
        runtime_root = self._insightface_root / "_runtime_models"
        target_dir = runtime_root / "models" / INSIGHTFACE_MODEL_NAME
        target_dir.mkdir(parents=True, exist_ok=True)
        _copy_model_file(source_dir / "scrfd_10g_bnkps.onnx", target_dir / "scrfd_10g_bnkps.onnx")
        _prepare_dynamic_batch_recognition_model(
            source_dir / "glintr100.onnx",
            target_dir / "glintr100.onnx",
        )
        return runtime_root

    def _create_worker(
        self,
        runtime_root: Path,
        ep_name: str,
        is_plugin_ep: bool,
        ep_devices: list[Any] | None,
    ) -> Any:
        import onnxruntime as ort
        from insightface.app import FaceAnalysis

        sess_options = ort.SessionOptions()
        sess_options.enable_cpu_mem_arena = True
        sess_options.enable_mem_pattern = True
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_options.inter_op_num_threads = 1
        sess_options.intra_op_num_threads = self.intra_op_threads

        provider_options: dict[str, str] = {"cache_dir": str(self._ov_cache_dir)}
        if is_plugin_ep and ep_devices:
            provider_options["load_config"] = json.dumps(
                {
                    "CPU": {
                        "INFERENCE_NUM_THREADS": str(self.intra_op_threads),
                        "PERFORMANCE_HINT": "LATENCY",
                    }
                }
            )
            sess_options.add_provider_for_devices(ep_devices, provider_options)
            init_kwargs: dict[str, Any] = {
                "name": INSIGHTFACE_MODEL_NAME,
                "root": str(runtime_root),
                "allowed_modules": ["detection", "recognition"],
                "providers": [],
                "provider_options": None,
                "sess_options": sess_options,
                "static_shape_sessions": False,
            }
        else:
            provider_options["device_type"] = "CPU"
            provider_options["num_of_threads"] = str(self.intra_op_threads)
            init_kwargs = {
                "name": INSIGHTFACE_MODEL_NAME,
                "root": str(runtime_root),
                "allowed_modules": ["detection", "recognition"],
                "providers": [ep_name],
                "provider_options": [provider_options],
                "sess_options": sess_options,
                "static_shape_sessions": False,
            }

        face_app = FaceAnalysis(**init_kwargs)
        _validate_and_lock_face_app(face_app)
        return face_app

    def load(self, *, prewarm: bool = True) -> dict[str, Any]:
        with self._init_lock:
            if self._workers:
                return {"workers": len(self._workers), "status": "resident"}
            import onnxruntime as ort

            runtime_root = self._prepare_runtime_root()
            ep_name, is_plugin_ep = _ensure_ort_openvino_ep_registered(ort)
            ep_devices: list[Any] | None = None
            if is_plugin_ep:
                ep_devices, _ = select_ort_openvino_cpu_devices(ort, ep_name)

            workers = [
                self._create_worker(runtime_root, ep_name, is_plugin_ep, ep_devices)
                for _ in range(self.num_workers)
            ]
            if prewarm:
                dummy_det = np.zeros((320, 320, 3), dtype=np.uint8)
                for worker in workers:
                    worker.det_model.detect(dummy_det, max_num=0, metric="default")
                    rec_model = worker.models["recognition"]
                    rec_size = int(rec_model.input_size[0])
                    rec_model.get_feat([np.zeros((rec_size, rec_size, 3), dtype=np.uint8)])

            self._workers = workers
            self._executor = ThreadPoolExecutor(
                max_workers=self.num_workers,
                thread_name_prefix="face-pool",
            )
            LOG.info(
                "Resident InsightFace (%s) ready: workers=%s intra_threads=%s ep=%s(CPU)",
                INSIGHTFACE_MODEL_NAME,
                self.num_workers,
                self.intra_op_threads,
                ep_name,
            )
            return {
                "workers": self.num_workers,
                "intra_op_threads": self.intra_op_threads,
                "status": "resident",
            }

    @staticmethod
    def _run_on_worker(face_app: Any, image_bgr: np.ndarray) -> list[RepresentResult]:
        det_model = face_app.det_model
        rec_model = face_app.models["recognition"]
        detections, kpss = det_model.detect(image_bgr, max_num=0, metric="default")
        detections = np.asarray(detections, dtype=np.float32)
        if detections.shape[0] == 0:
            return []
        if kpss is None:
            raise RuntimeError("InsightFace detector returned faces without 5-point landmarks.")
        kpss_arr = np.asarray(kpss, dtype=np.float32)
        rec_size = int(rec_model.input_size[0])

        aligned_faces: list[np.ndarray] = []
        meta: list[tuple[np.ndarray, float]] = []
        for idx in range(detections.shape[0]):
            bbox = detections[idx, 0:4]
            score = float(detections[idx, 4])
            aligned_faces.append(align_face_bgr(image_bgr, kpss_arr[idx], rec_size))
            meta.append((bbox, score))

        features = np.asarray(rec_model.get_feat(aligned_faces), dtype=np.float32)
        if features.ndim == 1:
            features = features.reshape(1, -1)

        results: list[RepresentResult] = []
        for idx, (bbox, score) in enumerate(meta):
            x1, y1, x2, y2 = [float(v) for v in bbox]
            results.append(
                RepresentResult(
                    embedding=features[idx].astype(np.float32, copy=False).tolist(),
                    facial_area=FacialArea(
                        x=int(round(x1)),
                        y=int(round(y1)),
                        w=max(0, int(round(x2 - x1))),
                        h=max(0, int(round(y2 - y1))),
                    ),
                    face_confidence=float(score),
                )
            )
        return results

    def _ensure_ready(self) -> tuple[asyncio.Queue[Any], ThreadPoolExecutor]:
        if not self._workers:
            self.load(prewarm=False)
        loop = asyncio.get_running_loop()
        if self._queue is None or self._bound_loop is not loop:
            self._bound_loop = loop
            queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=len(self._workers))
            for worker in self._workers:
                queue.put_nowait(worker)
            self._queue = queue
        assert self._executor is not None
        return self._queue, self._executor

    async def infer_async(self, image: np.ndarray) -> list[RepresentResult]:
        prepared = as_contiguous_bgr_uint8(image, context="InsightFace")
        queue, executor = self._ensure_ready()
        worker = await queue.get()
        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(executor, self._run_on_worker, worker, prepared)
        finally:
            queue.put_nowait(worker)

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        self._workers.clear()
        self._queue = None
