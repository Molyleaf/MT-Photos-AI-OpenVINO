from __future__ import annotations

import types

import numpy as np
import pytest

from app.insightface import align_face_bgr, estimate_norm_matrix, select_ort_openvino_cpu_devices


def test_local_five_point_alignment() -> None:
    landmarks = np.array(
        [
            [40.0, 50.0],
            [75.0, 50.0],
            [58.0, 72.0],
            [43.0, 92.0],
            [72.0, 92.0],
        ],
        dtype=np.float32,
    )
    matrix = estimate_norm_matrix(landmarks, 112)
    assert matrix.shape == (2, 3)
    assert np.isfinite(matrix).all()

    img = np.full((160, 160, 3), 128, dtype=np.uint8)
    aligned = align_face_bgr(img, landmarks, 112)
    assert aligned.shape == (112, 112, 3)
    assert aligned.dtype == np.uint8
    assert aligned.flags.c_contiguous


def test_select_ort_openvino_cpu_devices() -> None:
    fake_gpu = types.SimpleNamespace(
        ep_name="OpenVINOExecutionProvider",
        ep_metadata={"ov_device": "GPU.0"},
    )
    fake_cpu = types.SimpleNamespace(
        ep_name="OpenVINOExecutionProvider",
        ep_metadata={"ov_device": "CPU"},
    )
    ort_both = types.SimpleNamespace(get_ep_devices=lambda: [fake_gpu, fake_cpu])
    devices, names = select_ort_openvino_cpu_devices(ort_both, "OpenVINOExecutionProvider")
    assert devices == [fake_cpu]
    assert names == ["CPU"]

    ort_gpu_only = types.SimpleNamespace(get_ep_devices=lambda: [fake_gpu])
    with pytest.raises(RuntimeError, match="No silent fallback"):
        select_ort_openvino_cpu_devices(ort_gpu_only, "OpenVINOExecutionProvider")
