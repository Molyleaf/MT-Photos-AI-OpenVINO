from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.config import PROJECT_ROOT
from app.embeddinggemma import (
    ROPE_POS_2D_NAME,
    build_image_prompt_ids,
    format_query_text,
    l2_normalize_embedding,
    load_special_tokens,
    preprocess_image,
)

MODEL_DIR = PROJECT_ROOT / "models" / "embeddinggemma-2" / "onnx"


def test_preprocess_and_prompt_formatting() -> None:
    rng = np.random.default_rng(7)
    bgr = rng.integers(0, 255, size=(768, 1024, 3), dtype=np.uint8)
    out = preprocess_image(bgr, max_soft_tokens=280)
    assert out.pixel_values.shape == (1, 2520, 768)
    assert out.pixel_values.dtype == np.float32
    assert out.pixel_position_ids.shape == (1, 2520, 2)
    assert out.pixel_position_ids.dtype == np.int64
    assert 0 < out.num_soft_tokens <= 280

    normed = l2_normalize_embedding(np.arange(768, dtype=np.float32))
    assert len(normed) == 768
    assert abs(float(np.linalg.norm(normed)) - 1.0) < 1e-5

    assert format_query_text("cat", "task: search result | query: ") == "task: search result | query: cat"
    assert (
        format_query_text("task: clustering | query: cat", "task: search result | query: ")
        == "task: clustering | query: cat"
    )

    tokens = load_special_tokens(Path("/nonexistent"))
    ids, mask = build_image_prompt_ids(10, tokens)
    assert ids.shape == (1, 14)
    assert mask.shape == (1, 14)


@pytest.mark.skipif(not (MODEL_DIR / "model_quantized.onnx").is_file(), reason="Staged ONNX model absent")
def test_staged_onnx_rope_patch_matches_ort() -> None:
    import onnxruntime as ort
    import openvino as ov

    model_path = MODEL_DIR / "model_quantized.onnx"
    assert ROPE_POS_2D_NAME.encode("ascii") in model_path.read_bytes()

    q_ids = np.array([[2, 8071, 236787, 3927, 1354, 1109, 7609, 236787, 13595, 1]], dtype=np.int64)
    q_am = np.ones_like(q_ids)
    empty = np.zeros((0, 512), dtype=np.float32)
    feed = {
        "input_ids": q_ids,
        "attention_mask": q_am,
        "image_features": empty,
        "video_features": empty,
        "audio_features": empty,
    }

    ort_sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    _, ort_se = ort_sess.run(None, feed)

    core = ov.Core()
    ov_comp = core.compile_model(str(model_path), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
    req = ov_comp.create_infer_request()
    req.infer({i: feed[p.get_any_name()] for i, p in enumerate(ov_comp.inputs)})
    ov_se = np.asarray(req.get_output_tensor(1).data)

    cos = float(
        np.dot(ort_se.ravel(), ov_se.ravel())
        / (np.linalg.norm(ort_se) * np.linalg.norm(ov_se))
    )
    assert cos >= 0.9999


@pytest.mark.skipif(
    not (MODEL_DIR / "model_quantized.onnx").is_file()
    or not (MODEL_DIR / "vision_encoder_quantized.onnx").is_file(),
    reason="Staged ONNX models absent",
)
def test_multimodal_image_and_text_cosine_matches_ort_in_both_modes() -> None:
    """Guard against OpenVINO CPU config regressions (e.g. FTZ/DAZ breaking image fusion)."""
    import onnxruntime as ort
    import openvino as ov

    from app.embeddinggemma.engine import _build_openvino_cpu_config

    model_path = MODEL_DIR / "model_quantized.onnx"
    vision_path = MODEL_DIR / "vision_encoder_quantized.onnx"
    core = ov.Core()
    rng = np.random.default_rng(42)
    pre = preprocess_image(rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8), max_soft_tokens=280)

    vis_comp = core.compile_model(str(vision_path), "CPU", _build_openvino_cpu_config(core, num_streams=0, num_threads=0))
    vreq = vis_comp.create_infer_request()
    vmap = {p.get_any_name(): i for i, p in enumerate(vis_comp.inputs)}
    vreq.set_input_tensor(vmap["pixel_values"], ov.Tensor(np.ascontiguousarray(pre.pixel_values), shared_memory=True))
    vreq.set_input_tensor(vmap["pixel_position_ids"], ov.Tensor(np.ascontiguousarray(pre.pixel_position_ids), shared_memory=True))
    vreq.infer()
    img_feat = np.ascontiguousarray(np.array(vreq.get_output_tensor(0).data, copy=True), dtype=np.float32)

    img_ids, img_am = build_image_prompt_ids(pre.num_soft_tokens, load_special_tokens(MODEL_DIR))
    empty = np.zeros((0, 512), dtype=np.float32)
    img_feed = {
        "input_ids": img_ids,
        "attention_mask": img_am,
        "image_features": img_feat,
        "video_features": empty,
        "audio_features": empty,
    }

    ort_sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    _, ort_img = ort_sess.run(None, img_feed)

    for num_streams in (0, 1):
        cfg = _build_openvino_cpu_config(core, num_streams=num_streams, num_threads=0)
        comp = core.compile_model(str(model_path), "CPU", cfg)
        req = comp.create_infer_request()
        imap = {p.get_any_name(): i for i, p in enumerate(comp.inputs)}
        for k, v in img_feed.items():
            req.set_input_tensor(imap[k], ov.Tensor(np.ascontiguousarray(v), shared_memory=True))
        req.infer()
        ov_img = np.array(req.get_output_tensor(1).data, copy=True)
        cos_img = float(
            np.dot(ort_img.ravel(), ov_img.ravel())
            / (np.linalg.norm(ort_img) * np.linalg.norm(ov_img))
        )
        assert cos_img >= 0.9999, f"num_streams={num_streams} image fusion cos={cos_img}"
