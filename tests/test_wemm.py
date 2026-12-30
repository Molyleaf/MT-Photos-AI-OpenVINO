from __future__ import annotations

import asyncio
import types
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import openvino as ov
import pytest

from app.config import EMBEDDING_DIMS, PROJECT_ROOT
from app.wemm import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    WeMMEngine,
    build_image_prompt_ids,
    build_text_3d_position_ids,
    l2_normalize_embedding,
    load_wemm_config,
    plan_cpu_embedding_streams,
    preprocess_image,
    render_user_text,
    resolve_openvino_device,
    smart_resize,
)
from app.wemm.engine import _build_compile_config

MODEL_DIR = PROJECT_ROOT / "models" / "wemm-embedding-2b" / "ov"


def test_smart_resize_and_dynamic_aspect_ratio_preprocess() -> None:
    # 512x512 square -> exact 512x512 (256 merged visual tokens at res_256)
    assert smart_resize(512, 512, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=DEFAULT_MAX_PIXELS) == (512, 512)
    # 1080p landscape thumbnail preserves ~16:9 aspect ratio, divisible by 32, never cropped to 224x224
    th, tw = smart_resize(1080, 1920, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=DEFAULT_MAX_PIXELS)
    assert th % 32 == 0 and tw % 32 == 0
    assert th * tw <= DEFAULT_MAX_PIXELS
    assert tw > th and abs((tw / th) - (1920 / 1080)) < 0.15

    # Portrait phone photo preserves portrait orientation
    ph, pw = smart_resize(1200, 800, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=DEFAULT_MAX_PIXELS)
    assert ph % 32 == 0 and pw % 32 == 0 and ph > pw

    rng = np.random.default_rng(7)
    bgr = rng.integers(0, 255, size=(600, 900, 3), dtype=np.uint8)
    pre = preprocess_image(bgr, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=DEFAULT_MAX_PIXELS)
    expected_patches = pre.grid_h * pre.grid_w
    assert pre.pixel_values.shape == (expected_patches, 1536)
    assert pre.pixel_values.dtype == np.float32
    assert float(pre.pixel_values.min()) >= -1.001 and float(pre.pixel_values.max()) <= 1.001
    assert pre.interp_indices.shape == (expected_patches, 4) and pre.interp_indices.dtype == np.int64
    assert pre.interp_weights.shape == (expected_patches, 4) and pre.interp_weights.dtype == np.float32
    assert np.allclose(pre.interp_weights.sum(axis=-1), 1.0, atol=1e-5)
    assert pre.vision_pos_ids.shape == (expected_patches, 2) and pre.vision_pos_ids.dtype == np.int64
    assert pre.num_image_tokens == (pre.grid_h // 2) * (pre.grid_w // 2)

    ids, mask, pos3 = build_image_prompt_ids(pre.grid_h, pre.grid_w)
    assert ids.shape == (1, pre.num_image_tokens + 8)
    assert mask.shape == ids.shape and int(mask.sum()) == ids.shape[1]
    assert pos3.shape == (3, 1, ids.shape[1])
    assert int(ids[0, -1]) == 248077  # <embedding>

    # Right-padded text 3D M-RoPE position_ids
    txt_mask = np.array([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=np.int64)
    txt_pos = build_text_3d_position_ids(txt_mask)
    assert txt_pos.shape == (3, 2, 5)
    assert txt_pos[0, 0].tolist() == [0, 1, 2, 3, 4]
    assert txt_pos[0, 1].tolist() == [0, 1, 2, 0, 0]

    assert render_user_text("  橘猫  ") == "<|im_start|>user\n橘猫<|im_end|>\n"
    assert render_user_text("cat", prefix="Instruct: q\n") == "<|im_start|>user\nInstruct: q\ncat<|im_end|>\n"

    normed = l2_normalize_embedding(np.arange(512, dtype=np.float32))
    assert len(normed) == EMBEDDING_DIMS == 512
    assert abs(float(np.linalg.norm(normed)) - 1.0) < 1e-5


def test_device_resolution_intel_gpu_priority_and_precision_lock() -> None:
    # Multi-GPU host (Intel iGPU GPU.0 + NVIDIA dGPU GPU.1): AUTO must bind Intel GPU.0 + CPU, never NVIDIA GPU.1
    fake_multi_gpu_core = types.SimpleNamespace(
        available_devices=["CPU", "GPU.0", "GPU.1", "NPU"],
        get_property=lambda dev, prop: {
            ("GPU.0", "FULL_DEVICE_NAME"): "Intel(R) Graphics (iGPU)",
            ("GPU.0", "DEVICE_TYPE"): "Type.INTEGRATED",
            ("GPU.1", "FULL_DEVICE_NAME"): "NVIDIA GeForce RTX 5070 (dGPU)",
            ("GPU.1", "DEVICE_TYPE"): "Type.DISCRETE",
        }[(dev, prop)],
    )
    spec, uses_gpu, igpu = resolve_openvino_device(fake_multi_gpu_core, "AUTO")  # type: ignore[arg-type]
    assert spec == "AUTO:GPU.0,CPU"
    assert uses_gpu is True
    assert igpu == "GPU.0"

    # CPU-only dual-socket Xeon host (no Intel GPU): AUTO seamlessly resolves to CPU
    fake_cpu_only_core = types.SimpleNamespace(
        available_devices=["CPU"],
        get_property=lambda dev, prop: "",
    )
    spec2, uses_gpu2, igpu2 = resolve_openvino_device(fake_cpu_only_core, "AUTO")  # type: ignore[arg-type]
    assert spec2 == "CPU"
    assert uses_gpu2 is False
    assert igpu2 is None

    # NVIDIA-only host (no Intel GPU): AUTO must fall back to CPU, never pick NVIDIA OpenCL
    fake_nvidia_only_core = types.SimpleNamespace(
        available_devices=["CPU", "GPU.0"],
        get_property=lambda dev, prop: {
            ("GPU.0", "FULL_DEVICE_NAME"): "NVIDIA GeForce RTX 5070 (dGPU)",
            ("GPU.0", "DEVICE_TYPE"): "Type.DISCRETE",
        }[(dev, prop)],
    )
    spec3, uses_gpu3, igpu3 = resolve_openvino_device(fake_nvidia_only_core, "AUTO")  # type: ignore[arg-type]
    assert spec3 == "CPU" and uses_gpu3 is False and igpu3 is None

    # Verify compile configs: AUTO GPU enables CACHE_DIR, V=f16 on GPU / f32 CPU fallback; CPU disables CACHE_DIR and never enables denormals
    gpu_cfg_v, gpu_v_prec = _build_compile_config(
        fake_multi_gpu_core,  # type: ignore[arg-type]
        device_spec="AUTO:GPU.0,CPU",
        uses_gpu=True,
        role="vision",
        num_streams=0,
        num_threads=0,
        cpu_count=24,
        numa_nodes=1,
        gpu_cache_dir=PROJECT_ROOT / "cache" / "openvino" / "wemm_gpu",
    )
    assert gpu_v_prec == "f16"
    assert gpu_cfg_v["ENABLE_STARTUP_FALLBACK"] is False
    assert gpu_cfg_v["DEVICE_PROPERTIES"]["GPU"]["INFERENCE_PRECISION_HINT"] == "f16"
    assert gpu_cfg_v["DEVICE_PROPERTIES"]["CPU"]["INFERENCE_PRECISION_HINT"] == "f32"
    assert "CACHE_DIR" in gpu_cfg_v
    assert "CPU_DENORMALS_OPTIMIZATION" not in gpu_cfg_v

    gpu_cfg_b, gpu_b_prec = _build_compile_config(
        fake_multi_gpu_core,  # type: ignore[arg-type]
        device_spec="AUTO:GPU.0,CPU",
        uses_gpu=True,
        role="backbone",
        num_streams=0,
        num_threads=0,
        cpu_count=24,
        numa_nodes=1,
        gpu_cache_dir=PROJECT_ROOT / "cache" / "openvino" / "wemm_gpu",
    )
    assert gpu_b_prec == "f32"
    assert gpu_cfg_b["DEVICE_PROPERTIES"]["GPU"]["INFERENCE_PRECISION_HINT"] == "f32"
    assert gpu_cfg_b["DEVICE_PROPERTIES"]["CPU"]["INFERENCE_PRECISION_HINT"] == "f32"

    cpu_cfg_b, cpu_b_prec = _build_compile_config(
        fake_cpu_only_core,  # type: ignore[arg-type]
        device_spec="CPU",
        uses_gpu=False,
        role="backbone",
        num_streams=0,
        num_threads=0,
        cpu_count=96,
        numa_nodes=2,
        gpu_cache_dir=None,
    )
    assert cpu_b_prec == "f32"
    assert cpu_cfg_b["INFERENCE_PRECISION_HINT"] == "f32"
    assert cpu_cfg_b["NUM_STREAMS"] == str(plan_cpu_embedding_streams(96, 2)) == "8"
    assert "CACHE_DIR" not in cpu_cfg_b
    assert "CPU_DENORMALS_OPTIMIZATION" not in cpu_cfg_b


@pytest.mark.skipif(
    not (MODEL_DIR / "backbone.xml").is_file() or not (MODEL_DIR / "vision_encoder.xml").is_file(),
    reason="Staged WeMM-Embedding-2B OpenVINO IR absent",
)
def test_staged_ir_zero_if_18_loop_512d_and_u16_embed_table() -> None:
    core = ov.Core()
    bb = core.read_model(str(MODEL_DIR / "backbone.xml"))
    counts = Counter(op.get_type_name() for op in bb.get_ops())
    assert counts.get("If", 0) == 0, f"Expected branchless zero-If IR, got {counts.get('If', 0)}"
    assert counts.get("Loop", 0) == 18, f"Expected 18 GDN Loop nodes, got {counts.get('Loop', 0)}"
    ps = bb.outputs[0].get_partial_shape()
    assert ps.rank.is_static and ps.rank.get_length() == 2
    assert ps[1].is_static and ps[1].get_length() == 512

    embed_u16 = np.load(MODEL_DIR / "embed_tokens_bf16_u16.npy")
    assert embed_u16.dtype == np.uint16 and embed_u16.ndim == 2 and embed_u16.shape[1] == 2048
    cfg = load_wemm_config(MODEL_DIR)
    assert cfg.patch_size == 16 and cfg.spatial_merge_size == 2 and cfg.num_grid_per_side == 48


@pytest.mark.skipif(
    not (MODEL_DIR / "backbone.xml").is_file() or not (MODEL_DIR / "vision_encoder.xml").is_file(),
    reason="Staged WeMM-Embedding-2B OpenVINO IR absent",
)
def test_wemm_engine_cpu_multimodal_and_bs4_right_padding_consistency() -> None:
    async def _run() -> None:
        eng = WeMMEngine(
            model_dir=MODEL_DIR,
            ov_cache_dir=PROJECT_ROOT / "cache" / "openvino",
            device="CPU",
            num_streams=2,
        )
        loop = asyncio.get_running_loop()
        summary = await asyncio.to_thread(eng.load, prewarm=True)
        eng.start_async_schedulers(loop)
        assert summary["embedding_dims"] == 512
        assert summary["precision"] == {"vision": "f32", "backbone": "f32"}
        assert summary["embed_table_dtype"] == "uint16"
        assert summary["gpu_cache_enabled"] is False
        try:
            texts = [
                "猫",
                "一张在窗台晒太阳的橘猫特写照片",
                "超市小票发票抬头与金额明细核对清单，包含蔬菜水果日用品折扣合计",
                "OpenVINO 2026.5 multi-stream dynamic right-padding verification sequence with varied lengths " * 3,
            ]
            # Sequential bs=1 vs batched right-padded dispatch
            solo = [await eng.encode_text_async(t) for t in texts]
            batched, total_toks = await eng.encode_openai_inputs_async(texts)
            assert total_toks > 40
            for v1, v4 in zip(solo, batched, strict=True):
                a = np.asarray(v1, dtype=np.float32)
                b = np.asarray(v4, dtype=np.float32)
                assert a.shape == (512,) and b.shape == (512,)
                assert np.isfinite(a).all() and np.isfinite(b).all()
                assert float(np.dot(a, b)) >= 0.998

            # Dynamic aspect-ratio image encoding
            rng = np.random.default_rng(123)
            img_wide = rng.integers(0, 255, size=(360, 720, 3), dtype=np.uint8)
            with ThreadPoolExecutor(max_workers=2) as pool:
                img_vec = await eng.encode_image_async(img_wide, preprocess_executor=pool)
            arr = np.asarray(img_vec, dtype=np.float32)
            assert arr.shape == (512,) and np.isfinite(arr).all()
            assert abs(float(np.linalg.norm(arr)) - 1.0) < 1e-4
        finally:
            await eng.shutdown()

    asyncio.run(_run())
