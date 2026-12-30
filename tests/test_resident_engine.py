from __future__ import annotations

import asyncio
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.config import (
    DEFAULT_EMBEDDING_MAX_PIXELS,
    DEFAULT_EMBEDDING_MIN_PIXELS,
    EMBEDDING_DIMS,
    PROJECT_ROOT,
    EngineSettings,
)
from app.engine import ResidentAIEngine

MODEL_DIR = PROJECT_ROOT / "models" / "wemm-embedding-2b" / "ov"
FACE_DIR = PROJECT_ROOT / "models" / "insightface" / "models" / "antelopev2"


@pytest.mark.skipif(
    not (MODEL_DIR / "backbone.xml").is_file() or not FACE_DIR.is_dir(),
    reason="Local WeMM-Embedding-2B or InsightFace models missing",
)
def test_resident_engine_all_four_modalities_concurrent() -> None:
    async def _run() -> None:
        settings = EngineSettings(
            model_base_path=PROJECT_ROOT / "models",
            embedding_model_dir=MODEL_DIR,
            insightface_root=PROJECT_ROOT / "models" / "insightface",
            insightface_model_root=PROJECT_ROOT / "models" / "insightface" / "models",
            ov_cache_dir=PROJECT_ROOT / "cache" / "openvino",
            embedding_device="CPU",
            embedding_vision_device="",
            embedding_backbone_device="",
            embedding_min_pixels=DEFAULT_EMBEDDING_MIN_PIXELS,
            embedding_max_pixels=DEFAULT_EMBEDDING_MAX_PIXELS,
            text_prompt_prefix="",
            text_context_length=8192,
            embedding_num_streams=2,
            text_max_batch_size=8,
            text_batch_wait_seconds=0.002,
            ocr_num_workers=2,
            face_num_workers=2,
            face_intra_op_threads=2,
            preprocess_workers=4,
            max_concurrent_requests=32,
            prewarm_models=True,
        )
        engine = ResidentAIEngine(settings)
        await engine.startup()
        try:
            sunset = np.zeros((480, 640, 3), dtype=np.uint8)
            sunset[:260, :, 2] = 240
            sunset[:260, :, 1] = 140
            cv2.circle(sunset, (320, 180), 60, (60, 240, 255), -1)
            sunset[260:, :, 0] = 180

            ocr_img = np.full((240, 520, 3), 255, dtype=np.uint8)
            cv2.putText(ocr_img, "MT-Photos", (40, 140), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4, cv2.LINE_AA)

            import insightface

            t1_path = Path(insightface.__file__).resolve().parent / "data" / "images" / "t1.jpg"
            face_img = cv2.imread(str(t1_path), cv2.IMREAD_COLOR)
            assert face_img is not None

            txt_tasks = [
                engine.get_text_embedding_async(q)
                for q in [
                    "海边日落",
                    "超市购物小票",
                    "一只橘猫坐在窗台上看风景",
                    "雪山日出",
                ]
            ]
            results = await asyncio.gather(
                *txt_tasks,
                engine.get_image_embedding_async(sunset),
                engine.get_ocr_results_async(ocr_img),
                engine.get_face_representation_async(face_img),
            )
            txt_embs, img_emb, ocr_res, face_res = results[:4], results[4], results[5], results[6]

            for emb in [*txt_embs, img_emb]:
                assert len(emb) == EMBEDDING_DIMS == 512
                assert abs(float(np.linalg.norm(emb)) - 1.0) < 1e-4
                assert np.isfinite(emb).all()

            assert float(np.dot(img_emb, txt_embs[0])) > float(np.dot(img_emb, txt_embs[1]))
            assert len(ocr_res.texts) >= 1
            assert len(face_res) >= 1 and len(face_res[0].embedding) == 512

            # /restart keeps all resident models warm
            engine.release_models_for_restart()
            quick = await engine.get_text_embedding_async("post restart check")
            assert len(quick) == 512 and np.isfinite(quick).all()
        finally:
            await engine.shutdown()

    asyncio.run(_run())
