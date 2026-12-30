from __future__ import annotations

import os
from io import BytesIO
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app import __version__, server
from app.config import EMBEDDING_DIMS
from app.schemas import FacialArea, OCRBox, OCRResult, RepresentResult


class _FakeEngine:
    def __init__(self) -> None:
        self.startup_calls = 0
        self.shutdown_calls = 0
        self.restart_calls = 0
        self.texts: list[str] = []
        self.images: list[np.ndarray] = []

    async def startup(self) -> None:
        self.startup_calls += 1

    async def shutdown(self) -> None:
        self.shutdown_calls += 1

    def release_models_for_restart(self) -> None:
        self.restart_calls += 1

    async def get_text_embedding_async(self, text: str) -> list[float]:
        self.texts.append(text)
        return [0.1] * EMBEDDING_DIMS

    async def get_image_embedding_async(self, image: np.ndarray) -> list[float]:
        self.images.append(image)
        return [0.2] * EMBEDDING_DIMS

    async def get_ocr_results_async(self, image: np.ndarray) -> OCRResult:
        self.images.append(image)
        return OCRResult(
            texts=["MT-Photos"],
            scores=["0.99"],
            boxes=[OCRBox(x="1.0", y="2.0", width="3.0", height="4.0")],
        )

    async def get_face_representation_async(self, image: np.ndarray) -> list[RepresentResult]:
        self.images.append(image)
        return [
            RepresentResult(
                embedding=[0.05] * 512,
                facial_area=FacialArea(x=10, y=20, w=30, h=40),
                face_confidence=0.98,
            )
        ]


def _png_bytes() -> bytes:
    img = np.full((16, 16, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_all_routes_auth_and_schemas() -> None:
    assert __version__ == "3.0.0"
    assert EMBEDDING_DIMS == 512
    fake = _FakeEngine()
    headers = {"api-key": "mt_photos_ai_extra"}
    with (
        patch.dict(os.environ, {"API_AUTH_KEY": "mt_photos_ai_extra"}, clear=False),
        patch.object(server, "ResidentAIEngine", return_value=fake),
        TestClient(server.app) as client,
    ):
        home = client.get("/")
        assert home.status_code == 200
        assert "v3.0.0" in home.text and "WeMM-Embedding-2B" in home.text
        assert client.post("/check").status_code == 401

        chk = client.post("/check", headers=headers)
        assert chk.status_code == 200
        assert chk.json()["result"] == "pass"

        txt = client.post("/clip/txt", headers=headers, json={"text": "orange cat"})
        assert txt.status_code == 200
        txt_body = txt.json()
        assert "msg" not in txt_body and len(txt_body["result"]) == 512
        assert txt_body["result"][0] == "0.1000000000000000"

        img = client.post(
            "/clip/img",
            headers=headers,
            files={"file": ("a.png", BytesIO(_png_bytes()), "image/png")},
        )
        assert img.status_code == 200 and len(img.json()["result"]) == 512

        ocr = client.post(
            "/ocr",
            headers=headers,
            files={"file": ("a.png", BytesIO(_png_bytes()), "image/png")},
        )
        assert ocr.status_code == 200
        assert ocr.json() == {
            "result": {
                "texts": ["MT-Photos"],
                "scores": ["0.99"],
                "boxes": [{"x": "1.0", "y": "2.0", "width": "3.0", "height": "4.0"}],
            }
        }

        bad = client.post(
            "/ocr",
            headers=headers,
            files={"file": ("broken.png", BytesIO(b"not-an-image"), "image/png")},
        )
        assert bad.status_code == 200 and bad.json()["result"] == [] and "msg" in bad.json()

        face = client.post(
            "/represent",
            headers=headers,
            files={"file": ("a.png", BytesIO(_png_bytes()), "image/png")},
        )
        assert face.status_code == 200
        face_body = face.json()
        assert face_body["detector_backend"] == "insightface"
        assert face_body["recognition_model"] == "antelopev2"
        assert len(face_body["result"]) == 1
        assert len(face_body["result"][0]["embedding"]) == 512

        for path in ("/restart", "/restart_v2", "/restartV2", "/restartv2"):
            r = client.post(path, headers=headers)
            assert r.status_code == 200 and r.json() == {"result": "pass"}

    assert fake.startup_calls == 1
    assert fake.shutdown_calls == 1
    assert fake.restart_calls == 4
