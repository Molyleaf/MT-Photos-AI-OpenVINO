from __future__ import annotations

import asyncio
import base64
import os
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import server
from app.config import (
    DEFAULT_EMBEDDING_DEVICE,
    DEFAULT_EMBEDDING_MAX_PIXELS,
    DEFAULT_EMBEDDING_MIN_PIXELS,
    DEFAULT_OPENAI_EMBEDDING_MODEL,
    EMBEDDING_DIMS,
    EMBEDDING_NATIVE_MAX_CONTEXT_LENGTH,
    PROJECT_ROOT,
    detect_effective_cpu_count,
    load_engine_settings,
)
from app.wemm import (
    DEFAULT_EMBEDDING_TOKEN_ID,
    WeMMEngine,
    encode_embedding_base64,
    l2_normalize_embedding,
    plan_cpu_embedding_streams,
    render_user_text,
    truncate_token_ids,
)
from app.wemm.engine import _ContinuousTextBatcher

MODEL_DIR = PROJECT_ROOT / "models" / "wemm-embedding-2b" / "ov"


class _FakeOpenAIEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str] | list[list[int]], int | None]] = []
        self.clip_texts: list[str] = []

    async def startup(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None

    def release_models_for_restart(self) -> None:
        return None

    async def get_text_embedding_async(self, text: str) -> list[float]:
        self.clip_texts.append(text)
        return l2_normalize_embedding(np.arange(1, EMBEDDING_DIMS + 1, dtype=np.float32))

    async def get_openai_embeddings_async(
        self,
        inputs: list[str] | list[list[int]],
        *,
        dimensions: int | None = None,
    ) -> tuple[list[list[float]], int]:
        self.calls.append((inputs, dimensions))
        vectors: list[list[float]] = []
        total_tokens = 0
        for idx, item in enumerate(inputs):
            if isinstance(item, list):
                if any(tok >= 248078 for tok in item):
                    raise ValueError("Token ID out of vocabulary range")
                total_tokens += len(item)
            else:
                total_tokens += max(2, len(item.split()) + 2)
            raw = np.arange(1, EMBEDDING_DIMS + 1, dtype=np.float32) + float(idx)
            vectors.append(l2_normalize_embedding(raw, target_dim=dimensions))
        return vectors, total_tokens


def test_mrl_truncation_base64_and_token_truncation() -> None:
    assert EMBEDDING_DIMS == 512
    raw = np.linspace(0.1, 1.5, 512, dtype=np.float32)
    full = l2_normalize_embedding(raw)
    trunc = l2_normalize_embedding(raw, target_dim=256)
    assert len(full) == 512
    assert len(trunc) == 256
    assert abs(float(np.linalg.norm(trunc)) - 1.0) < 1e-5

    manual_slice = np.asarray(full[:256], dtype=np.float32)
    manual_slice /= float(np.linalg.norm(manual_slice))
    assert np.allclose(trunc, manual_slice, atol=1e-6)

    b64 = encode_embedding_base64(trunc)
    decoded = np.frombuffer(base64.b64decode(b64), dtype="<f4")
    assert decoded.shape == (256,)
    assert np.allclose(decoded, np.asarray(trunc, dtype=np.float32), atol=1e-7)

    with pytest.raises(ValueError):
        l2_normalize_embedding(raw, target_dim=0)
    with pytest.raises(ValueError):
        l2_normalize_embedding(raw, target_dim=513)

    emb_id = DEFAULT_EMBEDDING_TOKEN_ID
    assert truncate_token_ids([248045, 846, 198, 10, emb_id], max_length=4, embedding_token_id=emb_id) == [
        248045,
        846,
        198,
        emb_id,
    ]
    assert truncate_token_ids([248045, 846, 198, 10], max_length=3, embedding_token_id=emb_id) == [248045, 846, 198]
    assert truncate_token_ids([248045, 10, emb_id], max_length=4, embedding_token_id=emb_id) == [248045, 10, emb_id]


def test_default_max_context_device_and_numa_settings() -> None:
    with patch.dict(
        os.environ,
        {
            "EMBEDDING_DEVICE": "AUTO",
            "TEXT_CLIP_CONTEXT_LENGTH": "max",
            "OPENAI_EMBEDDING_CONTEXT_LENGTH": "auto",
            "EMBEDDING_NUM_STREAMS": "auto",
            "EMBEDDING_NUM_THREADS": "0",
            "OCR_NUM_WORKERS": "0",
            "FACE_NUM_WORKERS": "0",
        },
        clear=False,
    ):
        settings = load_engine_settings()
        eff_cpus = detect_effective_cpu_count()
        assert settings.embedding_device == DEFAULT_EMBEDDING_DEVICE == "AUTO"
        assert settings.embedding_min_pixels == DEFAULT_EMBEDDING_MIN_PIXELS == 4096
        assert settings.embedding_max_pixels == DEFAULT_EMBEDDING_MAX_PIXELS == 262144
        assert settings.text_context_length == EMBEDDING_NATIVE_MAX_CONTEXT_LENGTH == 8192
        assert settings.openai_text_context_length == EMBEDDING_NATIVE_MAX_CONTEXT_LENGTH == 8192
        assert settings.embedding_num_streams == 0
        assert settings.embedding_num_threads in {0, eff_cpus}
        assert 1 <= settings.ocr_num_workers <= 8 and 2 <= settings.ocr_intra_op_threads <= 8
        assert 1 <= settings.face_num_workers <= 6 and 2 <= settings.face_intra_op_threads <= 8

    # Verify 2x24C (48C96T, 2 NUMA) stream cap stays safely within 4..8
    assert plan_cpu_embedding_streams(96, 2) == 8
    assert plan_cpu_embedding_streams(48, 2) == 8
    assert plan_cpu_embedding_streams(24, 1) == 4
    assert plan_cpu_embedding_streams(8, 1) == 2
    assert plan_cpu_embedding_streams(2, 1) == 1

    # Allow explicit override beyond 8K up to Qwen3.5 RoPE capacity
    with patch.dict(os.environ, {"OPENAI_EMBEDDING_CONTEXT_LENGTH": "16384"}, clear=False):
        assert load_engine_settings().openai_text_context_length == 16384


def test_openai_models_auth_and_embeddings_contract() -> None:
    fake = _FakeOpenAIEngine()
    bearer_headers = {"Authorization": "Bearer secret-key"}
    lower_bearer_headers = {"Authorization": "bearer secret-key"}
    mt_headers = {"api-key": "secret-key"}
    model_id = DEFAULT_OPENAI_EMBEDDING_MODEL
    assert model_id == "wemm-embedding-2b"

    with (
        patch.dict(os.environ, {"API_AUTH_KEY": "secret-key"}, clear=False),
        patch.object(server, "ResidentAIEngine", return_value=fake),
        TestClient(server.app) as client,
    ):
        home = client.get("/")
        assert home.status_code == 200
        assert "/v1/embeddings" in home.text and model_id in home.text

        no_auth = client.get("/v1/models")
        assert no_auth.status_code == 401
        assert no_auth.headers.get("www-authenticate") == "Bearer"
        assert no_auth.json()["error"]["code"] == "invalid_api_key"
        assert no_auth.json()["error"]["type"] == "invalid_request_error"

        bad_auth = client.post(
            "/v1/embeddings",
            headers={"Authorization": "Bearer wrong-key"},
            json={"model": model_id, "input": "hello"},
        )
        assert bad_auth.status_code == 401
        assert bad_auth.json()["error"]["code"] == "invalid_api_key"

        mt_unauth = client.post("/check")
        assert mt_unauth.status_code == 401
        assert mt_unauth.json() == {"detail": "Invalid API key"}
        mt_bad_body = client.post("/clip/txt", headers=mt_headers, json={})
        assert mt_bad_body.status_code == 422
        assert "detail" in mt_bad_body.json()

        for hdrs in (bearer_headers, lower_bearer_headers, mt_headers):
            models_resp = client.get("/v1/models", headers=hdrs)
            assert models_resp.status_code == 200
            body = models_resp.json()
            assert body["object"] == "list"
            assert len(body["data"]) == 1
            assert body["data"][0]["id"] == model_id
            assert body["data"][0]["object"] == "model"
            assert body["data"][0]["owned_by"] == "tencent"

        assert client.get("/models", headers=bearer_headers).status_code == 200

        single_model = client.get(f"/v1/models/{model_id}", headers=bearer_headers)
        assert single_model.status_code == 200
        assert single_model.json()["id"] == model_id
        assert single_model.json()["owned_by"] == "tencent"

        missing_model = client.get("/v1/models/embeddinggemma-2", headers=bearer_headers)
        assert missing_model.status_code == 404
        assert missing_model.json()["error"]["code"] == "model_not_found"

        # Single string embedding (float default -> 512d)
        r1 = client.post(
            "/v1/embeddings",
            headers=bearer_headers,
            json={
                "model": model_id,
                "input": "hello openwebui",
                "user": "openwebui-user",
                "extra_ignored_field": True,
            },
        )
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["object"] == "list"
        assert b1["model"] == model_id
        assert len(b1["data"]) == 1
        assert b1["data"][0]["object"] == "embedding"
        assert b1["data"][0]["index"] == 0
        assert len(b1["data"][0]["embedding"]) == 512
        assert b1["usage"]["prompt_tokens"] == b1["usage"]["total_tokens"] == 4

        # Empty string allowed
        r_empty = client.post(
            "/v1/embeddings",
            headers=bearer_headers,
            json={"model": model_id, "input": ""},
        )
        assert r_empty.status_code == 200
        assert len(r_empty.json()["data"][0]["embedding"]) == 512

        # Batch string embeddings + /embeddings alias + MRL dimensions=256 + base64
        r_batch = client.post(
            "/embeddings",
            headers=bearer_headers,
            json={
                "model": model_id,
                "input": ["first chunk", "second document chunk", "第三段中文内容"],
                "dimensions": 256,
                "encoding_format": "base64",
            },
        )
        assert r_batch.status_code == 200
        bb = r_batch.json()
        assert [item["index"] for item in bb["data"]] == [0, 1, 2]
        for item in bb["data"]:
            assert isinstance(item["embedding"], str)
            vec = np.frombuffer(base64.b64decode(item["embedding"]), dtype="<f4")
            assert vec.shape == (256,)
            assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5

        # Pre-tokenized token ID inputs (1D and 2D)
        r_tok1 = client.post(
            "/v1/embeddings",
            headers=bearer_headers,
            json={"model": model_id, "input": [248045, 846, 198, 248077]},
        )
        assert r_tok1.status_code == 200
        assert r_tok1.json()["usage"]["prompt_tokens"] == 4
        assert len(r_tok1.json()["data"]) == 1

        r_tok2 = client.post(
            "/v1/embeddings",
            headers=bearer_headers,
            json={"model": model_id, "input": [[248045, 10, 248077], [248045, 20, 30, 248077]]},
        )
        assert r_tok2.status_code == 200
        assert r_tok2.json()["usage"]["prompt_tokens"] == 7
        assert len(r_tok2.json()["data"]) == 2

        bad_model = client.post(
            "/v1/embeddings",
            headers=bearer_headers,
            json={"model": "embeddinggemma-2", "input": "hi"},
        )
        assert bad_model.status_code == 404
        assert bad_model.json()["error"]["code"] == "model_not_found"
        assert bad_model.json()["error"]["param"] == "model"

        for bad_payload, expected_param in [
            ({"model": model_id}, "input"),
            ({"model": model_id, "input": None}, "input"),
            ({"model": model_id, "input": 123}, "input"),
            ({"model": model_id, "input": []}, "input"),
            ({"model": model_id, "input": [[]]}, "input"),
            ({"model": model_id, "input": [True]}, "input"),
            ({"model": model_id, "input": ["a", 1]}, "input"),
            ({"model": model_id, "input": [-1, 2]}, "input"),
            ({"model": model_id, "input": [[2, -1]]}, "input"),
            ({"model": model_id, "input": [2, 999999]}, "input"),
            ({"model": model_id, "input": ["x"] * 2049}, "input"),
            ({"model": model_id, "input": "hi", "encoding_format": "int8"}, "encoding_format"),
            ({"model": model_id, "input": "hi", "dimensions": 0}, "dimensions"),
            ({"model": model_id, "input": "hi", "dimensions": -8}, "dimensions"),
            ({"model": model_id, "input": "hi", "dimensions": 513}, "dimensions"),
            ({"model": model_id, "input": "hi", "dimensions": 768}, "dimensions"),
            ({"model": model_id, "input": "hi", "dimensions": True}, "dimensions"),
        ]:
            resp = client.post("/v1/embeddings", headers=bearer_headers, json=bad_payload)
            assert resp.status_code == 400, f"payload={bad_payload} got {resp.status_code}: {resp.text}"
            err = resp.json()["error"]
            assert err["type"] == "invalid_request_error"
            assert err["param"] == expected_param, f"payload={bad_payload} err={err}"
            if expected_param == "dimensions" and not isinstance(bad_payload.get("dimensions"), bool):
                assert err["message"] == "'dimensions' must be an integer between 1 and 512."


def test_openai_auth_disabled_with_no_key() -> None:
    fake = _FakeOpenAIEngine()
    with (
        patch.dict(os.environ, {"API_AUTH_KEY": "no-key"}, clear=False),
        patch.object(server, "ResidentAIEngine", return_value=fake),
        TestClient(server.app) as client,
    ):
        assert client.get("/v1/models").status_code == 200
        resp = client.post(
            "/v1/embeddings",
            json={"model": DEFAULT_OPENAI_EMBEDDING_MODEL, "input": "no auth needed"},
        )
        assert resp.status_code == 200


def test_continuous_batcher_right_padding_and_long_seq_isolation() -> None:
    dummy_embed = np.zeros((250000, 4), dtype=np.uint16)
    dummy_embed[10] = np.float32(1.0).view(np.uint32) >> 16

    class _DummyPool:
        def __init__(self) -> None:
            self.batch_shapes: list[tuple[int, int]] = []
            self.isolated_flags: list[bool] = []

        async def infer_async(
            self,
            feed_by_name: dict[str, Any],
            *,
            isolate_long_seq: bool = False,
            **_kwargs: Any,
        ) -> np.ndarray:
            mask = feed_by_name["attention_mask"]
            pos = feed_by_name["position_ids"]
            assert pos.shape == (3, mask.shape[0], mask.shape[1])
            # Verify strict right-padding: valid 1s strictly precede 0s
            for row in mask:
                zeros = np.where(row == 0)[0]
                ones = np.where(row == 1)[0]
                if len(zeros) > 0 and len(ones) > 0:
                    assert int(ones.max()) < int(zeros.min())
            self.batch_shapes.append(tuple(mask.shape))
            self.isolated_flags.append(isolate_long_seq)
            await asyncio.sleep(0.005)
            out = np.zeros((mask.shape[0], EMBEDDING_DIMS), dtype=np.float32)
            for row_idx in range(mask.shape[0]):
                out[row_idx] = np.arange(1, EMBEDDING_DIMS + 1, dtype=np.float32) + float(row_idx)
            return out

    async def _run() -> None:
        pool = _DummyPool()
        batcher = _ContinuousTextBatcher(
            pool,  # type: ignore[arg-type]
            tokenizer=None,  # type: ignore[arg-type]
            embed_table_u16=dummy_embed,
            prompt_prefix="",
            max_batch_size=8,
            max_batch_tokens=512,
            batch_wait_seconds=0.005,
            long_seq_threshold=256,
        )
        batcher.start()
        try:
            seq_a = [248045] + [10] * 48 + [248077]
            seq_b = [248045] + [10] * 98 + [248077]
            seq_long = [248045] + [10] * 300 + [248077]

            res_a, res_b, res_long = await asyncio.gather(
                batcher.encode_ids(seq_a, dimensions=None),
                batcher.encode_ids(seq_b, dimensions=128),
                batcher.encode_ids(seq_long, dimensions=256),
            )
            assert len(res_a) == 512
            assert len(res_b) == 128
            assert len(res_long) == 256
            assert any(pool.isolated_flags), "Long sequence > threshold must trigger isolate_long_seq"
        finally:
            await batcher.stop()

    asyncio.run(_run())


def test_continuous_batcher_multi_stream_fair_fanout() -> None:
    dummy_embed = np.zeros((250000, 4), dtype=np.uint16)

    class _MultiStreamDummyPool:
        def __init__(self, num_streams: int = 6) -> None:
            self.num_streams = num_streams
            self.batch_shapes: list[tuple[int, int]] = []
            self._inflight = 0

        def has_idle_stream(self) -> bool:
            return self._inflight < self.num_streams

        async def infer_async(self, feed_by_name: dict[str, Any], **_kwargs: Any) -> np.ndarray:
            mask = feed_by_name["attention_mask"]
            self.batch_shapes.append(tuple(mask.shape))
            self._inflight += 1
            try:
                await asyncio.sleep(0.005)
                return np.ones((mask.shape[0], EMBEDDING_DIMS), dtype=np.float32)
            finally:
                self._inflight -= 1

    async def _run() -> None:
        pool = _MultiStreamDummyPool(num_streams=6)
        batcher = _ContinuousTextBatcher(
            pool,  # type: ignore[arg-type]
            tokenizer=None,  # type: ignore[arg-type]
            embed_table_u16=dummy_embed,
            prompt_prefix="",
            max_batch_size=16,
            max_batch_tokens=8192,
            batch_wait_seconds=0.002,
        )
        batcher.start()
        try:
            long_seqs = [[248045] + [10] * (120 + i * 20) + [248077] for i in range(6)]
            long_results = await asyncio.gather(*(batcher.encode_ids(seq) for seq in long_seqs))
            assert len(long_results) == 6
            assert all(bs == 1 for bs, _ in pool.batch_shapes)

            pool.batch_shapes.clear()
            short_seqs = [[248045] + [20] * 16 + [248077] for _ in range(12)]
            short_results = await asyncio.gather(*(batcher.encode_ids(seq) for seq in short_seqs))
            assert len(short_results) == 12
            assert max(bs for bs, _ in pool.batch_shapes) <= 4
            assert len(pool.batch_shapes) >= 3
        finally:
            await batcher.stop()

    asyncio.run(_run())


@pytest.mark.skipif(
    not (MODEL_DIR / "backbone.xml").is_file(),
    reason="Staged WeMM-Embedding-2B OpenVINO IR absent",
)
def test_real_wemm_openai_endpoint_end_to_end() -> None:
    class _RealEmbeddingOnlyEngine:
        def __init__(self) -> None:
            self.emb = WeMMEngine(
                model_dir=MODEL_DIR,
                ov_cache_dir=PROJECT_ROOT / "cache" / "openvino",
                device="CPU",
                num_streams=2,
                text_max_batch_size=16,
                text_max_batch_tokens=8192,
                text_batch_wait_seconds=0.002,
            )

        async def startup(self) -> None:
            loop = asyncio.get_running_loop()
            await asyncio.to_thread(self.emb.load, prewarm=True)
            self.emb.start_async_schedulers(loop)

        async def shutdown(self) -> None:
            await self.emb.shutdown()

        async def get_text_embedding_async(self, text: str) -> list[float]:
            return await self.emb.encode_text_async(text)

        async def get_openai_embeddings_async(
            self,
            inputs: list[str] | list[list[int]],
            *,
            dimensions: int | None = None,
        ) -> tuple[list[list[float]], int]:
            return await self.emb.encode_openai_inputs_async(inputs, dimensions=dimensions)

    real_engine = _RealEmbeddingOnlyEngine()
    headers = {"Authorization": "Bearer test-openai-key"}
    mt_headers = {"api-key": "test-openai-key"}
    model_id = DEFAULT_OPENAI_EMBEDDING_MODEL

    with (
        patch.dict(os.environ, {"API_AUTH_KEY": "test-openai-key"}, clear=False),
        patch.object(server, "ResidentAIEngine", return_value=real_engine),
        TestClient(server.app) as client,
    ):
        texts = [
            "OpenWebUI local knowledge base",
            "这是一段用于测试 OpenWebUI 知识库检索的较长中文文档内容。" * 12,
            "橘猫",
            "orange cat sitting on a windowsill",
        ]
        batch_resp = client.post(
            "/v1/embeddings",
            headers=headers,
            json={"model": model_id, "input": texts},
        )
        assert batch_resp.status_code == 200
        body = batch_resp.json()
        assert body["model"] == model_id
        assert len(body["data"]) == len(texts)
        assert body["usage"]["prompt_tokens"] > 50
        assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"]

        vecs = [np.asarray(item["embedding"], dtype=np.float32) for item in body["data"]]
        for v in vecs:
            assert v.shape == (512,)
            assert np.isfinite(v).all()
            assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-4

        # Order preservation & parity against single-item call
        single_long = client.post(
            "/v1/embeddings",
            headers=headers,
            json={"model": model_id, "input": texts[1]},
        ).json()
        v_single_long = np.asarray(single_long["data"][0]["embedding"], dtype=np.float32)
        assert float(np.dot(vecs[1], v_single_long)) >= 0.999

        # Parity with /clip/txt (both use bare WeMM official user template by default)
        clip_resp = client.post("/clip/txt", headers=mt_headers, json={"text": "橘猫"}).json()
        v_clip = np.asarray([float(x) for x in clip_resp["result"]], dtype=np.float32)
        assert v_clip.shape == (512,)
        assert float(np.dot(vecs[2], v_clip)) >= 0.999

        # Official MRL sub-dimension=256 + base64 parity
        mrl_resp = client.post(
            "/v1/embeddings",
            headers=headers,
            json={
                "model": model_id,
                "input": texts[0],
                "dimensions": 256,
                "encoding_format": "base64",
            },
        )
        assert mrl_resp.status_code == 200
        mrl_vec = np.frombuffer(
            base64.b64decode(mrl_resp.json()["data"][0]["embedding"]),
            dtype="<f4",
        )
        expected_mrl = vecs[0][:256] / float(np.linalg.norm(vecs[0][:256]))
        assert mrl_vec.shape == (256,)
        assert float(np.dot(mrl_vec, expected_mrl)) >= 0.9999

        # Pre-tokenized token IDs match rendered text & out-of-range ID returns 400
        assert real_engine.emb._tokenizer is not None
        tok_ids = list(real_engine.emb._tokenizer.encode(render_user_text(texts[0])).ids)
        tok_resp = client.post(
            "/v1/embeddings",
            headers=headers,
            json={"model": model_id, "input": tok_ids},
        )
        assert tok_resp.status_code == 200
        assert tok_resp.json()["usage"]["prompt_tokens"] == len(tok_ids)
        v_tok = np.asarray(tok_resp.json()["data"][0]["embedding"], dtype=np.float32)
        assert float(np.dot(v_tok, vecs[0])) >= 0.9999

        bad_tok = client.post(
            "/v1/embeddings",
            headers=headers,
            json={"model": model_id, "input": [248045, 9999999, 248077]},
        )
        assert bad_tok.status_code == 400
        assert bad_tok.json()["error"]["param"] == "input"

        # Long context > 1500 tokens (routed via isolated long-sequence lane)
        assert real_engine.emb.summary["text_context_length"] == 8192
        assert real_engine.emb.summary["openai_context_length"] == 8192
        long_doc = " ".join(f"section_{i}_wemm_long_context_rag_verification" for i in range(420))
        long_resp = client.post(
            "/v1/embeddings",
            headers=headers,
            json={"model": model_id, "input": long_doc},
        )
        assert long_resp.status_code == 200
        long_body = long_resp.json()
        assert long_body["usage"]["prompt_tokens"] > 1500
        v_long = np.asarray(long_body["data"][0]["embedding"], dtype=np.float32)
        assert v_long.shape == (512,) and np.isfinite(v_long).all()
        assert abs(float(np.linalg.norm(v_long)) - 1.0) < 1e-4
