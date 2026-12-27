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
    EMBEDDING_NATIVE_MAX_CONTEXT_LENGTH,
    PROJECT_ROOT,
    detect_effective_cpu_count,
    load_engine_settings,
)
from app.embeddinggemma import (
    EmbeddingGemmaEngine,
    encode_embedding_base64,
    l2_normalize_embedding,
    truncate_token_ids,
)
from app.embeddinggemma.engine import _ContinuousTextBatcher

MODEL_DIR = PROJECT_ROOT / "models" / "embeddinggemma-2" / "onnx"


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
        return l2_normalize_embedding(np.arange(1, 769, dtype=np.float32))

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
                if any(tok >= 262144 for tok in item):
                    raise ValueError("Token ID out of vocabulary range")
                total_tokens += len(item)
            else:
                total_tokens += max(2, len(item.split()) + 2)
            raw = np.arange(1, 769, dtype=np.float32) + float(idx)
            vectors.append(l2_normalize_embedding(raw, target_dim=dimensions))
        return vectors, total_tokens


def test_mrl_truncation_base64_and_token_truncation() -> None:
    raw = np.linspace(0.1, 1.5, 768, dtype=np.float32)
    full = l2_normalize_embedding(raw)
    trunc = l2_normalize_embedding(raw, target_dim=256)
    assert len(full) == 768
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
        l2_normalize_embedding(raw, target_dim=769)

    assert truncate_token_ids([2, 10, 20, 30, 1], max_length=4, eos_token_id=1) == [2, 10, 20, 1]
    assert truncate_token_ids([2, 10, 20, 30], max_length=3, eos_token_id=1) == [2, 10, 20]
    assert truncate_token_ids([2, 10, 1], max_length=4, eos_token_id=1) == [2, 10, 1]


def test_default_max_context_and_all_core_settings() -> None:
    with patch.dict(
        os.environ,
        {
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
        assert settings.text_context_length == EMBEDDING_NATIVE_MAX_CONTEXT_LENGTH == 8192
        assert settings.openai_text_context_length == EMBEDDING_NATIVE_MAX_CONTEXT_LENGTH == 8192
        assert settings.embedding_num_streams == 0
        assert settings.embedding_num_threads in {0, eff_cpus}
        assert settings.ocr_num_workers >= 1 and settings.ocr_intra_op_threads >= 2
        assert settings.face_num_workers >= 1 and settings.face_intra_op_threads >= 2

    # Allow explicit override beyond 8K up to Gemma 4 RoPE capacity
    with patch.dict(os.environ, {"OPENAI_EMBEDDING_CONTEXT_LENGTH": "16384"}, clear=False):
        assert load_engine_settings().openai_text_context_length == 16384


def test_openai_models_auth_and_embeddings_contract() -> None:
    fake = _FakeOpenAIEngine()
    bearer_headers = {"Authorization": "Bearer secret-key"}
    lower_bearer_headers = {"Authorization": "bearer secret-key"}
    mt_headers = {"api-key": "secret-key"}

    with (
        patch.dict(os.environ, {"API_AUTH_KEY": "secret-key"}, clear=False),
        patch.object(server, "ResidentAIEngine", return_value=fake),
        TestClient(server.app) as client,
    ):
        # Status page mentions OpenAI compatibility and model name
        home = client.get("/")
        assert home.status_code == 200
        assert "/v1/embeddings" in home.text and "embeddinggemma-2" in home.text

        # Auth failures return OpenAI error envelope on OpenAI routes
        no_auth = client.get("/v1/models")
        assert no_auth.status_code == 401
        assert no_auth.headers.get("www-authenticate") == "Bearer"
        assert no_auth.json()["error"]["code"] == "invalid_api_key"
        assert no_auth.json()["error"]["type"] == "invalid_request_error"

        bad_auth = client.post(
            "/v1/embeddings",
            headers={"Authorization": "Bearer wrong-key"},
            json={"model": "embeddinggemma-2", "input": "hello"},
        )
        assert bad_auth.status_code == 401
        assert bad_auth.json()["error"]["code"] == "invalid_api_key"

        # MT-Photos routes keep legacy auth/validation contracts untouched
        mt_unauth = client.post("/check")
        assert mt_unauth.status_code == 401
        assert mt_unauth.json() == {"detail": "Invalid API key"}
        mt_bad_body = client.post("/clip/txt", headers=mt_headers, json={})
        assert mt_bad_body.status_code == 422
        assert "detail" in mt_bad_body.json()

        # /v1/models and /models with Bearer, lowercase bearer, and api-key fallback
        for hdrs in (bearer_headers, lower_bearer_headers, mt_headers):
            models_resp = client.get("/v1/models", headers=hdrs)
            assert models_resp.status_code == 200
            body = models_resp.json()
            assert body["object"] == "list"
            assert len(body["data"]) == 1
            assert body["data"][0]["id"] == "embeddinggemma-2"
            assert body["data"][0]["object"] == "model"
            assert body["data"][0]["owned_by"] == "google"

        assert client.get("/models", headers=bearer_headers).status_code == 200

        single_model = client.get("/v1/models/embeddinggemma-2", headers=bearer_headers)
        assert single_model.status_code == 200
        assert single_model.json()["id"] == "embeddinggemma-2"

        missing_model = client.get("/v1/models/text-embedding-3-small", headers=bearer_headers)
        assert missing_model.status_code == 404
        assert missing_model.json()["error"]["code"] == "model_not_found"

        slashed_missing = client.get("/v1/models/google/other", headers=bearer_headers)
        assert slashed_missing.status_code == 404
        assert slashed_missing.json()["error"]["code"] == "model_not_found"

        # Single string embedding (float default)
        r1 = client.post(
            "/v1/embeddings",
            headers=bearer_headers,
            json={
                "model": "embeddinggemma-2",
                "input": "hello openwebui",
                "user": "openwebui-user",
                "extra_ignored_field": True,
            },
        )
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["object"] == "list"
        assert b1["model"] == "embeddinggemma-2"
        assert len(b1["data"]) == 1
        assert b1["data"][0]["object"] == "embedding"
        assert b1["data"][0]["index"] == 0
        assert len(b1["data"][0]["embedding"]) == 768
        assert b1["usage"]["prompt_tokens"] == b1["usage"]["total_tokens"] == 4

        # Empty string allowed (common in RAG chunkers)
        r_empty = client.post(
            "/v1/embeddings",
            headers=bearer_headers,
            json={"model": "embeddinggemma-2", "input": ""},
        )
        assert r_empty.status_code == 200
        assert len(r_empty.json()["data"][0]["embedding"]) == 768

        # Batch string embeddings + /embeddings alias + dimensions + base64
        r_batch = client.post(
            "/embeddings",
            headers=bearer_headers,
            json={
                "model": "embeddinggemma-2",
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
            json={"model": "embeddinggemma-2", "input": [2, 100, 200, 1]},
        )
        assert r_tok1.status_code == 200
        assert r_tok1.json()["usage"]["prompt_tokens"] == 4
        assert len(r_tok1.json()["data"]) == 1

        r_tok2 = client.post(
            "/v1/embeddings",
            headers=bearer_headers,
            json={"model": "embeddinggemma-2", "input": [[2, 10, 1], [2, 20, 30, 1]]},
        )
        assert r_tok2.status_code == 200
        assert r_tok2.json()["usage"]["prompt_tokens"] == 7
        assert len(r_tok2.json()["data"]) == 2

        # Validation & error cases all follow OpenAI error schema
        bad_model = client.post(
            "/v1/embeddings",
            headers=bearer_headers,
            json={"model": "text-embedding-3-small", "input": "hi"},
        )
        assert bad_model.status_code == 404
        assert bad_model.json()["error"]["code"] == "model_not_found"
        assert bad_model.json()["error"]["param"] == "model"

        for bad_payload, expected_param in [
            ({"model": "embeddinggemma-2"}, "input"),
            ({"model": "embeddinggemma-2", "input": None}, "input"),
            ({"model": "embeddinggemma-2", "input": 123}, "input"),
            ({"model": "embeddinggemma-2", "input": []}, "input"),
            ({"model": "embeddinggemma-2", "input": [[]]}, "input"),
            ({"model": "embeddinggemma-2", "input": [True]}, "input"),
            ({"model": "embeddinggemma-2", "input": ["a", 1]}, "input"),
            ({"model": "embeddinggemma-2", "input": [-1, 2]}, "input"),
            ({"model": "embeddinggemma-2", "input": [[2, -1]]}, "input"),
            ({"model": "embeddinggemma-2", "input": [2, 999999]}, "input"),
            ({"model": "embeddinggemma-2", "input": ["x"] * 2049}, "input"),
            ({"model": "embeddinggemma-2", "input": "hi", "encoding_format": "int8"}, "encoding_format"),
            ({"model": "embeddinggemma-2", "input": "hi", "dimensions": 0}, "dimensions"),
            ({"model": "embeddinggemma-2", "input": "hi", "dimensions": -8}, "dimensions"),
            ({"model": "embeddinggemma-2", "input": "hi", "dimensions": 769}, "dimensions"),
            ({"model": "embeddinggemma-2", "input": "hi", "dimensions": True}, "dimensions"),
        ]:
            resp = client.post("/v1/embeddings", headers=bearer_headers, json=bad_payload)
            assert resp.status_code == 400, f"payload={bad_payload} got {resp.status_code}: {resp.text}"
            err = resp.json()["error"]
            assert err["type"] == "invalid_request_error"
            assert err["param"] == expected_param, f"payload={bad_payload} err={err}"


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
            json={"model": "embeddinggemma-2", "input": "no auth needed"},
        )
        assert resp.status_code == 200


def test_continuous_batcher_respects_token_budget_and_mixed_dimensions() -> None:
    class _DummyPool:
        def __init__(self) -> None:
            self.batch_shapes: list[tuple[int, int]] = []

        async def infer_async(self, feed_by_name: dict[str, Any], **_kwargs: Any) -> np.ndarray:
            ids = feed_by_name["input_ids"]
            self.batch_shapes.append(tuple(ids.shape))
            await asyncio.sleep(0.005)
            out = np.zeros((ids.shape[0], 768), dtype=np.float32)
            for row_idx in range(ids.shape[0]):
                seed = float(ids[row_idx, 0] + ids[row_idx, 1])
                out[row_idx] = np.arange(1, 769, dtype=np.float32) + seed
            return out

    async def _run() -> None:
        pool = _DummyPool()
        batcher = _ContinuousTextBatcher(
            pool,  # type: ignore[arg-type]
            tokenizer=None,  # type: ignore[arg-type]
            prompt_prefix="",
            max_batch_size=8,
            max_batch_tokens=512,
            batch_wait_seconds=0.005,
        )
        batcher.start()
        try:
            # 2 short sequences (100 tokens each -> fits in 512 budget) + 1 long sequence (400 tokens -> must split!)
            seq_a = [2] + [10] * 98 + [1]
            seq_b = [2] + [20] * 98 + [1]
            seq_long = [2] + [30] * 398 + [1]

            res_a, res_b, res_long = await asyncio.gather(
                batcher.encode_ids(seq_a, dimensions=None),
                batcher.encode_ids(seq_b, dimensions=128),
                batcher.encode_ids(seq_long, dimensions=256),
            )
            assert len(res_a) == 768
            assert len(res_b) == 128
            assert len(res_long) == 256
            assert all(bs * seq_len <= 512 for bs, seq_len in pool.batch_shapes)
            assert len(pool.batch_shapes) >= 2
        finally:
            await batcher.stop()

    asyncio.run(_run())


def test_continuous_batcher_multi_stream_fair_fanout() -> None:
    class _MultiStreamDummyPool:
        def __init__(self, num_streams: int = 6) -> None:
            self.num_streams = num_streams
            self.batch_shapes: list[tuple[int, int]] = []
            self._inflight = 0

        def has_idle_stream(self) -> bool:
            return self._inflight < self.num_streams

        async def infer_async(self, feed_by_name: dict[str, Any], **_kwargs: Any) -> np.ndarray:
            ids = feed_by_name["input_ids"]
            self.batch_shapes.append(tuple(ids.shape))
            self._inflight += 1
            try:
                await asyncio.sleep(0.005)
                out = np.ones((ids.shape[0], 768), dtype=np.float32)
                return out
            finally:
                self._inflight -= 1

    async def _run() -> None:
        pool = _MultiStreamDummyPool(num_streams=6)
        batcher = _ContinuousTextBatcher(
            pool,  # type: ignore[arg-type]
            tokenizer=None,  # type: ignore[arg-type]
            prompt_prefix="",
            max_batch_size=16,
            max_batch_tokens=8192,
            batch_wait_seconds=0.002,
        )
        batcher.start()
        try:
            # Medium/long docs (>=96 tokens) should dispatch at bs=1 across all streams (zero padding).
            long_seqs = [[2] + [10] * (120 + i * 20) + [1] for i in range(6)]
            long_results = await asyncio.gather(*(batcher.encode_ids(seq) for seq in long_seqs))
            assert len(long_results) == 6
            assert all(bs == 1 for bs, _ in pool.batch_shapes)

            pool.batch_shapes.clear()
            # 12 short queries on 6 streams should fan out across streams (<=4 per batch, never 1x12).
            short_seqs = [[2] + [20] * 16 + [1] for _ in range(12)]
            short_results = await asyncio.gather(*(batcher.encode_ids(seq) for seq in short_seqs))
            assert len(short_results) == 12
            assert max(bs for bs, _ in pool.batch_shapes) <= 4
            assert len(pool.batch_shapes) >= 3
        finally:
            await batcher.stop()

    asyncio.run(_run())


@pytest.mark.skipif(
    not (MODEL_DIR / "model_quantized.onnx").is_file(),
    reason="Staged EmbeddingGemma 2 ONNX model absent",
)
def test_real_embeddinggemma2_openai_endpoint_end_to_end() -> None:
    class _RealEmbeddingOnlyEngine:
        def __init__(self) -> None:
            self.emb = EmbeddingGemmaEngine(
                model_dir=MODEL_DIR,
                ov_cache_dir=PROJECT_ROOT / "cache" / "openvino",
                num_streams=0,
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

    with (
        patch.dict(os.environ, {"API_AUTH_KEY": "test-openai-key"}, clear=False),
        patch.object(server, "ResidentAIEngine", return_value=real_engine),
        TestClient(server.app) as client,
    ):
        # 1. Batch with mixed lengths (including Chinese + English + longer RAG doc)
        texts = [
            "OpenWebUI local knowledge base",
            "这是一段用于测试 OpenWebUI 知识库检索的较长中文文档内容。" * 12,
            "task: search result | query: orange cat",
            "orange cat",
        ]
        batch_resp = client.post(
            "/v1/embeddings",
            headers=headers,
            json={"model": "embeddinggemma-2", "input": texts},
        )
        assert batch_resp.status_code == 200
        body = batch_resp.json()
        assert body["model"] == "embeddinggemma-2"
        assert len(body["data"]) == len(texts)
        assert body["usage"]["prompt_tokens"] > 50
        assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"]

        vecs = [np.asarray(item["embedding"], dtype=np.float32) for item in body["data"]]
        for v in vecs:
            assert v.shape == (768,)
            assert np.isfinite(v).all()
            assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-4

        # 2. Verify order preservation & parity against single-item calls
        single_long = client.post(
            "/v1/embeddings",
            headers=headers,
            json={"model": "embeddinggemma-2", "input": texts[1]},
        ).json()
        v_single_long = np.asarray(single_long["data"][0]["embedding"], dtype=np.float32)
        assert float(np.dot(vecs[1], v_single_long)) >= 0.9999

        # 3. Verify /v1/embeddings does NOT auto-inject /clip/txt query prefix, while explicit prefix matches /clip/txt
        clip_resp = client.post("/clip/txt", headers=mt_headers, json={"text": "orange cat"}).json()
        v_clip = np.asarray([float(x) for x in clip_resp["result"]], dtype=np.float32)
        assert float(np.dot(vecs[2], v_clip)) >= 0.99999
        assert float(np.dot(vecs[3], v_clip)) < 0.999

        # 4. Verify Matryoshka dimensions=256 + base64 parity
        mrl_resp = client.post(
            "/v1/embeddings",
            headers=headers,
            json={
                "model": "embeddinggemma-2",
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
        assert float(np.dot(mrl_vec, expected_mrl)) >= 0.99999

        # 5. Verify pre-tokenized token IDs match raw text embedding & out-of-range ID returns 400
        assert real_engine.emb._tokenizer is not None
        tok_ids = list(real_engine.emb._tokenizer.encode(texts[0]).ids)
        tok_resp = client.post(
            "/v1/embeddings",
            headers=headers,
            json={"model": "embeddinggemma-2", "input": tok_ids},
        )
        assert tok_resp.status_code == 200
        assert tok_resp.json()["usage"]["prompt_tokens"] == len(tok_ids)
        v_tok = np.asarray(tok_resp.json()["data"][0]["embedding"], dtype=np.float32)
        assert float(np.dot(v_tok, vecs[0])) >= 0.99999

        bad_tok = client.post(
            "/v1/embeddings",
            headers=headers,
            json={"model": "embeddinggemma-2", "input": [2, 9999999, 1]},
        )
        assert bad_tok.status_code == 400
        assert bad_tok.json()["error"]["param"] == "input"

        # 6. Verify long context well beyond legacy 512 limit (2048 tokens) & full 8192 config
        assert real_engine.emb.summary["text_context_length"] == 8192
        assert real_engine.emb.summary["openai_context_length"] == 8192
        assert real_engine.emb.summary["cpu_threads"] >= 1
        long_doc = " ".join(f"section_{i}_embeddinggemma_long_context_rag_verification" for i in range(420))
        long_resp = client.post(
            "/v1/embeddings",
            headers=headers,
            json={"model": "embeddinggemma-2", "input": long_doc},
        )
        assert long_resp.status_code == 200
        long_body = long_resp.json()
        assert long_body["usage"]["prompt_tokens"] > 1500
        v_long = np.asarray(long_body["data"][0]["embedding"], dtype=np.float32)
        assert v_long.shape == (768,) and np.isfinite(v_long).all()
        assert abs(float(np.linalg.norm(v_long)) - 1.0) < 1e-4
