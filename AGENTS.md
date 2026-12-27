# AGENTS.md — MT-Photos AI OpenVINO v2.1.0 开发规范（简体中文）

> 本仓库已收敛为 **单容器、纯 CPU（支持 AVX-512 VNNI）、全模型常驻内存高并发推理服务（v2.1.0）**。任何改动不得破坏客户端请求/响应 Schema、不得引入核显依赖或回退到旧 QA-CLIP / 多容器架构。

---

## 1. 目录结构（唯一权威布局）

```
app/
├── __init__.py               # 版本号 2.1.0
├── config.py                 # 环境变量、日志、CPU AVX-512 VNNI 检测、Windows DLL 初始化
├── schemas.py                # 全部 MT-Photos 客户端契约 Pydantic 模型
├── image_io.py               # 纯 OpenCV 上传读图与归一化（无 PIL / ffmpeg）
├── engine.py                 # ResidentAIEngine：启动并行预热、准入控制、优雅停机
├── server.py                 # FastAPI 统一入口（uvicorn app.server:app）
├── embeddinggemma/           # EmbeddingGemma 2（preprocess + RoPE 2D 补丁 + 多流/动态批引擎）
├── rapidocr/                 # RapidOCR 3.10+ OpenVINO CPU 多实例常驻池
└── insightface/              # InsightFace 2.2+ antelopev2 ORT+OpenVINO EP CPU 多 worker 常驻池
scripts/
└── prepare_embeddinggemma2_onnx.py  # 拉取精简 INT8 ONNX 并原地应用 2D RoPE 补丁
tests/                        # pytest 套件（testpaths = ["tests"]）
```

> **防遮蔽铁律**：因为子包命名为 `app/rapidocr` 与 `app/insightface`，服务必须以包路径 **`uvicorn app.server:app`**（容器 `WORKDIR /srv`，代码在 `/srv/app`）运行，禁止把 `app/` 直接加入 `sys.path[0]` 遮蔽第三方 `rapidocr` / `insightface` 包。

---

## 2. 运行时与模型硬约束

- **运行时**：Python 3.14（`>=3.13,<3.15`），全仓由 `pyproject.toml` + `.python-version` + `uv.lock` 统一管理；本地验证使用 `uv run --no-config`。
- **纯 CPU 路线**：不引入任何 Intel iGPU / OpenCL / LevelZero 运行时包，也不依赖 `/dev/dri`。
- **全模型永久常驻并行**：
  - 启动时并行加载并预热 EmbeddingGemma 2、RapidOCR、InsightFace，运行期间永不因空闲或切换模型族而卸载。
  - `/clip/img`、`/clip/txt`、`/ocr`、`/represent` 必须支持四模态真正并发执行。
- **EmbeddingGemma 2**：
  - 模型：`onnx-community/embeddinggemma-2-ONNX` INT8 `MatMulNBits`（`vision_encoder_quantized.onnx` + `model_quantized.onnx` + `config.json` + `tokenizer.json`），图文共享单一 `model_quantized.onnx` 编译实例。
  - **禁止对 CPU `MatMulNBits` 启用 OpenVINO `.blob` 缓存**（OpenVINO 2026.5 二次反序列化 `.blob` 会输出 `NaN`）。
  - `model_quantized.onnx` 必须包含 2D `RotaryEmbedding` `position_ids` 补丁（`_mt_ov_rope_pos_2d`），确保 OpenVINO CPU 与 ORT / PyTorch FP32 余弦相似度 `>= 0.9999`。
  - 文本查询默认自动前置 `"task: search result | query: "`（已带 `task:` 不重复拼接）；图像输入不加文本前缀；全文本端点默认完整支持 EmbeddingGemma 2 最大 **8,192 tokens** 上下文。
  - 向量维度固定 `768`，L2 归一化；默认开启 OpenVINO `NUM_STREAMS=AUTO` + 全核 `INFERENCE_NUM_THREADS` + 双缓冲异步池 + Stream-Aware 调度以吃满多核 CPU。
- **RapidOCR**：`rapidocr>=3.10.1`，原生 `Det/Cls/Rec.engine_type = EngineType.OPENVINO`（纯 CPU 多实例池），无 monkey patch、无 `rapidocr-openvino`。
- **InsightFace**：`insightface>=2.2` + `onnxruntime>=1.32.0` + `onnxruntime-ep-openvino>=1.9.0`，模型固定 `antelopev2`，`static_shape_sessions=False`，严禁静默回退到 `CPUExecutionProvider`，使用本地 `app/insightface/align.py` 5 点相似变换对齐。

---

## 3. 客户端 API Schema 契约（严禁破坏）

- 鉴权：Header `api-key`；`API_AUTH_KEY` 为空或 `"no-key"` 时跳过；失败返回 HTTP 401 `detail="Invalid API key"`。
- `GET /`：HTML 状态页。
- `POST /check`：`{"result": "pass", "title": "mt-photos-ai服务", "help": "https://mtmt.tech/docs/advanced/ocr_api"}`。
- `POST /restart`、`/restart_v2`、`/restartV2`、`/restartv2`：轻量 `gc.collect()`（保持常驻模型热态），返回 `{"result": "pass"}`。
- `POST /clip/txt`：入参 `{"text": "<str>"}`，成功 `{"result": ["<16位小数>" × 768]}`，失败 `{"result": [], "msg": "<err>"}`。
- `POST /clip/img`：入参 `file`，成功 `{"result": ["<16位小数>" × 768]}`，失败 `{"result": [], "msg": "<err>"}`。
- `POST /ocr`：入参 `file`，成功 `{"result": {"texts": [...], "scores": [...], "boxes": [{"x","y","width","height"}]}}`，失败 `{"result": [], "msg": "<err>"}`。
- `POST /represent`：入参 `file`，成功 `{"detector_backend": "insightface", "recognition_model": "antelopev2", "result": [{"embedding": [...], "facial_area": {"x","y","w","h"}, "face_confidence": ...}]}`；未检出人脸返回 `{"result": []}`，其余异常返回 `{"result": [], "msg": "<err>"}`。
- OpenAI 兼容 Embedding 接口（复用 `API_AUTH_KEY`，支持 `Authorization: Bearer <key>` 及 `api-key` Header，错误遵循标准 `{"error": {...}}`）：
  - `GET /v1/models` & `GET /v1/models/{model_id}`（含 `/models` 别名）：暴露模型 `embeddinggemma-2`。
  - `POST /v1/embeddings`（含 `/embeddings` 别名）：支持 `input`（`str | list[str] | list[int] | list[list[int]]`）、`encoding_format`（`float` / `base64`）、`dimensions`（`1..768` MRL 截断重归一化）、真实 `usage` 计数；默认不自动附加 `/clip/txt` 查询前缀。
