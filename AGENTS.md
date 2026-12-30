# AGENTS.md — MT-Photos AI OpenVINO v3.0.0 开发规范（简体中文）

> 本仓库已演进为 **单容器、全模型永久常驻高并发推理服务（v3.0.0）**，统一采用 **`tencent/WeMM-Embedding-2B` 官方 512 维 MRL**（无分支 zero-`If` + 5 级 Block-Schur 求逆 `INT8_ASYM` + `AUTO` Intel GPU [`V=f16, B=f32`] / 双路 2×24 核 NUMA CPU [`V=f32, B=f32`] 调度）+ **RapidOCR 3.10+** + **InsightFace 2.2+ (`antelopev2`)**。任何改动不得破坏 MT-Photos / OpenAI 客户端输入契约、不得回退到 `embeddinggemma-2` / QA-CLIP、不得引入 `torch`/`transformers`/`qwen-vl-utils` 依赖或在 `app/` 中导入 `PIL`。

---

## 1. 目录结构（唯一权威布局）

```
app/
├── __init__.py               # 版本号 3.0.0
├── config.py                 # 环境变量、日志、AVX-512 VNNI & NUMA 拓扑检测、Windows DLL 初始化
├── schemas.py                # 全部 MT-Photos 与 OpenAI 兼容客户端契约 Pydantic 模型
├── image_io.py               # 纯 OpenCV 上传读图与归一化（无 PIL / ffmpeg）
├── engine.py                 # ResidentAIEngine：启动并行预热、准入控制、优雅停机
├── server.py                 # FastAPI 统一入口（uvicorn app.server:app）
├── wemm/                     # WeMM-Embedding-2B（纯 OpenCV/NumPy/tokenizers 预处理 + AUTO 多流异步引擎）
├── rapidocr/                 # RapidOCR 3.10+ OpenVINO CPU 多实例常驻池
└── insightface/              # InsightFace 2.2+ antelopev2 ORT+OpenVINO EP CPU 多 worker 常驻池
scripts/
└── prepare_wemm_embedding_2b_ov.py  # 从 HF 原始权重独立二次导出与 NNCF INT8_ASYM 量化及门禁验收
tests/                        # pytest 套件（testpaths = ["tests"]）
```

> **防遮蔽铁律**：因为子包命名为 `app/rapidocr` 与 `app/insightface`，服务必须以包路径 **`uvicorn app.server:app`**（容器 `WORKDIR /srv`，代码在 `/srv/app`）运行，禁止把 `app/` 直接加入 `sys.path[0]` 遮蔽第三方 `rapidocr` / `insightface` 包。

---

## 2. 运行时与模型硬约束

- **运行时**：Python 3.14（`>=3.13,<3.15`），全仓由 `pyproject.toml` + `.python-version` + `uv.lock` 统一管理；生产运行环境严禁引入 `torch`、`transformers`、`qwen-vl-utils`，且 `/srv/app` 源码通过 AST 断言严禁导入 `PIL`、`torch`、`transformers`、`qwen_vl_utils`；本地验证使用 `uv run --no-config`。
- **设备调度（`EMBEDDING_DEVICE=AUTO`）**：
  - Docker 镜像基于 Debian 13 (`trixie`)，构建期通过 `sources.sid.list` + `intel-gpu-runtime.pref`（安装完成后即删除）安装 Intel OpenCL / Level Zero 运行时（`ocl-icd-libopencl1`、`libze1`、`intel-opencl-icd`、`libze-intel-gpu1`）。
  - `EMBEDDING_DEVICE=AUTO` 自动检测 Intel GPU（显式绑定 `AUTO:<intel_gpu>,CPU` 并关闭 `ENABLE_STARTUP_FALLBACK`，避开非 Intel 独显），透传 `/dev/dri` 时开箱调用 Intel GPU 并开启 `OV_CACHE_DIR` OpenCL 编译缓存；无 Intel GPU（如双路至强 2×24 核服务器）时自动零报错回落纯 CPU 并禁用 CPU `.blob` 磁盘缓存。
- **全模型永久常驻并行**：
  - 启动时并行加载并预热 WeMM-Embedding-2B、RapidOCR、InsightFace，运行期间永不因空闲或切换模型族而卸载。
  - `/clip/img`、`/clip/txt`、`/ocr`、`/represent` 及 `/v1/embeddings` 必须支持真正并发执行。
- **WeMM-Embedding-2B（官方 512 维 MRL）**：
  - 模型：`tencent/WeMM-Embedding-2B`（Qwen3.5-2B 24 层 ViT + 18 层 Gated DeltaNet + 6 层门控全注意力），导出为 OpenVINO 2026.5 NNCF `INT8_ASYM`（per-channel）IR（`vision_encoder.xml/.bin` + `backbone.xml/.bin` + `embed_tokens_bf16_u16.npy` + `tokenizer.json` + `config.json`）。
  - **无分支 IR 与 5 级 Block-Schur 硬要求**：`backbone.xml` 必须满足 **`If` 节点数 `== 0`**、**`Loop` 节点数 `== 18`**、Chunk-32 GDN 采用无条件稳定的 **5 级 Block-Schur 精确三角求逆**（消除长文档 FP32 相消与 `NaN`，CPU 覆盖 8K 上下文）、原生输出 **`[B, 512]`** 官方 512 维 MRL 归一化向量（含第 23 层单末位 Token 无损裁剪 + 完整 2048 维 RMS 分母后切片 `[:512]` 缩放与 L2 归一化）。
  - **分设备精度锁（`GPU: V=f16/B=f32`，`CPU: V=f32/B=f32`）**：Backbone 在**所有设备**硬编码锁定 `INFERENCE_PRECISION_HINT="f32"`（严禁降级为 `f16`/`bf16`，避免 18 层 GDN 产出 `NaN`）；Vision Encoder 在 Intel GPU 路径编译为 `f16`（4.3× 提速且零 `NaN`），在纯 CPU 多流路径锁定 `f32`（规避 OpenVINO 2026.5 CPU 插件 `NUM_STREAMS>=2` + `f16` 的 `All-NaN` 缺陷）；`AUTO:<intel_gpu>,CPU` 通过 `DEVICE_PROPERTIES` 显式区分 `GPU` 与 `CPU` 精度；严禁启用 `CPU_DENORMALS_OPTIMIZATION`。
  - **动态长宽比 `res_256` 预处理**：默认 `EMBEDDING_MAX_PIXELS=262144`（正方形 `512×512` -> `256` 视觉 token）、`EMBEDDING_MIN_PIXELS=4096`，纯 OpenCV + NumPy 保持原长宽比 `smart_resize` 与两遍抗锯齿双三次缩放（严禁回退 `224×224` 裁剪），`load_wemm_tokenizer` 强制覆盖 NFC normalizer 以与 `transformers` 逐 token 100% 对齐并自动追加 `<embedding>` (`248077`)，batch 统一使用 **right-padding**。
  - **双路 `2×24 核`（48C96T, 2 NUMA）优化**：`embed_tokens_bf16_u16.npy` 原位 `uint16` 常驻内存按需位左移查表（立省 ~1 GB RAM）；CPU 流数默认 `min(numa_nodes * 4, max(2, cpu_count // 6))`；超长文本（`seq_len > 512`）在 CPU 路由至独立临时 `InferRequest` 长序列隔离通道防止多流 scratch 内存膨胀。
- **RapidOCR**：`rapidocr>=3.10.1`，原生 `Det/Cls/Rec.engine_type = EngineType.OPENVINO`（纯 CPU 多实例池，默认上限 8 worker，单 worker 线程控制在单 NUMA 内 `<=8`）。
- **InsightFace**：`insightface>=2.2` + `onnxruntime>=1.32.0` + `onnxruntime-ep-openvino>=1.9.0`，模型固定 `antelopev2`，`static_shape_sessions=False`，严禁静默回退到 `CPUExecutionProvider`，使用本地 `app/insightface/align.py` 5 点相似变换对齐（默认上限 6 worker，单 worker 线程控制在单 NUMA 内 `<=8`）。

---

## 3. 客户端 API Schema 契约（严禁破坏）

- 鉴权：Header `api-key`；`API_AUTH_KEY` 为空或 `"no-key"` 时跳过；失败返回 HTTP 401 `detail="Invalid API key"`。
- `GET /`：HTML 状态页。
- `POST /check`：`{"result": "pass", "title": "mt-photos-ai服务", "help": "https://mtmt.tech/docs/advanced/ocr_api"}`。
- `POST /restart`、`/restart_v2`、`/restartV2`、`/restartv2`：轻量 `gc.collect()`（保持常驻模型热态），返回 `{"result": "pass"}`。
- `POST /clip/txt`：入参 `{"text": "<str>"}`，成功 `{"result": ["<16位小数>" × 512]}`，失败 `{"result": [], "msg": "<err>"}`。
- `POST /clip/img`：入参 `file`，成功 `{"result": ["<16位小数>" × 512]}`，失败 `{"result": [], "msg": "<err>"}`。
- `POST /ocr`：入参 `file`，成功 `{"result": {"texts": [...], "scores": [...], "boxes": [{"x","y","width","height"}]}}`，失败 `{"result": [], "msg": "<err>"}`。
- `POST /represent`：入参 `file`，成功 `{"detector_backend": "insightface", "recognition_model": "antelopev2", "result": [{"embedding": [...], "facial_area": {"x","y","w","h"}, "face_confidence": ...}]}`；未检出人脸返回 `{"result": []}`，其余异常返回 `{"result": [], "msg": "<err>"}`。
- OpenAI 兼容 Embedding 接口（复用 `API_AUTH_KEY`，支持 `Authorization: Bearer <key>` 及 `api-key` Header，错误遵循标准 `{"error": {...}}`）：
  - `GET /v1/models` & `GET /v1/models/{model_id}`（含 `/models` 别名）：暴露模型 `wemm-embedding-2b`（`owned_by="tencent"`）。
  - `POST /v1/embeddings`（含 `/embeddings` 别名）：支持 `input`（`str | list[str] | list[int] | list[list[int]]`）、`encoding_format`（`float` / `base64`）、`dimensions`（`1..512` 官方 512 维基础上 MRL 截断重归一化）、真实 `usage` 计数。
