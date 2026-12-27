# MT-Photos AI OpenVINO (v2.1.0)

面向 [MT-Photos](https://mtmt.tech/) 的**单容器、纯 CPU、全模型常驻内存高并发** AI 统一推理服务。

v2.0.0 全面告别旧版 QA-CLIP、Intel 核显强绑定以及多容器拆分架构，升级为：

- **图文向量（`/clip/img` & `/clip/txt`）**：[**Google EmbeddingGemma 2**](https://huggingface.co/google/embeddinggemma-2)（[`onnx-community/embeddinggemma-2-ONNX`](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX) INT8 `MatMulNBits`，768 维，100+ 语言与中文强语义检索）
- **OpenAI 兼容 Embedding 服务（`/v1/embeddings` & `/v1/models`）**：直接复用常驻的 EmbeddingGemma 2 引擎与同一份 `API_AUTH_KEY`，模型名为 `embeddinggemma-2`，支持单条/批量文本与 token ID 输入、8K 上下文、`float`/`base64` 编码、Matryoshka `dimensions` 截断重归一化与精确 token `usage` 统计，开箱兼容 **OpenWebUI**、OpenAI SDK 等标准客户端
- **文字识别（`/ocr`）**：**RapidOCR `>=3.10.1`**（原生 OpenVINO CPU 后端，多实例常驻并行池）
- **人脸识别（`/represent`）**：**InsightFace `>=2.2` (`antelopev2`)**（ONNX Runtime + 插件式 `onnxruntime-ep-openvino` CPU，多 worker 常驻并行池）
- **单容器高并发调度**：取消独立 Text-CLIP 容器与单活模型切换，全部模型启动即预热常驻内存，四模态真正并发推理，**100% 保持 MT-Photos 客户端请求/响应 Schema 兼容**。

---

## 核心特性

1. **纯 CPU 开箱即用（自动利用 AVX-512 VNNI / AVX-VNNI）**
   - 镜像不含任何 Intel GPU / OpenCL / LevelZero 驱动依赖，无需映射 `/dev/dri` 或配置 `video`/`render` 用户组，可直接部署在普通 x86 服务器、双路 Xeon（如 `Silver 4310` AVX-512 VNNI）、NAS 或虚拟机上。
   - EmbeddingGemma 2 采用块级 INT8 权重量化 + FP32 激活（避开官方 README 警示的 FP16 溢出 `NaN` 风险），OpenVINO CPU 后端自动调度 AVX-512 VNNI / AVX-VNNI 加速。
2. **vLLM 风格常驻并行引擎（全核满载调度）**
   - **图文共享单一主干 + 双缓冲异步多流**：`/clip/img` 第二阶段融合与 `/clip/txt`、`/v1/embeddings` 共享同一份编译后的 `model_quantized.onnx`，自动感知容器 CPU 核数（兼容 Linux cgroup v1/v2 配额）与多 NUMA 拓扑，开启 OpenVINO `NUM_STREAMS=AUTO`（自动每 NUMA 节点本地权重复制与单节点内流绑定）+ 双缓冲 `AsyncOVInferPool`（`2× OPTIMAL_NUMBER_OF_INFER_REQUESTS`），消灭回调空泡，吃满多核 CPU。
   - **Stream-Aware 智能动态微批 + LJF 调度**：空载 0ms 即时发射；超短查询按活跃流数动态合微批打满全部并发流；中长文档（`>=96` tokens）以 `bs=1` 零 Padding 跨流并行并采用 Longest-Job-First (LJF) 降序派发消除尾效应，默认完整支持 EmbeddingGemma 2 官方最大 **8,192 tokens** 上下文（架构 RoPE 上限 262,144）。
   - **四模态零互斥并行**：Embedding + RapidOCR + InsightFace 全部按宿主机可用 CPU 核数自适应分配 worker 与线程并启动预热，消除冷启动与切换重载延迟。
3. **内置 OpenVINO 2026.5 精度与稳定性修复**
   - **2D RoPE `position_ids` 补丁**：修复 OpenVINO 2026.5 ONNX 前端对 `com.microsoft::RotaryEmbedding` 偏移常量的误译（文本余弦相似度相对官方 PyTorch FP32 从 `0.839` 恢复至 **`0.99995`**，图像 **`0.9955`**）。
   - **禁用 CPU `MatMulNBits` `.blob` 缓存**：规避 OpenVINO 2026.5 CPU 缓存反序列化导致二次启动输出 `NaN` 的上游缺陷。

---

## 仓库目录结构

```text
.
├── app/
│   ├── __init__.py                 # 版本信息 (2.1.0)
│   ├── config.py                   # 环境变量、日志、AVX-512 VNNI 检测、运行时配置
│   ├── schemas.py                  # MT-Photos 客户端契约 Pydantic Schema
│   ├── image_io.py                 # 纯 OpenCV 图像解码与归一化（含 GIF 首帧与 16-bit 降阶）
│   ├── engine.py                   # 统一常驻引擎编排器（并行预热、并发准入、优雅停机）
│   ├── server.py                   # FastAPI 服务入口 (uvicorn app.server:app)
│   ├── embeddinggemma/
│   │   ├── preprocess.py           # 纯 OpenCV/NumPy 等比 patch 预处理与模板构建
│   │   ├── rope_patch.py           # OpenVINO 2D RotaryEmbedding 幂等修补
│   │   └── engine.py               # AsyncOVInferPool + 文本连续微批 + 图像两阶段异步管道
│   ├── rapidocr/
│   │   └── engine.py               # RapidOCR 多实例常驻 OpenVINO CPU 池
│   └── insightface/
│       ├── align.py                # 本地 5 点 Umeyama 相似变换与 OpenCV 仿射对齐
│       └── engine.py               # InsightFace antelopev2 多 worker 常驻 ORT+OV EP 池
├── scripts/
│   └── prepare_embeddinggemma2_onnx.py  # 下载精简 INT8 ONNX 并原地应用 2D RoPE 补丁
├── tests/                          # pytest 单元测试与四模态并发回归
├── Dockerfile                      # 单容器纯 CPU 构建文件 (Python 3.14 + Debian 13)
├── docker-compose.example.yml      # 单容器部署示例
├── pyproject.toml                  # uv 依赖与 ruff/pytest 配置
└── sources.list                    # Debian 13 清华源
```

---

## 快速部署（Docker）

### 1. 直接使用 Docker Compose（推荐）

参考 [docker-compose.example.yml](docker-compose.example.yml)：

```yaml
services:
  mt-photos-ai-openvino:
    image: molyleaf/mt-photos-ai-openvino:2.1.0
    container_name: mt-photos-ai-openvino
    init: true
    security_opt:
      - no-new-privileges:true
    ports:
      - "8060:8060"
    environment:
      API_AUTH_KEY: "mt_photos_ai_extra"
      EMBEDDING_MAX_SOFT_TOKENS: "280"
      EMBEDDING_NUM_STREAMS: "auto"
      EMBEDDING_NUM_THREADS: "0"
      TEXT_CLIP_CONTEXT_LENGTH: "8192"
      OPENAI_EMBEDDING_CONTEXT_LENGTH: "8192"
      TEXT_BATCH_MAX_SIZE: "16"
      TEXT_BATCH_MAX_TOKENS: "8192"
      TEXT_BATCH_WAIT_MS: "2"
      OCR_NUM_WORKERS: "0"
      FACE_NUM_WORKERS: "0"
      MAX_CONCURRENT_REQUESTS: "64"
      PREWARM_MODELS: "true"
      LOG_LEVEL: "WARNING"
      PORT: "8060"
    restart: unless-stopped
```

启动服务：

```bash
docker compose -f docker-compose.example.yml up -d
```

在 MT-Photos 后台将 **智能识别 API** 与 **CLIP 文本/图像 API** 全部指向同一地址即可（如 `http://<host>:8060`，Header `api-key` 对应 `API_AUTH_KEY`）。

### OpenWebUI 接入配置（OpenAI 兼容 Embedding）

在 OpenWebUI 管理后台 **Settings → Documents（文档）** 中配置：

- **Embedding Model Engine**：`OpenAI`
- **OpenAI API Base URL**：`http://<host>:8060/v1`
- **OpenAI API Key**：与容器环境变量 `API_AUTH_KEY` 相同（通过标准 `Authorization: Bearer <API_AUTH_KEY>` 鉴权）
- **Embedding Model**：`embeddinggemma-2`

> **RAG 检索精度优化（可选）**：`/v1/embeddings` 默认**不会**像 `/clip/txt` 那样自动拼接查询前缀，以避免污染文档切片。如需发挥 EmbeddingGemma 2 的最佳非对称 RAG 检索效果，可在 OpenWebUI 高级设置中分别配置：
> - Query Prefix (`RAG_EMBEDDING_QUERY_PREFIX`)：`task: search result | query: `
> - Content Prefix (`RAG_EMBEDDING_CONTENT_PREFIX`)：`title: none | text: `

### 2. 从源码本地构建镜像

1. 准备模型文件：
   - **EmbeddingGemma 2 INT8 ONNX**（自动拉取并原地打 2D RoPE 补丁，约 517 MiB）：
     ```bash
     uv run --no-config python scripts/prepare_embeddinggemma2_onnx.py
     ```
   - **InsightFace `antelopev2`**：将 `scrfd_10g_bnkps.onnx` 与 `glintr100.onnx` 放置到 `models/insightface/models/antelopev2/`。
   - **RapidOCR**：构建镜像时已自动内置 PP-OCR Det/Cls/Rec ONNX 模型，支持完全离线启动且全部模型启动即常驻内存。

2. 构建镜像：
   ```bash
   DOCKER_BUILDKIT=1 docker build -t molyleaf/mt-photos-ai-openvino:2.1.0 .
   ```

---

## 环境变量说明

| 变量名 | 默认值 | 说明 |
|---|---|---|
| `API_AUTH_KEY` | `mt_photos_ai_extra` | 统一鉴权密钥（MT-Photos 使用 `api-key`，OpenAI 端点支持 `Authorization: Bearer <key>` 及 `api-key`）；设为 `no-key` 或空字符串关闭鉴权 |
| `PORT` | `8060` | 服务监听端口 |
| `LOG_LEVEL` | `WARNING` | 日志级别（`DEBUG` / `INFO` / `WARNING` / `ERROR`） |
| `EMBEDDING_NUM_STREAMS` | `auto`（`0`） | OpenVINO Embedding 并发流数；`auto`/`0` 自动按可用核数切分最优流数吃满全核（设为 `1` 可切换为单请求全核极致低延迟模式） |
| `EMBEDDING_NUM_THREADS` | `0`（自动全核） | OpenVINO Embedding 推理总线程数；`0` 自动解锁全部可用核心（兼容 Docker `--cpus` cgroup 配额） |
| `EMBEDDING_MAX_SOFT_TOKENS` | `280` | 图像最大视觉 soft token 预算（可选 `70 / 140 / 280 / 560 / 1120`；调低可成倍提速） |
| `TEXT_CLIP_PROMPT_PREFIX` | `task: search result \| query: ` | `/clip/txt` 文本检索任务指令前缀（已以 `task:` 开头时不重复拼接） |
| `TEXT_CLIP_CONTEXT_LENGTH` | `8192` | `/clip/txt` 最大输入 token 长度（默认 EmbeddingGemma 2 官方最大 8K 窗口，支持 `max` 或显式调高至 RoPE 上限 `262144`） |
| `TEXT_BATCH_MAX_SIZE` | `16` | 短文本连续动态微批最大批大小（调度器会自动按并发流数与序列长度自适应分片） |
| `TEXT_BATCH_MAX_TOKENS` | `8192` | 文本微批最大填充 token 预算（单条超长序列自动 `bs=1` 放行不截断，防止多长文本混批爆内存） |
| `TEXT_BATCH_WAIT_MS` | `2` | 满载时短文本微批聚合等待窗口（毫秒；空闲流可用时 0ms 即时发射） |
| `OPENAI_EMBEDDING_MODEL_NAME` | `embeddinggemma-2` | OpenAI 兼容接口对外暴露的模型 ID |
| `OPENAI_EMBEDDING_CONTEXT_LENGTH` | `8192` | OpenAI `/v1/embeddings` 最大输入 token 长度（默认 EmbeddingGemma 2 官方最大 8K 窗口，支持 `max` 或显式调高） |
| `OPENAI_EMBEDDING_PROMPT_PREFIX` | `""`（空） | OpenAI `/v1/embeddings` 可选默认文本前缀（默认留空，按调用方原文编码） |
| `OCR_NUM_WORKERS` | `0`（自适应 `2..8`） | RapidOCR 常驻并行实例数；`0` 按可用核数自适应（`cpu_count // 4`，范围 2–8） |
| `OCR_INTRA_OP_THREADS` | `0`（自适应均衡） | 每个 RapidOCR worker 的 OpenVINO CPU 线程数 |
| `FACE_NUM_WORKERS` | `0`（自适应 `2..6`） | InsightFace 常驻并行 worker 数；`0` 按可用核数自适应（`cpu_count // 4`，范围 2–6） |
| `FACE_INTRA_OP_THREADS` | `0`（自适应全核均衡） | 每个 InsightFace worker 的 OpenVINO CPU 线程数 |
| `MAX_CONCURRENT_REQUESTS` | `64` | 全局异步并发准入上限 |
| `PREWARM_MODELS` | `true` | 启动时并行加载并预热全部模型，消除首请求冷启动 |
| `MODEL_PATH` | `/models` | 模型根目录 |
| `EMBEDDING_GEMMA2_MODEL_DIR` | `/models/embeddinggemma-2/onnx` | EmbeddingGemma 2 ONNX 目录 |

---

## API 接口契约

所有业务端点（除 `GET /` 外）均校验请求头 `api-key`：

| 端点 | 方法 | 请求格式 | 成功响应 Schema |
|---|---|---|---|
| `/` | `GET` | — | HTML 状态页 |
| `/check` | `POST` | — | `{"result":"pass","title":"mt-photos-ai服务","help":"..."}` |
| `/restart` `/restart_v2` `/restartV2` `/restartv2` | `POST` | — | `{"result":"pass"}`（常驻模式执行轻量 GC，不卸载热模型） |
| `/clip/txt` | `POST` | JSON `{"text": "..."}` | `{"result": ["<16位小数>", ...]}`（768 维 L2 归一化） |
| `/clip/img` | `POST` | `multipart/form-data` (`file`) | `{"result": ["<16位小数>", ...]}`（768 维 L2 归一化） |
| `/ocr` | `POST` | `multipart/form-data` (`file`) | `{"result": {"texts":[...],"scores":[...],"boxes":[{"x","y","width","height"}]}}` |
| `/represent` | `POST` | `multipart/form-data` (`file`) | `{"detector_backend":"insightface","recognition_model":"antelopev2","result":[{"embedding":[512],"facial_area":{"x","y","w","h"},"face_confidence":...}]}` |
| `/v1/models`（别名 `/models`） | `GET` | Header `Authorization: Bearer <key>` | `{"object":"list","data":[{"id":"embeddinggemma-2","object":"model","created":...,"owned_by":"google"}]}` |
| `/v1/models/{model_id}` | `GET` | Header `Authorization: Bearer <key>` | 单个 `model` 对象（不存在返回标准 OpenAI 404 错误） |
| `/v1/embeddings`（别名 `/embeddings`） | `POST` | JSON `{"model":"embeddinggemma-2","input":...,"encoding_format":"float"\|"base64","dimensions":1..768}` | 标准 OpenAI `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[...]}],"model":"embeddinggemma-2","usage":{"prompt_tokens":N,"total_tokens":N}}` |

---

## 实测性能参考（`molyleaf/mt-photos-ai-openvino:2.0.0` 单容器）

测试环境：Debian 13 单容器纯 CPU（无 `/dev/dri`，宿主 `Core Ultra 7 270K Plus`，默认 `EMBEDDING_NUM_STREAMS=2, OCR_NUM_WORKERS=2, FACE_NUM_WORKERS=2`）：

| 指标 | 实测值 |
|---|---|
| 镜像体积 | **~2.98 GB** |
| 冷启动 + 四模态全量预热 | **~5.5 s** |
| 全模型常驻内存 | **~5.05 GiB** |
| 首请求 `/clip/txt`（预热后） | **~32 ms**（热态 ~25 ms） |
| 首请求 `/clip/img`（280 soft tokens） | **~866 ms** |
| 首请求 `/ocr` | **~125 ms** |
| 首请求 `/represent`（6 张人脸） | **~220 ms** |
| `/clip/txt` ×32 并发吞吐 | **~107–126 req/s** |
| `/clip/img` ×12 并发吞吐 | **~1.70 img/s**（均摊 ~588 ms/图） |
| 四模态 30 并发混合压测（16 文 + 6 图 + 4 OCR + 4 人脸） | **总耗时 ~4.69 s**，0 错误 |

> 若部署在双路 `2× Xeon Silver 4310`（24C48T，AVX-512 VNNI）上，默认 `EMBEDDING_NUM_STREAMS=2` 可天然 1:1 映射双路 NUMA 节点，推荐保留默认配置；若对图片索引吞吐要求更高，可将 `EMBEDDING_MAX_SOFT_TOKENS` 调至 `140` 或 `70`。

---

## 本地开发与测试

```bash
# 离线同步与代码检查
uv run --no-config ruff check app scripts tests

# 运行全量单元测试与四模态并发回归
uv run --no-config pytest -v

# 本地启动服务（注意使用包路径 app.server:app）
uv run --no-config uvicorn app.server:app --host 0.0.0.0 --port 8060
```

## License

[LICENSE](LICENSE)
