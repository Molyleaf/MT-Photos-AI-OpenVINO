# MT-Photos AI OpenVINO (v3.0.0)

面向 [MT-Photos](https://mtmt.tech/) 与 OpenAI 兼容 RAG 客户端（如 OpenWebUI）的**单容器、全模型永久常驻高并发** AI 统一推理服务。

v3.0.0 全面告别旧版 `EmbeddingGemma 2`（768 维高负样本基线与 Hubness 瓶颈），升级为：

- **图文向量（`/clip/img` & `/clip/txt`）**：[**Tencent WeMM-Embedding-2B**](https://huggingface.co/tencent/WeMM-Embedding-2B)（Qwen3.5-2B 24 层动态长宽比 ViT + 18 层 Gated DeltaNet + 6 层门控全注意力，OpenVINO 2026.5 无分支 zero-`If` `INT8_ASYM` IR，**原生官方 512 维 MRL**，中文短词、截图、小票与跨语言语义检索全面跃升）
- **OpenAI 兼容 Embedding 服务（`/v1/embeddings` & `/v1/models`）**：直接复用常驻的 WeMM-Embedding-2B 引擎与同一份 `API_AUTH_KEY`，默认模型名 `wemm-embedding-2b`（`owned_by="tencent"`），默认输出官方 **512 维 MRL** 向量，支持单条/批量文本与 token ID 输入、8K 上下文、`float`/`base64` 编码、Matryoshka `dimensions`（`1..512`）截断重归一化与真实 token `usage` 统计
- **文字识别（`/ocr`）**：**RapidOCR `>=3.10.1`**（原生 OpenVINO CPU 后端，多实例常驻并行池，模型已内置镜像）
- **人脸识别（`/represent`）**：**InsightFace `>=2.2` (`antelopev2`)**（ONNX Runtime + 插件式 `onnxruntime-ep-openvino` CPU，多 worker 常驻并行池）
- **单容器智能设备调度（`EMBEDDING_DEVICE=AUTO`）**：镜像内置 Debian Intel OpenCL / Level Zero 运行时，透传 `/dev/dri` 时开箱自动调用 Intel 核显/独显（`GPU: Vision=f16 / Backbone=f32` + OpenCL 磁盘缓存），无 Intel GPU 的双路至强纯 CPU 服务器则自动零报错回落至双路 NUMA 优化多流 CPU 推理（`CPU: Vision=f32 / Backbone=f32`，规避 OpenVINO CPU 多流 `f16` 异常并保持零 `NaN`），**100% 保持 MT-Photos 客户端输入契约与响应结构兼容**。

---

## 核心特性

1. **官方 512 维 MRL 与计算图级零损优化**
   - `512` 为 WeMM-Embedding-2B 官方显式监督训练的一等 MRL 维度，相比原生 2048 维节省 **75%** 向量存储与检索内存（相比 768 维再省 **33.3%**），与 MT-Photos 新的默认 512 维向量契约天然一致。
   - **第 23 层末位单 Token 无损裁剪 + 最终 RMSNorm 512 维裁剪**：Backbone IR 仅对最后一个有效 `<embedding>` token 执行第 23 层全注意力 Q/gate/`o_proj`、SwiGLU MLP 与完整 2048 维 RMS 分母归一化，直接原生输出 `[B, 512]` L2 归一化向量（相对未裁剪 24 层 PyTorch FP32 余弦 **`>= 0.999999`**）。
   - **无分支（zero-`If`）+ 5 级 Block-Schur 精确三角求逆**：Chunk-32 GDN 恒正 padding（`If == 0`、`Loop == 18`），彻底消除 Intel GPU 动态分支崩溃；以无条件稳定的 5 级 Block-Schur 分块求逆取代幂倍增求逆，彻底消除长文档 FP32 灾难性相消，CPU 完整覆盖 8K 上下文零 `NaN`（1414-tok 长文档对齐 RTX 5070 真值达 **`cos = 0.99920`**）。
2. **动态长宽比 `res_256` 纯 OpenCV/NumPy 预处理（零 `torch`/`transformers`/`PIL`）**
   - 适配 MT-Photos 缩略图输入：按原图长宽比动态缩放至 `EMBEDDING_MAX_PIXELS=262144`（正方形 `512×512` → `256` 视觉 token，`min_pixels=4096`），绝不裁切成 `224×224`，保留截图文字、超市小票与长图细节。
   - 纯 NumPy BLAS 抗锯齿双三次缩放 + `tokenizers`（强制 NFC normalizer 对齐）：28 张图与 `transformers AutoProcessor` 端到端 512 维对齐达 **`cos_mean = 0.99982` / `cos_min = 0.99861`**，56 条文本查询逐位 **`cos = 1.0000000`**。
3. **`AUTO` 智能设备调度与双路 `2×24 核`（48C96T, 2 NUMA）深度优化**
   - **Intel GPU 优先防误选**：`EMBEDDING_DEVICE=AUTO` 自动检测 Intel GPU 并显式绑定 `AUTO:<intel_gpu>,CPU`（配合 `ENABLE_STARTUP_FALLBACK=False` 与分设备精度锁 `GPU: V=f16/B=f32, CPU: f32`），避开同机 NVIDIA 独显；启用 `OV_CACHE_DIR` OpenCL 缓存后全服务冷启动从 ~25.9s 降至 **`~6.2s`**。
   - **纯 CPU 零报错回落与双路 NUMA 内存瘦身**：
     - 纯 CPU 多流路径自动锁定 `Vision=f32 / Backbone=f32`（规避 OpenVINO 2026.5 CPU 插件多流 `NUM_STREAMS>=2` + `f16` 的 `All-NaN` 缺陷，同时 INT8_ASYM 权重仍充分利用 AVX-VNNI/VNNI 指令）；
     - `embed_tokens_bf16_u16.npy`（969 MB）原位 `uint16` 常驻按需位左移查表，立省 **~1 GB RAM**；
     - CPU 默认流数按 `min(numa_nodes * 4, max(2, cpu_count // 6))` 规划（双路 2×24 核默认 8 流），禁用 CPU `.blob` 缓存；
     - 超长文本（`seq_len > 512`）路由至独立长序列隔离通道，防止偶发长文档永久膨胀多流 scratch 内存；
     - RapidOCR（`<=8` worker）与 InsightFace（`<=6` worker）单 worker 线程控制在单 NUMA 内（`<=8`）。

---

## 仓库目录结构

```text
.
├── app/
│   ├── __init__.py                 # 版本信息 (3.0.0)
│   ├── config.py                   # 环境变量、日志、AVX-512 VNNI & NUMA 检测、运行时配置
│   ├── schemas.py                  # MT-Photos 与 OpenAI 兼容契约 Pydantic Schema
│   ├── image_io.py                 # 纯 OpenCV 图像解码与归一化（含 GIF 首帧与 16-bit 降阶）
│   ├── engine.py                   # 统一常驻引擎编排器（并行预热、并发准入、优雅停机）
│   ├── server.py                   # FastAPI 服务入口 (uvicorn app.server:app)
│   ├── wemm/
│   │   ├── preprocess.py           # 纯 OpenCV/NumPy 动态 res_256 预处理、3D M-RoPE 与官方模板
│   │   └── engine.py               # AUTO(Intel GPU/CPU) 异步多流池、长序列隔离与 right-padding 微批
│   ├── rapidocr/
│   │   └── engine.py               # RapidOCR 多实例常驻 OpenVINO CPU 池
│   └── insightface/
│       ├── align.py                # 本地 5 点 Umeyama 相似变换与 OpenCV 仿射对齐
│       └── engine.py               # InsightFace antelopev2 多 worker 常驻 ORT+OV EP 池
├── scripts/
│   └── prepare_wemm_embedding_2b_ov.py  # 从 HF 权重独立二次导出、NNCF INT8_ASYM 量化与门禁验收
├── tests/                          # pytest 单元测试、WeMM IR/精度校验与四模态并发回归
├── Dockerfile                      # 单容器构建文件 (Python 3.14 + Debian 13 + Intel OpenCL/L0)
├── docker-compose.example.yml      # 单容器部署示例（含纯 CPU 与可选 /dev/dri 透传说明）
├── pyproject.toml                  # uv 依赖与 ruff/pytest 配置
├── sources.list                    # Debian 13 清华源
├── sources.sid.list                # 构建期 Intel GPU runtime 源（装完即删）
└── intel-gpu-runtime.pref          # 构建期 APT pin 策略（装完即删）
```

---

## 快速部署（Docker）

### 1. 直接使用 Docker Compose（推荐）

参考 [docker-compose.example.yml](docker-compose.example.yml)：

```yaml
services:
  mt-photos-ai-openvino:
    image: molyleaf/mt-photos-ai-openvino:3.0.0
    container_name: mt-photos-ai-openvino
    init: true
    security_opt:
      - no-new-privileges:true
    ports:
      - "8060:8060"
    # 可选：宿主机具备 Intel 核显/独显时取消下方注释，EMBEDDING_DEVICE=AUTO 将自动启用 Intel GPU 加速
    # devices:
    #   - /dev/dri:/dev/dri
    # group_add:
    #   - "render"
    #   - "video"
    # volumes:
    #   # 启用 Intel GPU 时建议挂载 OpenCL 编译缓存卷（全四模态冷启动由 ~25.9s 降至 ~6.2s）
    #   - ./cache/openvino:/cache/openvino
    environment:
      API_AUTH_KEY: "mt_photos_ai_extra"
      TZ: "Asia/Shanghai"
      EMBEDDING_DEVICE: "AUTO"
      EMBEDDING_MIN_PIXELS: "4096"
      EMBEDDING_MAX_PIXELS: "262144"
      EMBEDDING_NUM_STREAMS: "auto"
      EMBEDDING_NUM_THREADS: "0"
      TEXT_CLIP_CONTEXT_LENGTH: "8192"
      OPENAI_EMBEDDING_MODEL_NAME: "wemm-embedding-2b"
      OPENAI_EMBEDDING_CONTEXT_LENGTH: "8192"
      OCR_NUM_WORKERS: "0"
      OCR_INTRA_OP_THREADS: "0"
      FACE_NUM_WORKERS: "0"
      FACE_INTRA_OP_THREADS: "0"
      PREPROCESS_WORKERS: "16"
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

> **MT-Photos 推荐阈值配置（官方 512 维 WeMM-Embedding-2B）**：
> - **以文搜图相似度阈值**：推荐 **`0.39 ~ 0.42`**（实测中文正样本中位数 `~0.52`、无关负样本 p95 `~0.33`、纯负查询最高误报 `<= 0.344`）
> - **相似照片去重阈值**：推荐 **`0.78 ~ 0.85`**（图-图无关负样本 p95 `~0.494`）
> - **重要**：从 v2.x（768 维 EmbeddingGemma 2）升级到 v3.0.0（512 维 WeMM-Embedding-2B）后，需在 MT-Photos 后台清空并重建以文搜图特征索引。

### OpenWebUI 接入配置（OpenAI 兼容 Embedding）

在 OpenWebUI 管理后台 **Settings → Documents（文档）** 中配置：

- **Embedding Model Engine**：`OpenAI`
- **OpenAI API Base URL**：`http://<host>:8060/v1`
- **OpenAI API Key**：与容器环境变量 `API_AUTH_KEY` 相同（通过标准 `Authorization: Bearer <API_AUTH_KEY>` 鉴权）
- **Embedding Model**：`wemm-embedding-2b`（默认官方 512 维；如需更低维度可在客户端设置 `dimensions` 为 `256` / `128` / `64`）

### 2. 从源码本地构建镜像

1. 准备模型文件：
   - **WeMM-Embedding-2B 512d MRL INT8_ASYM OpenVINO IR**（使用含 `torch`/`transformers`/`nncf`/`openvino` 的隔离构建环境，从 HuggingFace 原始权重执行独立二次导出与门禁验收，落盘至 `models/wemm-embedding-2b/ov/`，约 2.6 GiB）：
     ```bash
     uv --directory experiments/wemm-embedding-2b-ov run --no-config --frozen python \
         ../../scripts/prepare_wemm_embedding_2b_ov.py --work-dir /tmp/wemm_build --runs 2
     ```
   - **InsightFace `antelopev2`**：将 `scrfd_10g_bnkps.onnx` 与 `glintr100.onnx` 放置到 `models/insightface/models/antelopev2/`。
   - **RapidOCR**：构建镜像时已自动内置 PP-OCR Det/Cls/Rec ONNX 模型，支持完全离线启动。

2. 构建镜像（最终 `linux/amd64` 镜像体量约 Disk `7.61 GB` / Content `3.10 GB`）：
   ```bash
   DOCKER_BUILDKIT=1 docker build -t molyleaf/mt-photos-ai-openvino:3.0.0 .
   ```

---

## 环境变量说明

| 变量名 | 默认值 | 说明 |
|---|---|---|
| `API_AUTH_KEY` | `mt_photos_ai_extra` | 统一鉴权密钥（MT-Photos 使用 `api-key`，OpenAI 端点支持 `Authorization: Bearer <key>` 及 `api-key`）；设为 `no-key` 或空字符串关闭鉴权 |
| `PORT` | `8060` | 服务监听端口 |
| `LOG_LEVEL` | `WARNING` | 日志级别（`DEBUG` / `INFO` / `WARNING` / `ERROR`） |
| `EMBEDDING_DEVICE` | `AUTO` | WeMM 推理设备：`AUTO` 自动优先调用 Intel GPU（`AUTO:<intel_gpu>,CPU`），无 Intel GPU 时无缝回落 `CPU`；也可手动指定 `CPU`、`GPU.0` 等 |
| `EMBEDDING_VISION_DEVICE` | 空（跟随 `EMBEDDING_DEVICE`） | 可选单独指定 Vision Encoder 推理设备 |
| `EMBEDDING_BACKBONE_DEVICE` | 空（跟随 `EMBEDDING_DEVICE`） | 可选单独指定 Backbone 推理设备 |
| `EMBEDDING_MIN_PIXELS` | `4096` | 动态长宽比图像最小像素下限 |
| `EMBEDDING_MAX_PIXELS` | `262144` | 动态长宽比图像最大像素上限（`res_256`：正方形 `512×512` = 256 视觉 token；可设为 `147456` 切至 `res_144` 提速） |
| `EMBEDDING_NUM_STREAMS` | `auto`（`0`） | OpenVINO CPU 并发流数；`auto`/`0` 按 `min(numa_nodes * 4, max(2, cpu_count // 6))` 规划（双路 2×24 核默认 8 流；设为 `1` 切至单请求极致低延迟） |
| `EMBEDDING_NUM_THREADS` | `0`（自动全核） | OpenVINO Embedding CPU 总线程数；`0` 自动解锁全部可用核心（兼容 Docker `--cpus` cgroup 配额） |
| `TEXT_CLIP_PROMPT_PREFIX` | `""`（空） | `/clip/txt` 可选查询前缀（WeMM 官方默认裸 user 文本，无需额外前缀） |
| `TEXT_CLIP_CONTEXT_LENGTH` | `8192` | `/clip/txt` 最大输入 token 长度（支持 `max` 或显式调高；Intel iGPU 单次最长建议 `<=4096`） |
| `TEXT_BATCH_MAX_SIZE` | `16` | 短文本连续动态微批最大批大小（right-padding） |
| `TEXT_BATCH_MAX_TOKENS` | `8192` | 文本微批最大填充 token 预算（`>512` token 长文本自动走独立隔离通道） |
| `TEXT_BATCH_WAIT_MS` | `2` | 满载时短文本微批聚合等待窗口（毫秒；空闲流可用时 0ms 即时发射） |
| `OPENAI_EMBEDDING_MODEL_NAME` | `wemm-embedding-2b` | OpenAI 兼容接口对外暴露的模型 ID |
| `OPENAI_EMBEDDING_CONTEXT_LENGTH` | `8192` | OpenAI `/v1/embeddings` 最大输入 token 长度（CPU 完整覆盖 8K；Intel iGPU 单次建议 `<=4096`） |
| `OPENAI_EMBEDDING_PROMPT_PREFIX` | `""`（空） | OpenAI `/v1/embeddings` 可选默认文本前缀 |
| `OCR_NUM_WORKERS` | `0`（自适应 `2..8`） | RapidOCR 常驻并行实例数；`0` 按核数自适应 |
| `OCR_INTRA_OP_THREADS` | `0`（单 NUMA `<=8`） | 每个 RapidOCR worker 的 OpenVINO CPU 线程数 |
| `FACE_NUM_WORKERS` | `0`（自适应 `2..6`） | InsightFace 常驻并行 worker 数；`0` 按核数自适应 |
| `FACE_INTRA_OP_THREADS` | `0`（单 NUMA `<=8`） | 每个 InsightFace worker 的 OpenVINO CPU 线程数 |
| `PREPROCESS_WORKERS` | `min(16, cpu_count)` | 图像解码与动态 `res_256` 预处理线程池大小（范围 `2..16`） |
| `MAX_CONCURRENT_REQUESTS` | `64` | 全局异步并发准入上限 |
| `PREWARM_MODELS` | `true` | 启动时并行加载并预热全部模型 |
| `MODEL_PATH` | `/models` | 模型根目录 |
| `WEMM_MODEL_DIR` | `/models/wemm-embedding-2b/ov` | WeMM-Embedding-2B OpenVINO IR 目录 |
| `OV_CACHE_DIR` | `/cache/openvino` | OpenVINO 磁盘缓存目录（仅在 Intel GPU 路径与 InsightFace 上启用，纯 CPU WeMM 自动禁用） |

---

## API 接口契约

所有业务端点（除 `GET /` 外）均校验请求头 `api-key`：

| 端点 | 方法 | 请求格式 | 成功响应 Schema |
|---|---|---|---|
| `/` | `GET` | — | HTML 状态页 |
| `/check` | `POST` | — | `{"result":"pass","title":"mt-photos-ai服务","help":"..."}` |
| `/restart` `/restart_v2` `/restartV2` `/restartv2` | `POST` | — | `{"result":"pass"}`（常驻模式执行轻量 GC，不卸载热模型） |
| `/clip/txt` | `POST` | JSON `{"text": "..."}` | `{"result": ["<16位小数>" × 512]}`（官方 512 维 MRL L2 归一化） |
| `/clip/img` | `POST` | `multipart/form-data` (`file`) | `{"result": ["<16位小数>" × 512]}`（官方 512 维 MRL L2 归一化） |
| `/ocr` | `POST` | `multipart/form-data` (`file`) | `{"result": {"texts":[...],"scores":[...],"boxes":[{"x","y","width","height"}]}}` |
| `/represent` | `POST` | `multipart/form-data` (`file`) | `{"detector_backend":"insightface","recognition_model":"antelopev2","result":[{"embedding":[512],"facial_area":{"x","y","w","h"},"face_confidence":...}]}` |
| `/v1/models`（别名 `/models`） | `GET` | Header `Authorization: Bearer <key>` | `{"object":"list","data":[{"id":"wemm-embedding-2b","object":"model","created":...,"owned_by":"tencent"}]}` |
| `/v1/models/{model_id}` | `GET` | Header `Authorization: Bearer <key>` | 单个 `model` 对象（不存在返回标准 OpenAI 404 错误） |
| `/v1/embeddings`（别名 `/embeddings`） | `POST` | JSON `{"model":"wemm-embedding-2b","input":...,"encoding_format":"float"\|"base64","dimensions":1..512}` | 标准 OpenAI `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[...]}],"model":"wemm-embedding-2b","usage":{"prompt_tokens":N,"total_tokens":N}}` |

---

## 实测精度与性能参考（v3.0.0 全栈与 Docker 容器实测）

测试平台：`Intel Core Ultra 7 270K Plus` + `Intel Graphics (GPU.0)`（以及同机 Docker Desktop WSL2 `linux/amd64` 实跑 `molyleaf/mt-photos-ai-openvino:3.0.0` 容器），全量 28 图（`res_256` 动态长宽比，纯 OpenCV/NumPy 预处理）+ 56 查询 + 12 中文 RAG 文档（含 1414 tok 长文）+ 5 条纯负查询，OpenVINO 2026.5：

| 指标 | 宿主机 `CPU` (`V=f32, B=f32`) | 宿主机 `AUTO` (`GPU.0`, `V=f16, B=f32`) | Docker `3.0.0` 容器 (`AUTO -> CPU`, 24T/4 流) |
|---|---|---|---|
| 实际执行设备 | `CPU`（4 流） | `GPU.0`（Intel iGPU） | Linux 容器 `CPU`（4 流，`HEALTHCHECK: healthy`） |
| 全四模态冷启动 + 预热 | **9.25 s** | 首次 25.85 s / 二次 `CACHE_DIR` **6.21 s** | **8.96 s** |
| 28 图 512d 对齐 RTX 5070 真值 | `cos_mean=0.99688` / `cos_min=0.99208` | `cos_mean=0.99525` / `cos_min=0.98648` | `cos_mean=0.99679` / `cos_min=0.99172` |
| 56 文本查询 512d 对齐真值 | `cos_min=0.99941` | `cos_min=0.99960` | `cos_min=0.99943` |
| `bs=4` 变长 right-padding 一致性 | `cos_min=1.00000` | `cos_min=1.00000` | `cos_min=1.00000` |
| `4936 tok` 超长文档推理 | 0 `NaN` | （建议 `<=4096 tok`） | `12.98 s`（0 `NaN`） |
| Base14 中文短词 Top-1 / Margin / AUC | **14/14** / `+0.1778` / `0.9662` | **14/14** / `+0.1789` / `0.9698` | **14/14** / `+0.1778` / `0.9674` |
| Full28 中文短词 Top-1 / Top-3 / AUC | **23/25** / `24/25` / `0.9740` | **23/25** / `24/25` / `0.9750` | **23/25** / `24/25` / `0.9749` |
| 5 条纯负查询全库最高误报 | **0.3402** | **0.3435** | **0.3419** |
| 图-图无关负样本 `p95` | **0.494** | **0.494** | **0.4944** |
| 中文 RAG 13 题（无前缀） | **13/13**（`"汽车"` `0.3916` > `"chat"` `0.1519`） | **13/13**（`"汽车"` `0.3889` > `"chat"` `0.1519`） | **13/13**（`"汽车"` `0.3904` > `"chat"` `0.1503`） |
| `/clip/txt` ×32 并发吞吐 | **50.35 req/s** | **55.67 req/s** | **48.99 req/s** |
| `/clip/img` ×14 并发吞吐（`res_256`） | **2.68 img/s** | **2.25 img/s** | **2.39 img/s** |
| 四模态 30 并发混跑（16 文 + 6 图 + 4 OCR + 4 人脸） | **3.66 s**（0 错误 / 0 `NaN`） | **3.14 s**（0 错误 / 0 `NaN`） | **5.42 s**（0 错误 / 0 `NaN`） |

---

## 本地开发与测试

```bash
# 代码静态检查
uv run --no-config --frozen ruff check app scripts tests

# 运行全量单元测试、WeMM 512d IR 校验与四模态并发回归
uv run --no-config --frozen pytest -v

# 本地启动服务（注意使用包路径 app.server:app）
uv run --no-config --frozen uvicorn app.server:app --host 0.0.0.0 --port 8060
```

## License

[LICENSE](LICENSE)
