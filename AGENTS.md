# AGENTS / agents.md — 本仓库 AI/Agent Python(OpenVINO) 改动规范（简体中文）

> 你是任何形式的 AI/Agent（Copilot、Cursor、LLM Agent、自动重构工具等）。只要你在本仓库写/改 Python 或部署相关文件，就必须遵守本文。
>
> 严禁做这些事：**改接口语义、不按要求替换推理后端、非兼容性需求改 QA-CLIP 子库、线程/进程过度并发导致抖动、模型重复驻留导致内存暴涨、文档与依赖不一致**。
>
> 目标：产出 **行为稳定、响应兼容、资源可控、可回归验证** 的改动，而不是“看起来很优化”的改动。
>
> 默认不执行联网重装依赖验证，本地验证优先复用已同步的 `.venv`（`uv run --no-config --no-sync`）。

---

## 1. 仓库事实与目录结构（先对齐背景）

- 语言与运行时：**Python 3.14**（兼容 `>=3.13,<3.15`；目标平台：Windows Server + Debian 13 容器；全仓统一由根目录 `pyproject.toml` + `.python-version` + `uv.lock` 管理主服务、`text-clip`、`image-clip`、`convert` 与 `dev` 全部依赖组，不再保留过时的 `requirements.txt` / `requirement.txt`）。
- Debian 容器镜像源基线：APT 使用 `https://mirrors.tuna.tsinghua.edu.cn/debian/`，PyPI 使用 `https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple`。
- 硬件基线：Intel i7-11800H（AVX512 VNNI + Xe 核显，共享内存架构）。
- 主服务入口：`app/server.py`（当前仓库中等效于历史 `server_openvino.py` 的实现入口）。
- 主服务辅助模块：`app/bootstrap.py`（日志与启动配置）、`app/image_io.py`（上传图像解码/归一化）、`app/text_clip_proxy.py`（`/clip/txt` 代理转发）、`app/non_text_process.py`（`/app` 非文本模型统一子进程管理）；运行时配置聚合位于 `app/models/runtime_settings.py`。
- Text-CLIP 独立服务入口：`text-clip/app/server.py`（依赖由根 `pyproject.toml` 的 `text-clip` 组管理）。
- Windows 本地 CUDA Image-CLIP 并行子项目命令行入口：`image-clip/starter.py`；服务实现入口：`image-clip/app/server.py`（依赖由根 `pyproject.toml` 的 `image-clip` 组管理）。
- 模型编排：主服务使用 `app/models/`（入口 `app/models/runtime.py`，按 `clip_image.py`、`rapidocr_lib.py`、`insightface.py` 拆分）；独立 Text-CLIP 服务代码位于 `text-clip/app/models/`。
- 模型转换：`scripts/convert.py`（QA-CLIP -> OpenVINO IR）。
- 模型目录：`models/qa-clip/huggingface`、`models/qa-clip/openvino`、`models/qa-clip/openvino_fp32`、`models/insightface/models`。
- Text-CLIP tokenizer 资源：`text-clip/app/models/QA-CLIP/clip`（保留 `bert_tokenizer.py` 与 `vocab.txt`）。
- 参考文件（对齐端点用）：`example/`。

---

## 2. QA-CLIP tokenizer 资源边界（硬约束）

1. `text-clip/app/models/QA-CLIP/clip` 当前仅承载 Text-CLIP 所需 tokenizer 与词表资源。
2. 允许改动仅限：
  - 兼容性修复（Python/OpenVINO/依赖版本适配）
  - 只优化性能且不改变 tokenizer 语义的改动
3. Text-CLIP 若仍引用 QA-CLIP tokenizer 资源，必须从 `text-clip/app/models/QA-CLIP/clip` 引用；禁止继续依赖历史 `/app/clip` 路径。
4. 若确需改动这些资源，必须在提交说明里写清楚：
  - 改动类型（兼容性 or 性能）
  - 不改语义的证据（分词规则/词表/输出维度基线）

---

## 3. 模型与后端基线（硬约束）

### 3.1 QA-CLIP（图文向量）

- 模型固定为：`TencentARC/QA-CLIP-ViT-L-14`。
- 向量维度固定：`768`。
- `image-clip/app` 作为并行本地开发子项目时，可独立使用 `PyTorch + CUDA` 提供 `/clip/img`；但它不改变主服务 `/clip/img` 的 OpenVINO 基线、接口语义和部署方式。
- 主服务 `/clip/img` 推理目标设备：`GPU`（Intel Xe 核显），优先减少 Host<->Device 数据搬运。
- 主服务 `/clip/img` 的 OpenVINO 侧优先启用 Remote Tensor API 相关互操作能力（零拷贝/少拷贝优先）。
- Text-CLIP 必须拆到独立容器，代码位于 `text-clip/app`；主容器**不得**再保留本地 Text-CLIP 模型实例或文本 tokenizer 运行链，主服务如需暴露 `/clip/txt` 只能做纯 HTTP 代理转发。
- 独立 Text-CLIP 容器固定使用 OpenVINO `CPU`；**禁止**为它保留 GPU Remote Context、`/dev/dri` 依赖或 Intel GPU runtime 裁剪以外的冗余包。
- 主服务如提供 `/clip/txt`，必须把请求体按原样转发到 `TEXT_CLIP_SERVER_URL` 指向的独立 Text-CLIP 服务；主服务不得重新解析/重组 Text-CLIP 业务字段。该代理链路不得进入主容器非文本模型池竞争，也不得触发本地文本模型加载。
- 当 `CLIP_INFERENCE_DEVICE=AUTO` 时，必须强制初始化 GPU Remote Context；初始化失败必须直接报错，禁止 silent fallback。
- 当 `CLIP_INFERENCE_DEVICE` 显式包含 `GPU`（如 `GPU`、`AUTO:GPU,CPU`）时，也必须显式完成 GPU Remote Context 初始化；失败直接报错，禁止静默继续。
- `/clip/img` 必须支持 **标准预处理后的受控批处理**：单张请求先完成缩放、中心裁剪与 PPP 归一化，再按 `CLIP_IMAGE_BATCH` 聚合成批；批处理不得改变单请求输入输出语义。
- 当前服务上传读图链不再依赖 `ffmpeg/QSV`；Debian/Linux 容器部署与验收仍以 `/dev/dri` GPU 节点和 OpenVINO/OpenCL 可见性为准，不能把仅有 `/dev/dxg` 视作当前镜像的等价前提。
- `/clip/img` 视觉链路必须直接消费 `numpy BGR`，禁止 `BGR -> RGB -> PIL` 的多余拷贝链。
- CLIP 视觉预处理（`resize + 通道转换 + 归一化 + layout`）必须走 OpenVINO PrePostProcessing (PPP) API，禁止回退到手工 `numpy` 链。
- CLIP 视觉归一化必须先把 `uint8` 像素按 `255` 缩放到 `[0,1]`，再执行 CLIP `mean/std`；禁止直接对 `0-255` 空间套用 CLIP 归一化参数。
- 当视觉模型输入为动态 shape 时，PPP 的 `resize` 目标尺寸必须显式固定到模型期望分辨率（当前基线 `224x224`），禁止依赖隐式推断导致运行时构图失败。

### 3.2 QA-CLIP 转换（Hugging Face -> OpenVINO IR）

- 必须从 Hugging Face 拉取后再转换为 IR，不允许提交来源不明的权重。
- 转换过程必须避免“双份内存常驻”：
  - 禁止在同一阶段同时常驻完整 PyTorch 模型副本 + 完整 OpenVINO 中间副本。
  - 视觉分支与文本分支按顺序转换，转换后及时释放前一阶段对象并 `gc.collect()`。
- 本地 `models/qa-clip/huggingface` 与 `cache/huggingface` 默认都应被复用；只有本地 snapshot 和 cache 都缺失，或显式设置强制刷新环境变量时，才允许重新从 Hugging Face 拉取原始 FP32 模型。
- 转换链路固定为顺序导出视觉分支与文本分支到两套 OpenVINO IR：主线 `models/qa-clip/openvino/*_fp16` 使用 OpenVINO 原生 `compress_to_fp16=True`，对照组 `models/qa-clip/openvino_fp32/*_fp32` 保持 `compress_to_fp16=False`；禁止引入 NNCF、AWQ、AccuracyAwareQuantization、INT8/INT4 量化或任何手工改图/私有后处理。
- 保存主线 IR 时必须显式使用 `ov.save_model(..., compress_to_fp16=True)`；保存 FP32 对照组 IR 时必须显式使用 `ov.save_model(..., compress_to_fp16=False)`。
- OpenVINO IR 文件基线固定为：
  - 主线：`models/qa-clip/openvino/openvino_image_fp16.xml` 与 `models/qa-clip/openvino/openvino_text_fp16.xml`
  - 对照组：`models/qa-clip/openvino_fp32/openvino_image_fp32.xml` 与 `models/qa-clip/openvino_fp32/openvino_text_fp32.xml`
- 仓库不再保留独立 `scripts/convert_fp16.py`；主线 FP16 与 FP32 对照组都必须由 `scripts/convert.py` 一次导出完成。
- `scripts/indicate_precision_impact.py` 只用于比较 FP32 对照组与主线 FP16 IR 的 embedding 保真度、结构差异、低比特常量检查和文件体积变化，不得把它当作服务上线前自动改写模型的链路。

### 3.3 RapidOCR

- 依赖基线：`rapidocr>=3.10.1`（当前锁定 `3.10.1`）。
- 禁止使用：`rapidocr-openvino`。
- 禁止对 RapidOCR 模型做量化或结构改写。
- 必须使用 RapidOCR 内置后端选择能力，指定 **OpenVINO** 后端；初始化时只允许覆盖 `Det/Cls/Rec.engine_type=openvino`，其余配置全部保持上游默认值。
- RapidOCR 默认模型、字典和样例资源都应走上游内置 URL；镜像构建时不再内置 `models/rapidocr`，首次 OCR 懒加载时按上游默认规则自动检查并下载。
- 每次初始化 RapidOCR 时，都必须依赖其原生“检查文件是否有效，不存在则自动下载”的逻辑；不要再维护仓库内本地模型强校验失败即中止、手工拼装下载 URL、或 shadow config 覆盖层。
- RapidOCR 与 OpenVINO 的衔接必须直接走库原生实现；严禁 monkey patch 第三方类/模块，也禁止继续替换 `text_det/text_cls/text_rec.session` 或自定义 stage session 包装。
- OCR 运行链必须直接委托 `RapidOCR.__call__` / 库内 `run_ocr_steps`，不要再维护仓库内自定义 det/cls/rec 预处理、批调度和输出拼装分支。
- OCR 并发控制应优先保持实现简单且有界；不要再为 RapidOCR 维护 stage 级 session 包装、多实例池参数映射或自定义 OpenVINO 配置分发层。
- OCR 输入预处理必须基于 OpenCV BGR `numpy`（零拷贝优先）：连续 `uint8` 缓冲区直接透传，禁止引入 `PIL` 中转链。
- OCR 执行超时允许通过 `OCR_EXEC_TIMEOUT` 单独覆盖；默认不得低于 `30s`，且异步路径中模型加载/切换等待不得挤占 OCR 纯执行超时窗口。
- OCR 必须提供应用层有界准入；执行超时后必须先触发协作取消，再等待已受理任务退场，禁止把超时任务脱离调用方继续在后台无界堆积。
- 默认禁止在启动后自动拉起 RapidOCR；OCR 只允许在首次 `/ocr` 请求时进入内存。
- 如显式设置 `OCR_PREWARM_ENABLED=true`，只允许做一次性后台预热并在完成后立即释放 OCR 模型；预热线程不得在 `/restart` 或释放后把 OCR 再次拉回内存。
- 默认应在连续 `60s` 未收到业务请求时自动释放主容器内的 Vision-CLIP / OCR / InsightFace；独立 Text-CLIP 容器不参与这一路径。允许通过 `NON_TEXT_IDLE_RELEASE_SECONDS` 覆盖，`<=0` 表示关闭该兜底释放。
- `/app` 内的 Vision-CLIP / OCR / InsightFace 必须统一放进单个非文本子进程中管理；任何显式释放路径（`/restart`、`/restart_v2`、`/restartV2`、`/restartv2`、idle release、执行超时、模型族切换、shutdown）都必须以结束该子进程收口，依靠子进程退出清空匿名内存，而不是再在父进程保留“残余匿名内存阈值硬重启”兜底。
- 主容器在完成非文本模型释放后，必须同步回收非文本批队列线程以及 OCR/InsightFace 相关应用层执行器；如当前不再持有 Vision-CLIP / InsightFace 的 OpenVINO consumer，还必须同步丢弃共享 `ov.Core` 与 CLIP GPU Remote Context，并做一次 best-effort native heap trim（Linux `malloc_trim(0)` / Windows `EmptyWorkingSet`）以尽量把空闲页归还给 OS。Linux 部署下还必须对非文本模型文件与 OpenVINO cache 做 best-effort 文件页缓存回收，降低 cgroup/file cache 残留导致的“模型已释放但容器内存不降”现象；后续再次加载 OpenVINO 路径时必须显式重建 runtime，并重新执行 GPU Remote Context 校验，禁止复用“只断模型引用但 runtime 常驻”的假释放状态。
- 主容器在非文本子进程退出后，必须输出一条进程/cgroup 内存拆分日志，至少覆盖 `VmRSS/RssAnon/RssFile/RssShmem` 与 `cgroup_anon/cgroup_file/cgroup_shmem`；若 Linux 下文件页缓存回收已执行，也应保留对应日志，便于区分匿名内存、文件页缓存和 shared memory 残留。

### 3.4 InsightFace

- 固定为 **ONNX Runtime + 插件式 OpenVINO Execution Provider**（`onnxruntime>=1.32.0` + `onnxruntime-ep-openvino>=1.9.0`；通过 `register_execution_provider_library` 与 `SessionOptions.add_provider_for_devices` 显式绑定目标 OpenVINO 设备；同时保留对旧版内置 `onnxruntime-openvino` 的兼容路径）。
- 识别模型固定为 `antelopev2`；禁止切回 `buffalo_l`。
- InsightFace 依赖基线升级至 `insightface>=2.2`（纯 Python wheel，已将 `albumentations`/`cython`/`matplotlib` 移出基础依赖）；初始化 `FaceAnalysis` 时必须显式传入 `static_shape_sessions=False`，避免 `SCRFD` 派生新分辨率 session 时丢失已绑定的插件式 OpenVINO EP 或额外常驻一份检测 session。
- InsightFace OpenVINO EP 的 `device_type` 基线为 `AUTO`；禁止继续把 `GPU_FP16` / `CPU_FP32` 直接透传给运行时；当 `AUTO` 且 GPU 可见时，运行时必须显式收敛到 `GPU`（插件 EP 绑定具体 `GPU` 设备节点，避免 `OpenVINOExecutionProvider.AUTO` 跨多设备不稳），并在日志里输出 `configured_device/runtime_device/bound_ov_devices/preprocess_device/provider_runtime`。
- 不允许 silent fallback 到 CPUExecutionProvider；OpenVINO EP 不可用或请求设备不存在时必须直接报错。
- InsightFace OpenVINO EP 默认应显式传入 `cache_dir=<PROJECT_ROOT>/cache/openvino`，并通过插件 EP 的 `load_config`（`{"GPU": {"PLUGIN_THROTTLE": "0"}}`）默认关闭 OpenCL throttling 作为吞吐优先基线；需要保守模式时再通过 `INSIGHTFACE_OV_ENABLE_OPENCL_THROTTLING=true` 覆盖。
- InsightFace ORT session 必须采用低残留内存基线：默认关闭 `enable_cpu_mem_arena`、关闭 `enable_mem_pattern`，并固定单 lane session `inter_op/intra_op` 线程数为 `1`；目标优先级是 `/represent` unload 后匿名内存可回收，而不是极限吞吐。
- 必须固定到新版 `FaceAnalysis(name=..., root=..., allowed_modules=..., providers=..., provider_options=..., sess_options=..., static_shape_sessions=False)` 初始化路径；禁止 compat dataclass、构造参数重试、source fallback、`set_providers` 后置修正。
- InsightFace 运行时模型目录固定为 `<MODEL_PATH>/insightface/_runtime_models/models/antelopev2`；禁止再维护额外的兼容目录、双 root 或 source/runtime 回退。
- InsightFace 必须支持 `INSIGHTFACE_OV_DEVICE=GPU|CPU|AUTO` 三种显式推理模式；无论推理设备取值为何，除 ORT OpenVINO EP 推理外，其余路径都应尽量委托 `insightface` 原生 CPU 实现：检测走 `det_model.detect`，识别特征提取走 `rec_model.get_feat`，且 OpenVINOExecutionProvider 必须保持首位 provider。
- `/represent` 当前固定为**单个 detector/recognition lane**；检测保持单请求原生路径，允许扩的是按请求分组的人脸对齐与 recognition 入批前的 CPU 预处理并行度，禁止把 ORT/OpenVINO detection/recognition backend 直接扩成多 lane。
- `/represent` 应用层准入与聚合上限当前固定收敛为 `4`；若共享图片总名额更小，则继续受共享名额池截断。
- InsightFace 预处理执行器当前固定收敛为 `4` 个 worker 上限，并继续复用原生 detector/recognition CPU 预处理 + 本地 OpenCV 对齐路径；禁止再暴露与单 lane 事实不一致的 `INSIGHTFACE_MAX_WORKERS`、`INSIGHTFACE_MAX_CONCURRENT_REQUESTS`、`INSIGHTFACE_BATCH_SIZE` 一类环境变量。
- 同一张输入图的对齐阶段必须复用单次准备后的连续 `numpy BGR` 源图对象，禁止重复拷贝链。
- InsightFace 五点对齐仿射矩阵必须由仓库内本地实现生成，禁止继续依赖 `insightface.utils.face_align.estimate_norm` 内部已弃用的 `SimilarityTransform.estimate` 路径。
- 当 `antelopev2/glintr100.onnx` 输出元数据仍声明静态 `{1,512}` 时，运行时必须在受控 runtime root 中把识别输出 batch 维修正为动态后再初始化 ORT session；禁止通过退回逐张识别来规避 `VerifyOutputSizes` warning。
- `scrfd_10g_bnkps.onnx` 当前保持原生 detector 路径，只复制到受控 runtime root，不再维护 detector 动态 batch 元数据补丁或仓库内 batched detector head 解包逻辑。
- FaceAnalysis 用于模型发现、provider 管理、session 生命周期以及原生 detect/recognition 调度；仓库内仅保留服务级队列/准入/结果转换与本地对齐矩阵实现，严禁 monkey patch `insightface` 模块或模型实例方法。
- `/represent` 必须提供应用层有界准入、单 lane OpenVINO EP 执行 worker、有限预处理 worker 与专用有界批队列；允许跨请求聚合 recognition batch 并平滑调度检测，但不得改变单请求响应语义、字段和错误处理规则。

---

## 4. API 语义契约（以 `app/server.py` 为准）

> 任何重构都不能破坏以下端点语义和响应处理规则。

### 4.1 全局行为

- API Key 校验：
  - Header 名：`api-key`
  - `API_AUTH_KEY` 为空或 `"no-key"` 时跳过鉴权
  - 鉴权失败：HTTP 401，`detail="Invalid API key"`
  - 鉴权范围：除 `GET /` 外的所有业务端点
- 生命周期：
- 启动时初始化主服务 `NonTextProcessManager`
  - 关闭时释放全部非文本模型与子进程
- 服务日志必须在 `uvicorn server:app` 与 `python server.py` 两种启动路径下都稳定输出到控制台；Windows 直跑时可额外写入 `<PROJECT_ROOT>/server.log`，但不能替代控制台输出。
- `LOG_LEVEL` 必须同时作用于 `mt_photos_ai.*`、`uvicorn.*` 与当前接入的第三方运行日志；若手动执行 `uvicorn server:app`，其最早期 bootstrap 日志仍需通过 CLI `--log-level` 对齐。
- 服务必须固定为**单进程**；禁止继续暴露 `WEB_CONCURRENCY` 一类 worker 配置项，也禁止让第二个服务进程在同一工作目录下成功启动。
- 主容器不得常驻 Text-CLIP 模型；Vision-CLIP / OCR / InsightFace 按需懒加载，并采用“单活非文本模型族”切换：切换到新模型族前，必须等待当前模型族任务退场并同步释放旧族模型。独立 Text-CLIP 容器常驻其自身模型即可；主服务 `/clip/txt` 若存在，只能转发到独立容器。
- 模型实例为空时：相关推理端点返回 HTTP 503（`"模型实例尚未初始化"`）。

### 4.2 图像读取辅助逻辑（`read_image_from_upload`）

- GIF：读取第一帧并转 BGR。
- GIF 解码优先使用 OpenCV 动画解码接口（`cv2.imdecodeanimation`，必要时回退 `cv2.imdecodemulti` / `cv2.imdecode`）读取首帧；禁止重新引入 `PIL` 中转链。
- 非 GIF：统一使用 `cv2.imdecode(..., IMREAD_UNCHANGED)`；禁止重新引入 `ffmpeg/ffprobe` 子进程解码链。
- 16-bit 图像：降为 8-bit。
- 宽高任一超过 `10000`：返回错误 `"height or width out of range"`。
- 统一输出 3 通道 BGR。
- 失败时返回 `(None, msg)`，而不是抛 HTTP 异常。

### 4.3 端点逐条契约

1. `GET /`
- 返回 HTML 状态页（服务运行信息）。

2. `POST /check`
- 响应模型：`CheckResponse`
- 返回字段：`result/title/help`
- `result` 固定 `"pass"`。

3. `POST /restart`
- 语义：同步等待当前非文本任务退场并释放 Vision-CLIP / OCR / InsightFace（不重启进程）。
- 成功返回：`{"result":"pass"}`。

4. `POST /restart_v2`
- 语义：与 `/restart` 完全一致，同步等待当前非文本任务退场并释放 Vision-CLIP / OCR / InsightFace（不重启进程）。
- 成功返回：`{"result":"pass"}`。
- 兼容别名：`POST /restartV2`、`POST /restartv2`，语义与 `/restart_v2` 完全一致，仅用于兼容现有客户端。

5. `POST /clip/txt`
- 入参：透传独立 Text-CLIP 服务原始请求体（当前示例为 `{"text": <字符串>}`）。
- 语义：主服务同步鉴权后，把请求体和 `Content-Type` 原样转发到 `TEXT_CLIP_SERVER_URL` 指向的独立 Text-CLIP 服务。
- 成功：透传独立 Text-CLIP 服务的成功响应（当前为 `{"result":[<16位小数字符串>...]}`）。
- 异常：`{"result":[],"msg":<异常文本>}`

6. `POST /ocr`
- 入参：`file`。
- 读图失败：`{"result":[],"msg":<错误信息>}`
- 成功：`{"result":<OCRResult>}`（成功时不返回 `msg`）
- 运行异常：`{"result":[],"msg":<异常文本>}`

7. `POST /clip/img`
- 入参：`file`。
- 读图失败：`{"result":[],"msg":<错误信息>}`
- 成功：`{"result":[<16位小数字符串>...]}`（成功时不返回 `msg`）
- 异常：`{"result":[],"msg":<异常文本>}`

8. `POST /represent`
- 入参：`file`。
- 读图失败：`{"result":[],"msg":<错误信息>}`
- 成功：
  - `{"detector_backend":"insightface","recognition_model":MODEL_NAME,"result":[...]}`
- 若异常包含 `set enforce_detection` 或 `Face could not be detected`：
  - 返回 `{"result":[]}`（无 `msg`）
- 其他异常：
  - 返回 `{"result":[],"msg":<异常文本>}`

---

## 5. 模型加载/卸载与调度策略（硬约束）

1. Text-CLIP 必须作为独立容器服务常驻内存，固定走 CPU；主容器不得再持有本地 Text-CLIP 模型实例，且 Text-CLIP 模型在进程存活期间不得主动释放或空闲卸载；主服务如暴露 `/clip/txt`，只能走远程代理。
2. `/clip/img` 使用独立批队列；单张请求先完成标准预处理与 PPP 归一化，再按 `CLIP_IMAGE_BATCH` 受控聚合。
3. `/clip/img` 批队列实现必须基于 `asyncio.Queue`，禁止继续回到 `Condition + deque + 轮询` 的手写实现。
4. 非文本模型族必须采用“单活租约”切换：同一时刻只允许一个活跃的 Vision-CLIP / OCR / InsightFace 模型族常驻；切换前必须等待旧族已受理任务完全退场并同步卸载旧族模型。
5. 非文本模型族切换状态机必须显式建模，当前基线为 `transitions`；禁止再回到多布尔位 + 条件变量拼接出的隐式状态机。状态机事件必须由 `transitions` 绑定或由显式包装器触发，禁止在 model 上预先定义同名 `NotImplementedError` 占位方法覆盖 trigger 入口。
6. RapidOCR 必须拆成检测 / 分类 / 识别三个独立异步阶段；这些阶段是 OCR 模型族内部并行，不得绕开第 4 条把 OCR 与其他非文本模型族并行常驻。
7. InsightFace 使用独立执行路径；但其准入必须遵守第 4 条，不得在 Vision-CLIP 或 OCR 仍持有活跃租约时并行常驻。
8. 非文本超时必须拆分为“排队超时”和“执行超时”；禁止继续用单个 `INFERENCE_TASK_TIMEOUT` 同时覆盖全部阶段。
9. `/represent` 必须通过专用有界批队列平滑跨请求调度，并在 InsightFace 模型族内部聚合识别批；不得绕开第 4 条让多个非文本模型族并行常驻。
10. 非文本空闲释放计时只允许由 `/clip/img`、`/ocr`、`/represent` 刷新；`/check`、`/restart`、`/restart_v2`、`/restartV2`、`/restartv2`、`/clip/txt` 代理调用都不得阻止 Vision-CLIP / OCR / InsightFace 自动释放。
11. `POST /restart`、`POST /restart_v2`、`POST /restartV2`、`POST /restartv2` 返回前必须完成 Vision-CLIP / OCR / InsightFace 的同步释放，并同步回收非文本批队列线程与 OCR/InsightFace 应用层执行器；这些支持资源只允许在后续非文本请求到来时按需重建。独立 Text-CLIP 服务保持可用，除非它自己的容器被关闭或重启。
12. 关闭路径必须等待已受理的 Vision-CLIP / OCR / InsightFace 任务退场后，再回收执行器与 native runtime 引用。
13. `/clip/img`、`/ocr`、`/represent` 必须共享同一个应用层图片准入名额池；已受理图片总量（排队 + 执行）硬上限为 `10`，超出时必须立即失败，禁止继续挂起等待导致 MT-Photos 客户端超时取消。

---

## 6. 并发架构约束（硬约束）

- 推荐结构：**单进程 FastAPI 异步服务 + 单个非文本子进程 + 有界批队列/阶段执行器**。
- 禁止在单进程无限堆线程“硬顶并行度”。
- 必须在运行时对单进程做硬约束；同一工作目录下的第二个服务进程必须因运行锁直接失败，而不是并行持有另一份非文本模型。
- 非文本模型族准入必须显式串行化，确保“单活模型族 + 独立 Text-CLIP 容器”的内存上界可控。
- 非文本子进程与父进程之间的任务派发/结果回传必须优先复用标准库 `multiprocessing.JoinableQueue` / `multiprocessing.Queue`，不要再维护自定义 pipe/轮询协议。
- 父进程 `NonTextProcessManager` 的模型族等待、子进程启动和 `JoinableQueue.put` 都属于阻塞控制路径；异步端点若需调用这些同步步骤，必须通过线程桥接，禁止在事件循环里直接执行会进入 `Condition.wait` / `Queue.put` 的同步方法，否则混合 `/represent` + `/clip/img` / `/ocr` 请求会卡住。
- 父进程非文本模型族切换必须保持请求到达顺序上的公平性：当不同模型族都在等待时，后到请求不得插队抢占先到请求的切换机会；至少要保证 `vision/ocr/face` 三族在父进程调度层是对称的，不会因为同族新请求不断到达而把异族请求长期饿死。
- 必须控制总并行度：
  - `总并行度 = 各阶段执行器线程数之和`
- 原因：
  - OpenVINO CPU 插件/ONNX Runtime CPU 内部已有线程池；
  - 应用层过量线程会导致 oversubscription，吞吐下降且抖动增加。

---

## 7. AI 常见坏味道（黑名单：硬性禁止）

1. 修改 `text-clip/app/models/QA-CLIP/clip` 语义代码（非兼容性/纯性能优化）。
2. 继续使用 `/app/clip` 旧引用路径。
3. 把 RapidOCR 回退为 `rapidocr-openvino` 或对其模型私自量化。
4. 未经说明地变更端点响应字段、`msg` 出现时机、错误处理语义。
5. 无界队列、无上限线程、无证据地提高 worker/thread 参数。
6. 在同一进程长期同时常驻多个大模型，导致可避免的双份内存占用。
7. 只改代码不改文档/依赖，造成运行事实与文档不一致。
8. 通过 monkey patch 修改 `rapidocr` / `insightface` / OpenVINO 相关第三方模块或对象方法语义。

---

## 8. 抽象/封装/新依赖引入门槛（必须过闸）

当你想新增 helper / 抽象层 / 新依赖 / 新进程模型时，必须在回复中写“过闸理由”。

### 8.1 新增 helper（至少满足 2 条）

1. 同逻辑出现至少 2 处重复。
2. helper 承载明确边界（模型生命周期、队列调度、资源释放）。
3. helper 显著提升可测试性（便于 mock/回归）。
4. helper 显著降低复杂度（例如优先级队列状态机）。

### 8.2 新增依赖（至少满足 1 条）

1. 标准库/现有依赖无法实现同等能力。
2. 新依赖是对应后端的官方或主流实现（如 NNCF、ORT OpenVINO EP）。
3. 能给出明确收益与风险评估（性能、内存、兼容性）。

### 8.3 并发策略改动（必须同时满足）

1. 说明进程数、线程数、队列长度的设计依据。
2. 给出最小压测对比（至少延迟/吞吐/内存三项之一）。
3. 不破坏第 4 节端点语义与第 5 节模型调度约束。

---

## 9. 文档与依赖同步（强制）

- 涉及模型后端、推理设备、量化策略、端点返回行为的改动，必须同步修改：
  - `AGENTS.md`
  - `README.md`
  - `image-clip/README.md`（若改动独立 Windows CUDA Image-CLIP 子项目）
  - `pyproject.toml` 与 `uv.lock`（统一承载主服务、`text-clip`、`image-clip`、`convert`、`dev` 依赖组）
- 若调整 RapidOCR 初始化行为，必须同步说明是否仍保持“仅覆盖 `engine_type=openvino`，其它全部使用上游默认配置”。

---

## 10. 开发/自检命令（至少执行到可验证）

- 开发机本地验证时，所有后端统一设为 `CPU`：`INFERENCE_DEVICE=CPU`、`CLIP_INFERENCE_DEVICE=CPU`、`INSIGHTFACE_OV_DEVICE=CPU`。
- 依赖同步（仅在允许联网安装时执行）：`uv sync --frozen --group dev`（如需 `convert.py` 或 `image-clip`，追加 `--group convert`）。
- `uv run --no-config python -V`（确认 3.14 / 3.13）
- `uv run --no-config ruff check app text-clip/app image-clip scripts`
- `uv run --no-config python -m compileall app text-clip/app scripts image-clip`
- `uv run --no-config python -m pytest`（或 `uv run --no-config python -m unittest discover -s scripts -p "test_*.py"`）
- `uv run --no-config python scripts/smoke_non_text_process.py --mixed-burst 24 --concurrency 6`
- `uv run --no-config python scripts/smoke_insightface.py --device CPU`
- `uv run --no-config --group convert python scripts/convert.py`
- `uv run --no-config python scripts/indicate_precision_impact.py`
- `cd image-clip && uv run --no-config --group convert python starter.py`
- `uv run --no-config --group convert python scripts/smoke_image_clip.py --device cuda`（独立 Windows 本地 CUDA Image-CLIP 子项目）
- `docker build -t mt-photos-ai-openvino .`
- `docker build -f text-clip/DockerFile-TextCLIP -t mt-photos-ai-text-clip .`
- `docker run --rm -it -e INFERENCE_DEVICE=CPU -e CLIP_INFERENCE_DEVICE=CPU -e INSIGHTFACE_OV_DEVICE=CPU mt-photos-ai-openvino python scripts/smoke_insightface.py --device CPU`
- `uvicorn server:app --host 0.0.0.0 --port 8060`（在 `app/` 目录）
- `uvicorn server:app --host 0.0.0.0 --port 8061`（在 `text-clip/app/` 目录）
- 如需验证 `PORT` / `LOG_LEVEL` 这类由服务包装层处理的环境变量，可在 `app/` 目录执行 `uv run python server.py`；若继续手动执行 `uvicorn server:app`，需显式传 `--port` / `--log-level`
- 如需验证独立 Text-CLIP 服务的 `PORT` / `LOG_LEVEL`，可在 `text-clip/app/` 目录执行 `uv run python server.py`
- 关键端点冒烟：主服务 `/check`、`/clip/txt`、`/clip/img`、`/ocr`、`/represent`；独立 Text-CLIP 服务 `/check`、`/clip/txt`

---

## 11. 最终自检清单（必须逐条勾选）

- [ ] 是否保持 Text-CLIP tokenizer 资源边界（未做语义改动，或已说明兼容/性能理由）
- [ ] 若仍需要 tokenizer 资源，是否完全切换到 `text-clip/app/models/QA-CLIP/clip` 引用路径
- [ ] 是否保持所有端点语义与响应处理兼容（含 `msg` 字段规则）
- [ ] QA-CLIP 是否固定为 ViT-L/14 且输出维度 768
- [ ] QA-CLIP 转换是否满足“无双份内存常驻 + 原始 FP32 权重快照/本地 cache 复用 + 主线 `openvino/*_fp16` 与对照组 `openvino_fp32/*_fp32` 一次导出”
- [ ] RapidOCR 是否为 `rapidocr>=3.10.1`，且仅覆盖 `Det/Cls/Rec.engine_type=openvino`
- [ ] InsightFace 是否使用 ORT + 插件式 OpenVINO EP（`onnxruntime-ep-openvino`，仅推理）+ 原生 CPU 检测/识别预处理
- [ ] 是否遵守“Text-CLIP 独立 CPU 容器 + 主容器非文本单模型族串行切换”策略
- [ ] 是否保持 OCR 默认懒加载，且显式预热后会立即释放
- [ ] 是否采用单进程 FastAPI 异步服务 + 有界批队列/阶段执行器，并规避线程过度订阅
- [ ] Docker 构建上下文与最终镜像是否都排除了 Hugging Face snapshot、FP32 CLIP IR、InsightFace 运行时派生目录、无关模型分支和不必要驱动/`opencv-python*` 变体
- [ ] 是否同步更新 `README.md`、`pyproject.toml` 与 `uv.lock`

---

## 12. README / AGENTS 文档边界

- `README.md` 只保留最终用户直接需要的信息：部署前准备、运行时环境变量、Windows/Docker 部署、模型文件准备、设备检查、基础调用示例、许可证。
- `README.md` 的环境变量说明必须拆成“主容器”和“Text-CLIP 容器”两个表格，并按环境变量名字母顺序排列；兼容别名、compose 插值变量、内部固定值不要写入 README。
- 下列内容默认只应存在于 `AGENTS.md`，不要重新塞回 `README.md`，除非它直接影响最终用户操作：
  - 实现约束、后端选择原因、无 silent fallback 规则
  - 容器构建内部实践、镜像裁剪策略、依赖清理策略
  - 稳定性修复记录、兼容性说明、上线验收清单
  - `scripts/convert.py`、IR 导出和模型转换流程说明
  - Agent/开发自检、压测、调度策略、文档同步要求

---

## 13. 当前部署实现现状与验收附录

### 13.1 Debian 容器当前实践

- 当前 Docker 基线镜像为 `python:3.14-slim-trixie`（Debian 13 + Python 3.14）。
- APT 镜像固定为 `https://mirrors.tuna.tsinghua.edu.cn/debian/`，PyPI 镜像固定为 `https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple`。
- `sources.list` 基线仅保留 `trixie`、`trixie-updates`、`trixie-security`；构建阶段允许临时增加 `sid` 源，仅用于安装 Intel GPU runtime 后立即清理。
- 构建阶段使用 `apt-get install --no-install-recommends`，并清理 apt 索引。
- 服务以非 root 用户运行，可通过 `APP_UID` / `APP_GID` 对齐宿主机权限。
- 容器健康检查使用 `GET /`，且不依赖 API Key。
- 仓库应提供根 `.dockerignore`；在 Docker Engine 24+ / BuildKit 下，还应提供 `Dockerfile.dockerignore` 与 `text-clip/DockerFile-TextCLIP.dockerignore`，按镜像分别裁掉不相关的模型、源码和本地开发目录，避免无关大文件进入构建上下文。
- 镜像内需包含 OpenVINO/OpenCL 运行基线依赖：`libdrm2`、`libze1`、`ocl-icd-libopencl1`、`mesa-opencl-icd`、`intel-opencl-icd`、`libze-intel-gpu1`，以及 Python/OpenCV 运行时基础库 `ca-certificates`、`libglib2.0-0`、`libgomp1`；`clinfo` 仅作为临时诊断工具，默认不随运行时镜像打包。
- 独立 Text-CLIP 镜像固定使用 CPU；其基线依赖仅保留 Python/OpenVINO CPU 运行所需最小集合，不安装 Intel GPU runtime，也不映射 `/dev/dri`。
- 主服务 Dockerfile 使用两阶段 `uv` 构建：builder 阶段从 `ghcr.io/astral-sh/uv:latest` 复制 `uv`，通过 `pyproject.toml` + `uv.lock` 执行 `uv sync --frozen --no-dev --no-install-project` 将依赖安装到 `/home/appuser/.venv`，并通过 `[tool.uv] exclude-dependencies` 在解析阶段即排除 `opencv-python` / `opencv-contrib-python*`，构建时断言最终仅存在 `opencv-python-headless`、包含 `onnxruntime-ep-openvino` 且不含 `albumentations`。由于 `insightface>=2.2` 已发布纯 Python wheel，主服务 builder 不再需要安装 `build-essential`。
- 主服务 runtime 阶段只允许复制 builder 产出的瘦身 `.venv` 并加入 `PATH`，禁止再次执行依赖安装，并内置 `NO_ALBUMENTATIONS_UPDATE=1` 与 `OPENVINO_TELEMETRY_OPTOUT=1`。
- 独立 Text-CLIP builder/runtime 同样使用 `uv` 两阶段构建（通过 `pyproject.toml` + `uv.lock` 执行 `uv sync --frozen --only-group text-clip --no-install-project`），并显式断言镜像内仅含最小文本运行集，不存在任何 `opencv-python*`、`six`、`insightface`、`rapidocr`、`onnxruntime*` 或 `torch` Python 发行版；若未来依赖链意外带入无关包，构建必须失败。
- builder 阶段应继续做无风险体积裁剪，例如移除 venv 中运行时不需要的 `include`/`share` 目录、`__pycache__`、测试目录、头文件与静态库；禁止通过删改运行时必须的共享库、模型文件或 Python 包来换取体积下降。
- Docker 构建上下文与最终镜像都必须排除 `models/qa-clip/huggingface`、`models/qa-clip/openvino_fp32`、`models/insightface/_runtime_models`、`models/insightface/models/buffalo_l`，并进一步按镜像排除不相关的 QA-CLIP 分支：主服务镜像不得带入 `openvino_text_fp16.*`，Text-CLIP 镜像不得带入 `openvino_image_fp16.*` 或 InsightFace 模型。
- 由于当前服务仅使用 OpenCV 的图像解码、色彩转换与 CPU `resize`/`warpAffine` 路径，镜像默认不包含 `libgl1`、`libsm6`、`libxext6`、`libxrender1`，也不包含 `mesa-vulkan-drivers`、`intel-media-va-driver-non-free`、VAAPI、oneVPL、QSV 相关媒体栈依赖。
- Intel iGPU 固件属于宿主机职责；如宿主 Debian 13 需要固件，应在宿主机安装 `firmware-misc-nonfree`（兼容包名 `firmware-misc-non-free`），而不是打包进应用容器。
- 容器镜像不安装 `xserver-xorg-video-intel`（Xorg 显示栈组件，不属于无头推理运行基线）。
- Debian 13 容器若要启用 OpenVINO GPU，必须补齐 Intel compute runtime（`intel-opencl-icd` / `libze-intel-gpu1`）；推荐在构建阶段通过临时 sid 源 + pin 方式安装，并在镜像层清理 sid 源文件。
- 主服务镜像不再打包 `openvino_text_fp16.*`、`openvino_fp32/*` 或 `qa-clip/huggingface/*`；这些文件只允许留在宿主机工具链或独立 Text-CLIP 镜像的最小必要集合中。
- 独立 Text-CLIP 镜像不再打包 `openvino_image_fp16.*`、InsightFace 模型或任何 Intel GPU runtime 包。
- 镜像内只打包 InsightFace `antelopev2` 模型，不保留 `buffalo_l` 分支。
- `docker-compose` 默认不挂载 `/models`，模型随镜像静态打包。
- `docker-compose.example.yml` 只允许引用预构建镜像（`image:`）；禁止再保留运行时 `build:`。
- 启动阶段必须增加 `/dev/dri` 自检：请求 GPU 推理时，`/dev/dri` 不可用则直接报错并终止启动。
- Debian 宿主若要启用 Intel iGPU，必须正确映射 `/dev/dri`，并确保 `VIDEO_GID` / `RENDER_GID` 与宿主机设备组一致（默认示例 `44/109`）。

### 13.2 最近稳定性修复（2026-03）

- InsightFace 已进一步简化为“原生 detector.detect + 本地五点对齐 + 原生 get_feat”的 CPU 执行链，仓库内不再维护 batched detector head 解包与 detector 动态 batch 补丁；当前回归重点收敛为 `/represent` 语义一致性、recognition 批处理一致性和 release/reload 生命周期。

### 13.3 最近稳定性修复（2026-04）

- 非文本父进程管理器已修复混合输入死锁：当 `/represent` 尚未完成时，新到达的 `/clip/img` / `/ocr` 请求改为异步等待模型族切换，不再把事件循环卡在 `Condition.wait` 上。
- 父进程模型族准入现已收敛为 FIFO 公平轮换，修复了多等待者竞争下的插队和潜在饥饿；对应回归新增了六种有序两两轮换测试、三族 round-robin 测试和轻量 mixed burst 压测脚本。

### 13.4 全面升级与稳定性现代化修复（2026-12）

- **根治非文本子进程冷启动超时**：主服务、非文本子进程入口与 Dockerfile 统一设置 `NO_ALBUMENTATIONS_UPDATE=1` 与 `OPENVINO_TELEMETRY_OPTOUT=1`，并将 `insightface`、`onnx`、`onnxruntime`、`rapidocr` 改为按需懒导入，杜绝 `/ocr` 等无关请求被 `albumentations` 联网检查拖死；子进程启动超时基线提升为 `max(30s, INFERENCE_EXEC_TIMEOUT, OCR_EXEC_TIMEOUT)`（支持 `NON_TEXT_WORKER_STARTUP_TIMEOUT` 覆盖），新增启动阶段进程存活轮询快速失败、超时兜底 `kill()` 防止 `single-process.lock` 泄漏，以及启动失败时重置 `_active_family`。
- **修复运行时环境变量导入期固化**：`app/models/runtime_settings.py` 改为实时读取环境变量，避免单测或热配置场景下读取 `constants.py` 过时常量。
- **全链路版本升级与 `uv` 工程现代化**：升级至 Python 3.14（兼容 3.13）、`openvino>=2026.5.0`、`onnxruntime>=1.32.0` + `onnxruntime-ep-openvino>=1.9.0`、`insightface>=2.2`（设置 `static_shape_sessions=False` 适配插件 EP 并避免双份检测 session）、`rapidocr>=3.10.1`、`opencv-python-headless>=5.1.0`、`numpy>=2.4.0,<2.6.0`、`fastapi>=0.168.0`、`pydantic>=2.14.0`、`uvicorn>=0.58.0`、`httpx>=0.29.0`；引入 `pyproject.toml` + `uv.lock` + `.python-version` + `ruff`，主服务与 Text-CLIP Dockerfile 切换为 `uv` 两阶段构建。
- **异步代理与兼容清理**：`app/text_clip_proxy.py` 升级为 `httpx.AsyncClient` 连接池原生异步转发；`text-clip/app/models/QA-CLIP/clip/bert_tokenizer.py` 仅作 Python 3 兼容性精简（移除 `six` 及 Python 2 死分支，词表 `21128`、中英标点分词规则与输出 ID 完全不变，已由 `scripts/test_modernization_and_regressions.py` 回归锁定）。


### 13.5 `/dev/dri` Intel iGPU 上线验收

#### A. `docker-compose.yml` 必备参数

```yaml
services:
  mt-photos-ai-openvino:
    image: mt-photos-ai-openvino:latest
    devices:
      - /dev/dri:/dev/dri
    group_add:
      - "${VIDEO_GID:-44}"
      - "${RENDER_GID:-109}"
    environment:
      - API_AUTH_KEY=mt_photos_ai_extra
      - CLIP_IMAGE_BATCH=8
      - CLIP_INFERENCE_DEVICE=AUTO
      - INFERENCE_DEVICE=AUTO
      - INSIGHTFACE_OV_DEVICE=AUTO
      - LOG_LEVEL=WARNING
      - NON_TEXT_IDLE_RELEASE_SECONDS=60
      - OCR_EXEC_TIMEOUT=30
      - PORT=8060
      - TEXT_CLIP_SERVER_URL=http://mt-photos-ai-text-clip:8061
  mt-photos-ai-text-clip:
    image: mt-photos-ai-text-clip:latest
    environment:
      - API_AUTH_KEY=mt_photos_ai_extra
      - LOG_LEVEL=WARNING
      - PORT=8061
```

说明：
- `INFERENCE_DEVICE` 可保持 `AUTO`，`CLIP_INFERENCE_DEVICE` 推荐使用 `AUTO`；非文本 OpenVINO 路径会在 GPU 可见时按 GPU 优先收敛；RapidOCR 当前仅把三段 `engine_type` 切到 `openvino`，其余保持上游默认；InsightFace 仅推理侧 EP 会收敛到 `GPU`，仓库内预处理固定走 `CPU`。
- `mt-photos-ai-text-clip` 固定走 CPU，并独立对外提供 `/clip/txt`；该容器不需要 `/dev/dri`、`VIDEO_GID` 或 `RENDER_GID`，且文本模型在进程生命周期内保持常驻。主服务如需对外统一端口，必须配置 `TEXT_CLIP_SERVER_URL` 做纯代理。
- `/represent` 当前固定为单 lane OpenVINO EP 推理 + 4 请求聚合预算 + 4 路 CPU 预处理 worker；如需权衡吞吐与尾延迟，只允许小幅调整 `INSIGHTFACE_BATCH_WAIT_MS`，不要重新引入额外的 worker/batch 容量环境变量。
- 如需限制 OCR 纯执行窗口，可额外设置 `OCR_EXEC_TIMEOUT`；否则默认至少保留 `30s`，避免模型切换/冷加载把执行超时提前耗尽。
- 如需调整空闲模型回收窗口，可额外设置 `NON_TEXT_IDLE_RELEASE_SECONDS`；设为 `0` 或负数可关闭该兜底释放。
- `PORT` 当前会同时影响 Docker 入口命令与容器健康检查；若修改它，`docker-compose` 里的 `ports:` 映射也必须同步修改。
- `VIDEO_GID/RENDER_GID` 必须与宿主机 `video/render` 组一致。

#### B. 启动与设备可见性判定

通过标准：
- `docker compose ps` 显示容器 `Up`。
- `docker inspect <container> --format '{{.State.Health.Status}}'` 返回 `healthy`。
- 启动日志包含“启动自检通过：GPU 设备节点可访问”。
- 容器内 `ls -l /dev/dri` 可见 `card*` 与 `renderD*` 节点。
- 容器用户对 `/dev/dri` 节点具备读写权限。

失败判定（任一命中即失败）：
- 日志出现“已请求 GPU 推理，但容器内不存在 /dev/dri”。
- 日志出现“/dev/dri 未发现 card*/renderD* 节点”。
- 日志出现“/dev/dri 设备权限不足”。

#### C. 端点语义与后端判定

通过标准：
- `POST /check` 返回 `{"result":"pass", ...}`。
- `POST /clip/img` 成功返回 `768` 维字符串数组（成功无 `msg`）。
- `POST /ocr` 成功返回 `{"result":{"texts","scores","boxes"}}`（成功无 `msg`）。
- `POST /represent` 返回 `{"detector_backend":"insightface","recognition_model":"antelopev2","result":[...]}` 或在人脸不存在时 `result=[]`。

失败判定（任一命中即失败）：
- 日志出现 `No silent fallback is allowed`（排除主动构造失败用例）。
- 日志显示 `preprocess_device` 非 `CPU`。
- 日志出现 `provider validation failed` 或 `OpenVINOExecutionProvider` 非首位。

#### D. 回归脚本建议（最小）

```bash
docker compose up -d
docker compose ps
docker compose logs --tail=200 mt-photos-ai-openvino
docker compose logs --tail=200 mt-photos-ai-text-clip
docker run --rm -it -e INFERENCE_DEVICE=CPU -e CLIP_INFERENCE_DEVICE=CPU -e INSIGHTFACE_OV_DEVICE=CPU mt-photos-ai-openvino python scripts/smoke_insightface.py --device CPU

curl -s http://127.0.0.1:8060/
curl -s -X POST http://127.0.0.1:8060/check -H "api-key: mt_photos_ai_extra"
curl -s -X POST http://127.0.0.1:8060/clip/txt -H "api-key: mt_photos_ai_extra" -H "Content-Type: application/json" -d '{"text":"smoke"}'
curl -s -X POST http://127.0.0.1:8061/check -H "api-key: mt_photos_ai_extra"
curl -s -X POST http://127.0.0.1:8061/clip/txt -H "api-key: mt_photos_ai_extra" -H "Content-Type: application/json" -d '{"text":"smoke"}'
```

---

## 14. `scripts/convert.py` 运行环境

| 环境变量 | 可选值 | 默认值 |
|---|---|---|
| `PROJECT_ROOT` | 项目根目录路径 | 自动探测 |
| `MODEL_PATH` | 模型根目录路径（导出会写入 `qa-clip/huggingface`、`qa-clip/openvino` 与 `qa-clip/openvino_fp32`） | `<PROJECT_ROOT>/models` |
| `HF_CACHE_DIR` | Hugging Face 缓存目录路径 | `<PROJECT_ROOT>/cache/huggingface` |
| `OV_CACHE_DIR` | OpenVINO 编译缓存目录路径（脚本启动前会清理） | `<PROJECT_ROOT>/cache/openvino` |
| `QACLIP_FORCE_CLEANUP_HF_CACHE` | 是否在脚本退出前强制删除 Hugging Face 缓存；Windows 默认关闭以规避 `.locks` 文件短暂占用 | `false`（Windows） |
| `QACLIP_FORCE_HF_DOWNLOAD` | 是否跳过本地 snapshot/cache，强制回源下载 Hugging Face 模型 | `false` |
| `QACLIP_RESET_HF_CACHE` | 启动前是否清理 Hugging Face cache | `false` |
| `QACLIP_RESET_HF_SNAPSHOT` | 启动前是否清理本地 Hugging Face snapshot | `false` |

`scripts/convert.py` 在未预设时还会自动设置以下变量：`HF_HOME`、`HUGGINGFACE_HUB_CACHE`、`TRANSFORMERS_CACHE`、`HF_HUB_DISABLE_SYMLINKS_WARNING`。脚本会一次输出 QA-CLIP 主线 FP16 IR 到 `models/qa-clip/openvino/*_fp16`，并同时输出 FP32 对照组 IR 到 `models/qa-clip/openvino_fp32/*_fp32`。

`scripts/indicate_precision_impact.py` 默认比较 `models/qa-clip/openvino_fp32` 与 `models/qa-clip/openvino`，并输出 `models/qa-clip/openvino/precision_impact.json`。
