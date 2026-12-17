# 视觉目标检测训练平台

> **English:** [README.md](README.md)

基于 **PyTorch** 的通用 **目标检测** 训练与评估流水线，配套 **FastAPI Web 看板**：支持**多项目**、**可配置类别**（LabelMe 矩形标注）、**多检测器对比**（torchvision RetinaNet / FCOS 与 Ultralytics YOLOv8 / RT-DETR 等）。

> 每个项目独立配置数据目录、类别和数据集划分。

## 环境

- **Python**：建议 3.12+（`requirements.txt` 注释中示例为 3.13）；**PyTorch（含 CUDA）** 需按本机环境单独安装。
- **依赖**：`pip install -r requirements.txt`（含 torchvision、ultralytics、看板 **Hugging Face 导入**所需的 **`datasets`** 等）。
- **权重**：YOLOv8 / RT-DETR 等预训练权重会下载到项目下的 **`weights/`**（首次训练时自动创建）；若曾下载到根目录的 `yolov8s.pt`、`rtdetr-l.pt`，可移到 `weights/` 后删除根目录副本。

## 第一步：数据层

### 1. 配置

- **模板**：`configs/data/default.yaml`（示例类别仅为演示，请按实际标注修改）。
- 将 `data_root` 指向数据根目录；数据在项目内时可保持 `data_root: "data"`，图像与 LabelMe JSON 放在 `data/images/`（或按 `images_dir` / `annotations_dir`）。
- `class_names` 须与 LabelMe 中 `label` 一致；`split_ratio` 为 [train, val, test] 比例。

**多项目时**：也可在看板「项目配置」中维护路径与类别；CLI 脚本仍可用各项目导出/合并后的 YAML。

### 2. 生成划分

在项目根目录执行：

```bash
python scripts/generate_splits.py --config configs/data/default.yaml
```

会在 `data_root/splits/` 下生成 `train.txt`、`val.txt`、`test.txt`（每行为相对 `data_root` 的 JSON 路径）。

### 3. 验证数据管道

```bash
python scripts/verify_data.py --config configs/data/default.yaml --split train --batch-size 2
```

若输出 `images shape: ...` 且无报错，说明数据层正常。

### 4. 代码结构（数据层）

- `src/data/labelme_parser.py`：LabelMe JSON 解析，rectangle → xyxy bbox（可归一化 0~1）。
- `src/data/dataset.py`：检测用 `CannibalDataset`（`torch.utils.data.Dataset`）。
- `src/data/transforms.py`：Resize + 归一化（当前训练与验证一致）。
- `src/data/build.py`：`build_dataset` / `build_dataloader`，从配置构建。`train.num_workers`、`train.pin_memory` 按 yaml / 看板任务配置生效；**不再**在 Windows 上强制将 `num_workers` 改为 `0`。若多进程 DataLoader 卡死，可将 `train.num_workers` 设为 `0`。

### 5. 从 Hugging Face 导入（一期：仅目标检测）

需已安装 **`datasets`**（见 `requirements.txt`）。首次拉取会访问 Hub（需网络）。使用镜像时可按 Hugging Face 文档设置环境变量（如 `HF_ENDPOINT`）。

- **看板**：**项目配置** → 粘贴数据集地址（`https://huggingface.co/datasets/org/name` 或 `org/name`）→ 选择划分模式 → **导入到当前项目**。图像与 LabelMe JSON 写入配置的 `images_dir` / `annotations_dir`（如 `hf_import/...`），与现有训练流水线一致。
- **API**：`POST /api/projects/{project_id}/import/huggingface`，JSON 含 `url_or_id`、可选 `revision`、`split_mode`、`max_samples`、`config`、`adapter`、`trust_remote_code` 等。
- **划分模式**：**`hf_native`** 按 HF 的 train / validation（映射为 val）/ test 写入划分列表；**`resplit`** 先合并再按项目 **划分比例与种子** 调用与「执行划分」相同的逻辑。
- **格式**：**`auto`** 要求行内为 COCO 风格：`image` + **`objects`** 或 **`annotations`**，且 `bbox` 为像素坐标 `[x,y,w,h]`。纯分类数据集在一期不支持。
- **安全**：`trust_remote_code` 默认 **`false`**，仅在信任该数据集加载脚本时开启。
- **后续**：OCR、分类等将走不同 **ImportProfile**（见 `src/dashboard/core/hf_import/`），不强行复用检测 LabelMe 路径。

## 第二步：训练（多模型 + 闭环）

- **模型**：**RetinaNet**、**FCOS**（torchvision）与 **YOLOv8**、**RT-DETR**（ultralytics），统一接口在 `src/models/`（`build_model` + 各 Detector 封装）。
- **配置**：`configs/models/` 下按模型分别配置：
  - `retinanet.yaml`、`fcos.yaml`
  - `yolov8.yaml`（默认 batch 较大）
  - `rtdetr.yaml`（显存占用通常更大）
- **训练**（项目根目录）：
  ```bash
  python scripts/train.py --config configs/models/retinanet.yaml
  # 或 fcos / yolov8 / rtdetr
  ```
- **断点续训**：
  ```bash
  python scripts/train.py --config configs/models/retinanet.yaml --resume output/retinanet/last.pth
  ```
- **输出**：各实验独立目录（如 `output/retinanet/`），含 `best.pth`、`last.pth`；看板任务通常在 `output/projects/<project_id>/runs/<run>/`。
- **CUDA 报错排查**：若出现 `CUDA error: unknown error`（尤其在 transform / `resize_boxes` 处），先确认标注中无宽高为 0 的 box；可临时 `CUDA_LAUNCH_BLOCKING=1`（Linux/Mac）或 Windows 下 `set CUDA_LAUNCH_BLOCKING=1`。
- **CUDA 同步**：看板新建/编辑任务可切换「CUDA 同步 (`train.cuda_launch_blocking`)」；子进程会注入 `CVTRAIN_CUDA_LAUNCH_BLOCKING`。命令行直接跑 `train.py` 时由 `run_config.yaml` 或环境变量决定。仍识别已弃用的 `COTTON_CUDA_LAUNCH_BLOCKING`。

### 续训卡死排查（Windows + RT-DETR）

若续训时训练突然停止、GPU 利用率骤降且 `train.log` 无异常堆栈，可能为进程卡死。

**诊断模式**：新建/续训任务时勾选「诊断模式（卡死定位）」，或启动看板前设置 `CVTRAIN_DEBUG=1`（已弃用名：`COTTON_DEBUG_TRAIN`）。训练时会在 `train.log` 打 `[TRACE]` 日志。卡死后查看**最后一行** `[TRACE]`：

| 最后一行 TRACE | 卡点位置 |
|----------------|----------|
| `batch_done N` | DataLoader 取下一批（或 `dataset_getitem` 某样本） |
| `batch_start N` | `images.to(device)` |
| `batch_gpu N` | 模型前向 |
| `batch_forward N` | 反向传播 |
| `batch_backward N` | AMP unscale / 梯度裁剪 / 优化器 step |
| `batch_unscale N` | `scaler.unscale_` 之后、`clip_grad_norm` 之前 |
| `batch_clip N` | `clip_grad_norm` 之后、`scaler.step` 之前 |
| `batch_opt_step N` | `scaler.step` 之后、`scaler.update` 之前 |
| `batch_scaler_update N` | `scaler.update` 之后 |
| `dataset_load_raw K` | Mosaic/Mixup 加载第 K 个样本 |

**缓解措施**（按顺序尝试）：

1. **CUDA 同步/异步**：任务表单切换「CUDA 同步」或环境变量对照。
2. **禁用 Mosaic/Mixup**：任务配置「数据增强」中关闭。
3. **减小 batch_size**。
4. **查看 train.log** 异常堆栈。
5. **RT-DETR + AdamW**：Windows 下默认 `foreach=False`；若需旧行为，配置 `train.adam_foreach: true`。

### RT-DETR 扩展

`configs/models/rtdetr_*.yaml` 提供 8 个实验模板，支持 P2、DySample、BiFPN 加权融合、EMA 注意力、DSConv、NWD 损失和 SPDConv。模板使用 96 × 640 的示例输入，实际类别来自数据配置。请先按自己的数据修改 `configs/data/default.yaml`，再选择模板。扩展模型用 PyTorch 2.7、torchvision 0.22、Ultralytics 8.4.22 验证。

训练会读取 `scheduler.warmup_epochs` 和 `scheduler.min_lr_ratio`。续训会按已完成轮次和新的总轮数重建余弦调度，恢复已保存的最佳验证损失。旧权重没有最佳值时使用该轮验证损失。

```bash
python scripts/diagnose_detection_data.py --config configs/models/rtdetr_dsconv_nwd_spd.yaml --split train
python scripts/train.py --config configs/models/rtdetr_dsconv_nwd_spd.yaml
python scripts/eval.py --config configs/models/rtdetr_dsconv_nwd_spd.yaml \
  --checkpoint output/rtdetr_dsconv_nwd_spd/best.pth --split val \
  --ap-score-threshold 0.001 --operating-score-threshold 0.25 \
  --report output/reports/val.json
python scripts/summarize_nwd.py output/reports/*.json --output output/comparison.csv
```

## 第三步：评估与多模型对比

评估在每张图内按类别做一对一匹配。mAP 对 0.50 到 0.95 的 10 个 IoU 阈值取平均，每个阈值用 101 个召回率点计算 AP。没有真实框的类别不计入 mAP，该类误检仍计入整体精确率。新旧分数不可直接比较，看板会在下次请求评估时重算旧缓存。

- `eval.ap_score_threshold` 控制 AP 候选框的置信度下限，默认 0.001。
- `eval.operating_score_threshold` 和 `eval.operating_iou_threshold` 控制精确率、召回率及检出、误检、漏检计数，默认 0.25 和 0.50。兼容旧配置中的 `eval.score_threshold`。
- 如需在图中显示中文，可用 `VIZ_FONT_PATH` 指定字体。找不到合适字体时，中文标签使用类别编号。

```bash
python scripts/eval.py --config configs/models/retinanet.yaml --checkpoint output/retinanet/best.pth --split test
```

可选可视化（前 N 张）：

```bash
python scripts/eval.py --config configs/models/retinanet.yaml --checkpoint output/retinanet/best.pth --split test --save-viz output/viz --max-viz 20
```

多组 config + checkpoint 导出 Markdown 对比表：

```bash
python scripts/export_compare.py --split test --output output/compare.md --pairs "configs/models/retinanet.yaml,output/retinanet/best.pth" "configs/models/fcos.yaml,output/fcos/best.pth"
```

- **代码**：`src/evaluation/metrics.py`、`evaluator.py`、`visualize.py`。

## 训练看板（Web Dashboard）

可选用[实验助手「老杨」](docs/laoyang.md)，在看板里通过流式对话比较实验、阅读代码、确认并创建训练任务。启用时由助手提供 8003 页面，训练看板在内部端口 18003 单独运行。

### 多项目与 GPU 全局调度

- **项目**：`GET/POST/PATCH/DELETE /api/projects`；首次启动会在 SQLite 中创建**默认项目**（名称为“默认项目”，slug 为 `default`），已有项目保留原名称与 slug，新建项目默认数据目录一般为 `data/projects/<项目ID>/`。
- **数据集**：`/api/projects/{id}/scan-classes`、`apply-scanned-classes`、`split`、`import/huggingface` 与页面「项目配置」一致（LabelMe 扫类、划分、可选 HF 导入）。
- **任务**：创建任务需 `project_id`；输出多在 `output/projects/<project_id>/runs/<run>/`。**全局仅一个** `running` 训练，其余 `queued`，按 `queue_order` 与创建时间调度。
- **GPU 单槽**：`global_gpu_slot` 协调训练 / 评估 / 推理，避免多路并行占 GPU。
- **场景扩展**：`projects.task_type` 当前仅 **`detection`**；预留见 `src/dashboard/core/scenario_registry.py`。

基于 **FastAPI**，前端为 **Vue 3 + Element Plus + ECharts**（CDN，无需 Node）的 SPA，支持：

- **新建训练任务**、**编辑参数 / 继续训练**（含 `train.num_workers`、CUDA 同步、诊断模式等）
- **训练队列**、拖拽排序、单卡串行执行
- **实时监控**：Loss、学习率、进度、日志流（WebSocket）
- **续训**：总 Epochs = checkpoint 已完成轮数 + 额外轮数
- **测试集评估** tab、训练与评估互斥
- **Early Stopping**、数据增强开关
- **预测可视化**、**模型对比**（表格 + Loss + 雷达图等）
- **主题**：浅色 / 深色 / 跟随系统
- **看板重启**后会恢复任务状态。停止或删除运行中的任务时，看板会核对进程和任务配置。无法确认进程身份或退出状态时，会保留任务并显示错误。
- **GPU 利用率告警**（`TRN_GPU_IDLE`）、**残留训练进程**（`TRN_RESIDUAL_TRAIN`）等：见下文配置表

### 任务排队与实验复现

- 每张卡使用一个看板进程和一个 Web worker。提交的任务先进入 SQLite 队列，训练、评估和推理共用一个 GPU 槽位。占用结束后，调度器自动启动队首任务。
- 看板在创建任务时把已有划分清单保存到任务目录下的 `splits/`。尚未划分的任务在启动时读取清单。重新划分项目前，看板会为仍引用共享清单的旧任务保留现有版本。升级前已被覆盖的清单无法自动还原。图片和标注仍由项目共享，请保留原始文件。
- 续训会复制父任务的 `best.pth`，缺失时使用 `last.pth`。新任务可以独立启动。若续训未刷新最佳验证损失，已有的最佳权重仍可用于评估。
- 评估缓存会校验划分清单、类别、模型、评估设置以及权重文件的名称、大小和修改时间。旧缓存只作为历史记录展示。对比页会提示测试清单差异。
- 升级时，旧版 `alerts.jsonl` 中的有效告警会导入 SQLite，原文件保留为 `.bak` 备份。

### GPU 告警配置与告警码

- **数据库**：`output/dashboard/dashboard.sqlite`（`projects`、`tasks`、`alerts`；WAL）。`metrics.jsonl` 仍在各任务输出目录。
- **默认配置**：`configs/dashboard/alert_config.yaml`
- **本机覆盖（可选）**：`output/dashboard/alert_config.yaml`（合并覆盖默认）

| 字段 | 说明 | 默认（见 `configs/dashboard/alert_config.yaml`） |
|------|------|------|
| `enabled` | 是否启用后台轮询 | `true` |
| `poll_interval_sec` | 采样间隔（秒） | `30` |
| `gpu_util_threshold_pct` | 低于等于该整卡利用率（%）计为「低」 | `8` |
| `gpu_low_duration_sec` | 连续「低」达到该秒数才触发 | `180` |
| `cooldown_sec` | 同一任务 + 同一告警码的冷却时间 | `3600` |
| `max_alert_lines` | 读历史时最多扫描条数；超出删最旧 | `10000` |
| `residual_train_guard_enabled` | 启动新训练前是否检测残留 `train.py` | `true` |
| `residual_train_guard_kill` | 检测到残留后是否终止进程树 | `true` |
| `trn_gpu_idle_pyspy_dump` | `TRN_GPU_IDLE` 后是否对训练 PID 执行 `py-spy dump` | `true` |
| `pyspy_timeout_sec` | `py-spy` 子进程超时（秒） | `30` |
| `pyspy_log_max_bytes` | 单条日志最大 UTF-8 字节；超出写入 `pyspy_dumps/` | `100000` |

**告警码**

| 数字码 | slug | 含义 |
|--------|------|------|
| `1001` | `TRN_GPU_IDLE` | 训练中整卡 GPU 利用率持续过低；可选 `py-spy dump`（需安装 `py-spy`） |
| `1002` | `TRN_RESIDUAL_TRAIN` | 启动新训练前发现残留本项目 `train.py`；可配置终止进程树 |
| （预留）`1010` | `TRN_LOG_STALL` | 训练中 `train.log` 长时间无增长（二期） |

#### 新增内置告警（开发 checklist）

1. 在 `src/dashboard/core/alert_registry.py` 的 `AlertCode` 中**追加**枚举值（勿改已有数值）。
2. 若有旧字符串 `code`，在 `LEGACY_SLUG_TO_ID` 增加映射。
3. 配置项写入 `configs/dashboard/alert_config.yaml` 与 `_FALLBACK_ALERT_KEYS`。
4. 实现 `poll_tick` / `before_train_start` / `post_fire` 等（见现有告警实现）。
5. 在 `alert_definitions.py` 的 `_builtin_alert_definitions()` 列表**末尾**追加 `AlertDefinition`。
6. 更新本文告警表；如需定制摘要，改 `src/dashboard/static/js/views/AlertsHistory.js`。

**相关模块**：`alert_registry.py`、`alert_definitions.py`、`alert_monitor.py`、`manager.py`、`api/alerts.py`、`residual_train_guard.py`。

### 启动

```bash
# 示例：使用任意已安装 PyTorch 的虚拟环境
conda activate cannibal-train   # 或 venv 等
pip install -r requirements.txt
python scripts/dashboard.py
```

默认 **8003**：`http://127.0.0.1:8003`。`--port` / `--host` 可改监听。Ctrl+C 正常退出。

在开发环境运行 `python -m pip install -r requirements-dev.txt` 安装测试依赖，再运行 `python -m unittest discover -s tests -v`。

### 代码结构（看板）

- `src/dashboard/app.py`：FastAPI 入口与静态页
- `src/dashboard/api/`：任务、项目、指标、WebSocket、推理、评估、告警等
- `src/dashboard/core/db.py`：SQLite
- `src/dashboard/core/manager.py`：训练子进程、队列与任务恢复
- `src/dashboard/core/run_artifacts.py` 管理划分清单、权重选择和评估缓存校验
- `src/dashboard/core/monitor.py`：指标轮询与推送
- `src/dashboard/core/dataset_service.py`：扫类与划分
- `src/dashboard/core/hf_import/`：Hugging Face Hub 导入（一期：detection → LabelMe）
- `src/dashboard/core/eval_lock.py`、`global_gpu_slot.py`：资源互斥
- `src/dashboard/static/`：前端 SPA
- `scripts/dashboard.py`：启动入口

## 后续规划

- 推理与桌面端展示等可参考 `docs/软件详设方案.md` 等文档（与当前 Web 看板并行演进）。
- **Hugging Face** 侧可扩展更多 **import_profile**（分类、OCR 等）及大库 **后台任务**；一期以检测物化为先。
