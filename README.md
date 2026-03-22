# Cotton-cv

棉花异纤图像识别项目（研究生课题）：目标检测、多模型对比与改造、桌面端实时展示。

## 环境

- 环境：Python 3.13，PyTorch（含 CUDA）已安装。
- 安装依赖：`pip install -r requirements.txt`（含 torchvision、ultralytics 等；YOLOv8/RT-DETR 需 ultralytics）。
- YOLOv8/RT-DETR 的预训练权重会下载到项目下的 **`weights/`** 目录（首次训练时自动创建）；若之前已下载到根目录的 `yolov8s.pt`、`rtdetr-l.pt`，可手动移到 `weights/` 后删除根目录副本。

## 第一步：数据层

### 1. 配置

- 数据配置：`configs/data/default.yaml`
- 将 `data_root` 指向你的数据根目录；若数据在项目内，可保持 `data_root: "data"`，并把图像与 LabelMe JSON 放在 `data/images/`（或按 `images_dir` / `annotations_dir` 配置）。
- `class_names` 与 LabelMe 中 `label` 一致；`split_ratio` 为 [train, val, test] 比例。

### 2. 生成划分

在项目根目录执行：

```bash
python scripts/generate_splits.py --config configs/data/default.yaml
```

会在 `data_root/splits/` 下生成 `train.txt`、`val.txt`、`test.txt`（每行为相对 data_root 的 JSON 路径）。

### 3. 验证数据管道

```bash
python scripts/verify_data.py --config configs/data/default.yaml --split train --batch-size 2
```

若输出 `images shape: ...` 且无报错，说明数据层正常。

### 4. 代码结构（数据层）

- `src/data/labelme_parser.py`：LabelMe JSON 解析，rectangle → xyxy bbox（可归一化 0~1）。
- `src/data/dataset.py`：`CottonDataset`，按划分列表加载，返回 image + boxes/labels。
- `src/data/transforms.py`：Resize + 归一化（当前训练与验证一致）。
- `src/data/build.py`：`build_dataset` / `build_dataloader`，从配置构建。`train.num_workers`、`train.pin_memory` 按 yaml / 看板任务配置生效；**不再**在 Windows 上强制将 `num_workers` 改为 `0`。若多进程 DataLoader 卡死，可将 `train.num_workers` 设为 `0`。

## 第二步：训练（多模型 + 闭环）

- 模型：支持 **RetinaNet**、**FCOS**（torchvision）与 **YOLOv8**、**RT-DETR**（ultralytics），统一接口在 `src/models/`（`build_model` + 各 Detector 封装）。
- 配置：`configs/models/` 下按模型分别配置：
  - `retinanet.yaml`、`fcos.yaml`（一阶段检测）
  - `yolov8.yaml`（YOLOv8s，默认 batch_size 16）
  - `rtdetr.yaml`（RT-DETR-l，默认 batch_size 8，显存占用较大）
- 训练（项目根目录下执行）：
  ```bash
  python scripts/train.py --config configs/models/retinanet.yaml
  # 或 fcos / yolov8 / rtdetr
  ```
- 断点续训：
  ```bash
  python scripts/train.py --config configs/models/retinanet.yaml --resume output/retinanet/last.pth
  ```
- 输出：各模型独立目录，如 `output/retinanet/`、`output/yolov8s/`，下含 `best.pth`、`last.pth`。
- 若训练中出现 `CUDA error: unknown error`（尤其在 torchvision 的 transform/resize_boxes 处），可先确认标注中无宽高为 0 的 box；定位报错时可设置 `set CUDA_LAUNCH_BLOCKING=1`（Windows）或 `CUDA_LAUNCH_BLOCKING=1 python scripts/train.py ...`（Linux/Mac）。
- **CUDA 同步**：新建任务 / 编辑排队任务 / **继续训练** 时可在表单中切换「CUDA 同步 (`train.cuda_launch_blocking`)」；看板启动子进程时会注入 `COTTON_CUDA_LAUNCH_BLOCKING`。**新建任务表单默认关闭（异步）**；任务配置里未写该字段的旧任务，训练侧仍按 `trainer` 默认视为同步。命令行直接跑 `train.py` 时由 `run_config.yaml` 或环境变量决定。全局环境变量仍可覆盖。

### 续训卡死排查（Windows + RT-DETR）

若续训过程中训练突然停止、GPU 利用率骤降且 `train.log` 无异常堆栈，可能为进程卡死。

**诊断模式**：新建/续训任务时勾选「诊断模式（卡死定位）」，或启动看板前设置 `set COTTON_DEBUG_TRAIN=1`。训练时会在 `train.log` 打 `[TRACE]` 日志。卡死后查看 **最后一行** `[TRACE]` 可定位卡点：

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

1. **尝试 CUDA 同步/异步**：可在任务表单关闭「CUDA 同步」或设 `set COTTON_CUDA_LAUNCH_BLOCKING=0` 对照；若异步仍卡，再查 cuDNN/AMP/batch 等。
2. **禁用 Mosaic/Mixup**：在任务配置的「数据增强」中关闭 `mosaic` 和 `mixup`。
3. **减小 batch_size**：如从 8 降到 4。
4. **查看 train.log**：若出现异常堆栈，说明进程已崩溃，可根据报错进一步排查。
5. **RT-DETR 续训偶发卡在优化器步进**：Windows 下训练脚本已对 `AdamW` 默认使用 `foreach=False`（避免多 tensor Adam 路径卡死）；若需恢复旧行为，在配置中设 `train.adam_foreach: true`。

## 第三步：评估与多模型对比

- 在测试集（或指定 split）上评估 checkpoint，输出 **mAP、AP50、AP75、Precision、Recall** 及各类别 AP：
  ```bash
  python scripts/eval.py --config configs/models/retinanet.yaml --checkpoint output/retinanet/best.pth --split test
  ```
- 可选：将预测框与 GT 画在图上并保存（前 N 张）：
  ```bash
  python scripts/eval.py --config configs/models/retinanet.yaml --checkpoint output/retinanet/best.pth --split test --save-viz output/viz --max-viz 20
  ```
- 多模型对比（多组 config + checkpoint，输出 Markdown 表格）：
  ```bash
  python scripts/export_compare.py --split test --output output/compare.md --pairs "configs/models/retinanet.yaml,output/retinanet/best.pth" "configs/models/fcos.yaml,output/fcos/best.pth"
  ```
- 代码结构：`src/evaluation/metrics.py`（指标）、`evaluator.py`（评估流程）、`visualize.py`（画框与对比表）。

## 训练看板（Web Dashboard）

基于 FastAPI + Vue 3 + Element Plus + ECharts 的轻量 Web 看板，支持：

- **新建训练任务**：可视化配置参数，一键启动或加入队列（含 **`train.num_workers`**，与模型 yaml 默认值联动）
- **编辑参数 / 继续训练**：可改 `num_workers`；测试集评估与预测可视化会读取任务配置中的 `num_workers`
- **训练队列**：多任务自动排队，前一个完成后自动启动下一个；可拖拽调整队列顺序
- **实时监控**：Loss 曲线、学习率、进度条、日志流实时更新
- **续训**：对已完成/已停止任务「继续训练」，从 checkpoint 恢复；**总 Epochs = checkpoint 已完成轮数 + 额外轮数**（早停于第 20 轮再训 10 轮 → 总 30，而非「原计划 50 + 10」）
- **测试集评估**：任务详情页独立 tab，可选 test/val split，支持缓存与实时日志；编辑参数后自动同步「总 Epochs」
- **训练与评估互斥**：训练中不可评估，评估中不可启动训练，避免 GPU 过载
- **Early Stopping**：创建任务时可选开启，设置 patience 轮数
- **数据增强**：可配置开关，支持随机翻转、色彩抖动、高斯模糊
- **预测可视化**：加载 checkpoint 推理，展示检测框叠加图
- **模型对比**：多任务指标表格 + Loss 曲线 + 雷达图对比各类别 AP
- **主题切换**：浅色 / 深色 / 跟随系统
- **进程独立**：关闭看板不影响正在训练的任务，重启后自动恢复状态和断线重连
- **删除任务**：删除任务时同步删除输出目录；Windows 上停止训练会杀整棵进程树，避免残留占 GPU
- **GPU 利用率告警**：存在 `running` 且 PID 存活时轮询整卡 GPU；连续低于阈值达到配置时长则追加写入 `alerts.jsonl`，顶栏 **告警历史** 可查看；`GET /api/alerts/`、`GET /api/alerts/config`、`POST /api/alerts/clear`（调试用）。**`TRN_GPU_IDLE` 触发后**会对该任务训练 PID 执行 **`py-spy dump`**（需 `pip install py-spy` 且 `py-spy` 在 PATH），各线程栈输出写入**看板进程日志**；过长时截断日志并另存 `output/dashboard/pyspy_dumps/TRN_GPU_IDLE_<task_id>_<alert_id>.txt`。可在 `alert_config.yaml` 中关闭 `trn_gpu_idle_pyspy_dump`。
- **残留训练进程**：在**即将启动新训练**且当前无 `running` 任务时，若仍存在本项目 `scripts/train.py` 进程，则写入 `TRN_RESIDUAL_TRAIN` 并默认 **终止该进程树**（避免占 GPU、导致再次启动异常）

### GPU 告警配置与告警码

- **数据文件**：`output/dashboard/alerts.jsonl`（JSON Lines，与 `tasks.json` 同目录，互不嵌套）
- **默认参数（随仓库）**：`configs/dashboard/alert_config.yaml` — 告警阈值与开关的**主配置**，便于版本管理、与代码解耦
- **本机覆盖（可选）**：`output/dashboard/alert_config.yaml` — 仅写需要覆盖的字段，会**叠在**仓库默认之上；两者都不存在或损坏时，用代码内极小兜底键，避免看板无法启动

| 字段 | 说明 | 默认（见 `configs/dashboard/alert_config.yaml`） |
|------|------|------|
| `enabled` | 是否启用后台轮询 | `true` |
| `poll_interval_sec` | 采样间隔（秒） | `30` |
| `gpu_util_threshold_pct` | 低于等于该整卡利用率（%）计为「低」 | `8` |
| `gpu_low_duration_sec` | 连续「低」达到该秒数才触发 | `180` |
| `cooldown_sec` | 同一任务 + 同一告警码的冷却时间 | `3600` |
| `max_alert_lines` | 读历史时最多解析文件末尾行数 | `10000` |
| `residual_train_guard_enabled` | 启动新训练前是否检测残留 `train.py` | `true` |
| `residual_train_guard_kill` | 检测到残留后是否执行进程树终止 | `true` |
| `trn_gpu_idle_pyspy_dump` | `TRN_GPU_IDLE` 触发后是否对训练 PID 执行 `py-spy dump` 并写入日志 | `true` |
| `pyspy_timeout_sec` | `py-spy dump` 子进程超时（秒） | `30` |
| `pyspy_log_max_bytes` | 单条日志最大 UTF-8 字节；超出则完整内容写入 `pyspy_dumps/` 目录 | `100000` |

**告警码**（新写入 `alerts.jsonl` 含数字 `code` 与 `code_slug`；旧记录可能仅有字符串 `code`，API 会兼容并补充展示名）

| 数字码 | slug | 含义 |
|--------|------|------|
| `1001` | `TRN_GPU_IDLE` | 训练中：整卡 GPU 利用率持续低于阈值达到配置时长；默认后处理为对该任务 PID **`py-spy dump`** 并记入看板日志（可配置关闭） |
| `1002` | `TRN_RESIDUAL_TRAIN` | 启动新训练前：发现无合法 `running` 任务认领的本项目 `train.py` 进程；检测流程内 **杀掉残留进程树**（可配置）；`post_fire` 为 `None` |
| （预留）`1010` | `TRN_LOG_STALL` | 训练中：`train.log` 在 N 分钟内未增长（二期） |

#### 新增内置告警（开发 checklist）

新增一条**内置**告警时，按下面顺序做即可（不必手写多次 `register_alert`，只需在大表里加一行）。

1. **分配稳定数字码**  
   - 在 [`src/dashboard/core/alert_registry.py`](src/dashboard/core/alert_registry.py) 的 `AlertCode`（`IntEnum`）中**追加**新成员，数值递增（建议训练相关继续用 `10xx` 段）。  
   - **禁止修改已合并分支里已有枚举值**，否则历史 `alerts.jsonl` 与对照表会错乱。

2. **兼容旧字符串 `code`（若 slug 曾单独出现在历史数据里）**  
   - 若存在仅 `code: "TRN_XXX"` 的旧行需要解析，在同一文件的 `LEGACY_SLUG_TO_ID` 中增加 `slug → int` 映射。

3. **配置项（可选）**  
   - 若告警依赖 YAML 开关/阈值：在 `configs/dashboard/alert_config.yaml` 写明注释与默认值；在 `alert_registry.py` 的 `_FALLBACK_ALERT_KEYS` 中写入同名兜底键，避免缺文件时看板启动失败。  
   - 需要本机覆盖时仍用 `output/dashboard/alert_config.yaml`。

4. **实现检测逻辑 + 后处理**  
   - **轮询类**（与 `AlertMonitor` 同周期）：实现 `poll_tick(monitor)`，第一个参数为 `AlertMonitor`；在函数内根据 `monitor.store` / `monitor.config` 判断，触发时调用 `emit_alert(..., definition=get_alert_by_id(...), cfg=..., extra_post_ctx=...)`（可参考 `poll_trn_gpu_idle_alerts`）。  
   - **起训前生命周期**：实现 `before_train_start(task_id=..., task_name=..., store=..., project_root=...)`（签名与 [`cleanup_residual_train_processes`](src/dashboard/core/residual_train_guard.py) 一致）；在 [`manager.py`](src/dashboard/core/manager.py) 中已由 `iter_before_train_alerts()` 统一调用，无需再改 manager。  
   - **仅事件触发、无轮询/无起训钩子**：在任意合适位置 `get_alert_by_id` 取定义后 `emit_alert` 即可。  
   - **后处理** `post_fire(record, ctx) -> None`：`ctx` 常含 `config`、`data_dir` 等；不需要则注册时 `post_fire=None`。

5. **登记到内置大表**  
   - 在 [`src/dashboard/core/alert_definitions.py`](src/dashboard/core/alert_definitions.py) 的 `_builtin_alert_definitions()` 返回的 **list 末尾追加一行** `AlertDefinition(id=..., slug=..., display_name=..., poll_tick=..., before_train_start=..., post_fire=...)`。  
   - `register_builtin_alerts()` 会对该 list **for 循环** `register_alert`，不要重复手写注册。

6. **文档与前端（建议）**  
   - 在本节上方 **告警码表** 中增加一行（数字码 · slug · 含义）。  
   - 若告警历史页需要定制摘要：在 [`src/dashboard/static/js/views/AlertsHistory.js`](src/dashboard/static/js/views/AlertsHistory.js) 的 `_alertSlug` / `summarize` 中按 `code_slug` 或数字码分支。

**相关模块**：`alert_registry.py`（码表、`emit_alert`、配置）、`alert_definitions.py`（内置 list）、`alert_monitor.py`（轮询 runner）、`manager.py`（起训前钩子遍历）、`api/alerts.py`（列表项 `enrich_record_for_api` 自动带 `display_name` / `code_display`）。

说明：验证阶段、DataLoader 首 batch 等可能短时 GPU 偏低，可通过增大 `gpu_low_duration_sec` 或 `gpu_util_threshold_pct` 降低误报。单机多训练进程时整卡利用率无法区分进程，以「有 running 训练且整卡持续低」为判据。

### 启动

```bash
conda activate cotton
pip install -r requirements.txt
python scripts/dashboard.py
```

默认端口 8003，浏览器打开 `http://127.0.0.1:8003` 即可使用。可通过 `--port` 指定其他端口。用 Ctrl+C 结束进程为正常停止；若仍看到 uvicorn 的 `Finished server process` 日志属预期。

### 代码结构

- `src/dashboard/app.py`：FastAPI 应用入口，任务状态恢复
- `src/dashboard/api/`：REST 路由（任务 CRUD、队列排序、指标查询、推理可视化、评估 `/eval`、`/eval/start`、`/eval/status`、告警 `/api/alerts/` 等）+ WebSocket
- `src/dashboard/core/eval_lock.py`：训练与评估的 GPU 互斥锁
- `src/dashboard/core/db.py`：JSON 文件持久化（任务元数据）
- `src/dashboard/core/manager.py`：训练子进程管理、自动队列调度
- `src/dashboard/core/monitor.py`：指标文件轮询 + WebSocket 推送
- `src/dashboard/core/alert_monitor.py`：告警轮询 runner；GPU 空闲检测在 `poll_trn_gpu_idle_alerts`，写入经 `emit_alert`
- `src/dashboard/core/process_util.py`：PID 存活、进程树终止（manager / 告警共用）
- `src/dashboard/core/alert_registry.py`：数字告警码、注册表、`emit_alert`、配置加载与 `alerts.jsonl` 写入锁
- `src/dashboard/core/alert_definitions.py`：内置告警注册（`register_builtin_alerts`）
- `src/dashboard/core/residual_train_guard.py`：残留 `train.py` 检测逻辑（由注册表挂到 `before_train_start`）
- `src/dashboard/static/`：前端 SPA（Vue 3 + Element Plus + ECharts + SortableJS，CDN 加载，无需 Node.js）
- `scripts/dashboard.py`：启动入口；Ctrl+C 停止为正常退出，脚本会抑制 asyncio 关停时的冗长 traceback
- `configs/dashboard/alert_config.yaml`：看板告警默认参数（GPU 阈值、残留进程开关等）
- `src/training/metrics_logger.py`：训练时逐 epoch 写入 JSONL 指标文件

## 后续

- 第四步：推理与桌面端展示（PyQt/Tkinter + OpenCV，见 `docs/软件详设方案.md`）。
