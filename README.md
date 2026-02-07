# Cotton-cv

棉花异纤图像识别项目（研究生课题）：目标检测、多模型对比与改造、桌面端实时展示。

## 环境

- 环境：Python 3.13，PyTorch（含 CUDA）已安装。
- 安装其余依赖：`pip install -r requirements.txt`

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
- `src/data/build.py`：`build_dataset` / `build_dataloader`，从配置构建。

## 第二步：训练（基线模型 + 闭环）

- 模型：当前支持 **RetinaNet**（torchvision），统一接口封装在 `src/models/`。
- 配置：`configs/models/retinanet.yaml`（可改 batch_size、epochs、lr、output.dir 等）。
- 训练（项目根目录下执行）：
  ```bash
  python scripts/train.py --config configs/models/retinanet.yaml
  ```
- 断点续训：
  ```bash
  python scripts/train.py --config configs/models/retinanet.yaml --resume output/retinanet/last.pth
  ```
- 输出：`output/retinanet/` 下生成 `best.pth`（验证 loss 最低）、`last.pth`（最新）。
- 若训练中出现 `CUDA error: unknown error`（尤其在 torchvision 的 transform/resize_boxes 处），可先确认标注中无宽高为 0 的 box；定位真正报错位置时可设置环境变量再运行：`set CUDA_LAUNCH_BLOCKING=1`（Windows）或 `CUDA_LAUNCH_BLOCKING=1 python scripts/train.py ...`（Linux/Mac）。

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
  python scripts/export_compare.py --split test --output output/compare.md --pairs "configs/models/retinanet.yaml,output/retinanet/best.pth"
  ```
- 代码结构：`src/evaluation/metrics.py`（指标）、`evaluator.py`（评估流程）、`visualize.py`（画框与对比表）。

## 后续

- 第四步：推理与桌面端展示（PyQt/Tkinter + OpenCV，见 `docs/软件详设方案.md`）。
