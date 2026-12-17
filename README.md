# Visual Object Detection Training Platform

> **中文文档：** [README_CN.md](README_CN.md)

A **PyTorch**-based **object detection** training and evaluation pipeline with a **FastAPI web dashboard**: **multi-project** workflows, **configurable classes** (LabelMe rectangle JSON), and **multi-detector comparison** (torchvision RetinaNet / FCOS and Ultralytics YOLOv8 / RT-DETR, etc.).

> Each project has its own data directory, class list and dataset splits.

## Environment

- **Python**: 3.12+ recommended (`requirements.txt` comments mention 3.13 as an example). Install **PyTorch (with CUDA)** for your machine separately.
- **Dependencies**: `pip install -r requirements.txt` (includes torchvision, ultralytics, **`datasets`** for Hugging Face import in the dashboard, etc.).
- **Weights**: YOLOv8 / RT-DETR pretrained weights download into **`weights/`** (created on first training). If you already have `yolov8s.pt` / `rtdetr-l.pt` in the repo root, move them under `weights/` and remove the root copies.

## Step 1: Data layer

### 1. Configuration

- **Template**: `configs/data/default.yaml` (sample class names are illustrative—edit to match your labels).
- Point `data_root` at your data root; for in-repo data you can keep `data_root: "data"` and put images + LabelMe JSON under `data/images/` (or use `images_dir` / `annotations_dir`).
- `class_names` must match LabelMe `label` strings; `split_ratio` is [train, val, test].

**Multi-project**: paths and classes can also be managed in the dashboard **Project settings**; CLI scripts work with per-project or merged YAML.

### 2. Generate splits

From the repository root:

```bash
python scripts/generate_splits.py --config configs/data/default.yaml
```

This writes `train.txt`, `val.txt`, `test.txt` under `data_root/splits/` (each line is a JSON path relative to `data_root`).

### 3. Verify the data pipeline

```bash
python scripts/verify_data.py --config configs/data/default.yaml --split train --batch-size 2
```

If you see `images shape: ...` and no errors, the data layer is OK.

### 4. Code layout (data)

- `src/data/labelme_parser.py`: LabelMe JSON parsing, rectangle → xyxy bbox (optional 0–1 normalization).
- `src/data/dataset.py`: `CannibalDataset` (`torch.utils.data.Dataset`).
- `src/data/transforms.py`: resize + normalization (same for train/val today).
- `src/data/build.py`: `build_dataset` / `build_dataloader`. `train.num_workers` and `train.pin_memory` follow YAML or dashboard task config; Windows **no longer** forces `num_workers` to `0`. If the DataLoader hangs with multiprocessing, set `train.num_workers` to `0`.

### 5. Hugging Face import (phase 1 — detection only)

Requires the **`datasets`** package (`requirements.txt`). First run may download data from the Hub (network required). For mirrors, follow Hugging Face docs (e.g. `HF_ENDPOINT`).

- **Dashboard**: **Project settings** → paste a dataset URL (`https://huggingface.co/datasets/org/name`) or `org/name`, choose split mode, **Import**. Images and LabelMe JSON are written under `images_dir` / `annotations_dir` (e.g. `hf_import/...`) and match the existing training pipeline.
- **API**: `POST /api/projects/{project_id}/import/huggingface` with JSON (`url_or_id`, optional `revision`, `split_mode`, `max_samples`, `config`, `adapter`, `trust_remote_code`, …).
- **Split modes**: **`hf_native`** maps HF splits to `train` / `validation`(→`val`) / `test` when writing split lists; **`resplit`** merges all loaded rows, materializes files, then runs the same random split as **Project settings → split** using the project’s `split_ratio` / `split_seed`.
- **Format**: **`auto`** expects COCO-style rows: `image` plus **`objects`** or **`annotations`** with pixel `bbox` `[x, y, w, h]`. Classification-only datasets are **not** supported in this phase.
- **Security**: `trust_remote_code` defaults to **`false`**; enable only if you trust the dataset’s loading code.
- **Future task types** (OCR, classification, …) are intended to use separate **import profiles** under `src/dashboard/core/hf_import/` without changing the detection LabelMe path.

## Step 2: Training (multi-model)

- **Models**: **RetinaNet**, **FCOS** (torchvision) and **YOLOv8**, **RT-DETR** (ultralytics), unified under `src/models/` (`build_model` + detector wrappers).
- **Configs**: per-model YAML under `configs/models/`:
  - `retinanet.yaml`, `fcos.yaml`
  - `yolov8.yaml` (larger default batch)
  - `rtdetr.yaml` (often higher VRAM)
- **Train** (repo root):
  ```bash
  python scripts/train.py --config configs/models/retinanet.yaml
  # or fcos / yolov8 / rtdetr
  ```
- **Resume**:
  ```bash
  python scripts/train.py --config configs/models/retinanet.yaml --resume output/retinanet/last.pth
  ```
- **Outputs**: per-experiment dirs (e.g. `output/retinanet/`) with `best.pth`, `last.pth`; dashboard tasks usually use `output/projects/<project_id>/runs/<run>/`.
- **CUDA errors**: for `CUDA error: unknown error` (especially around transforms / `resize_boxes`), check for zero-area boxes. Temporarily use `CUDA_LAUNCH_BLOCKING=1` (Linux/Mac) or on Windows `set CUDA_LAUNCH_BLOCKING=1`.
- **CUDA sync**: the dashboard can toggle **CUDA sync** (`train.cuda_launch_blocking`); the child process gets `CVTRAIN_CUDA_LAUNCH_BLOCKING`. CLI `train.py` uses `run_config.yaml` or env. The legacy `COTTON_CUDA_LAUNCH_BLOCKING` is still read for compatibility.

### Resume / hang diagnostics (Windows + RT-DETR)

If training stops, GPU usage drops, and `train.log` has no traceback, the process may be stuck.

**Debug mode**: enable **diagnostic mode** when creating or resuming a task, or set `CVTRAIN_DEBUG=1` before starting the dashboard (legacy: `COTTON_DEBUG_TRAIN`). Training prints `[TRACE]` lines to `train.log`; after a hang, check the **last** `[TRACE]` line:

| Last TRACE line         | Likely stall point                               |
|-------------------------|--------------------------------------------------|
| `batch_done N`          | Next DataLoader batch (or a slow `__getitem__`)  |
| `batch_start N`         | `images.to(device)`                              |
| `batch_gpu N`           | Forward                                          |
| `batch_forward N`       | Backward                                         |
| `batch_backward N`      | AMP unscale / clip / optimizer step              |
| `batch_unscale N`       | After `scaler.unscale_`, before `clip_grad_norm` |
| `batch_clip N`          | After clip, before `scaler.step`                 |
| `batch_opt_step N`      | After `scaler.step`, before `scaler.update`      |
| `batch_scaler_update N` | After `scaler.update`                            |
| `dataset_load_raw K`    | Mosaic/Mixup loading sample K                    |

**Mitigations** (try in order):

1. Toggle **CUDA sync** vs async in the task form or env.
2. Disable **Mosaic/Mixup** in augmentation settings.
3. Reduce **batch_size**.
4. Inspect **train.log** for stack traces.
5. **RT-DETR + AdamW**: on Windows, `foreach=False` is default; set `train.adam_foreach: true` to restore older behavior.

### RT-DETR variants

Eight experimental templates in `configs/models/rtdetr_*.yaml` cover P2, DySample, weighted feature fusion, EMA attention, DSConv, NWD loss and SPDConv. They use 96 × 640 example inputs. Set the paths and classes in `configs/data/default.yaml` before running them. The variants were tested with PyTorch 2.7, torchvision 0.22 and Ultralytics 8.4.22.

Training honors `scheduler.warmup_epochs` and `scheduler.min_lr_ratio`. Resuming rebuilds the cosine schedule from the completed epoch and the requested total. It restores the best validation loss, falling back to the saved epoch's loss for older checkpoints.

```bash
python scripts/diagnose_detection_data.py --config configs/models/rtdetr_dsconv_nwd_spd.yaml --split train
python scripts/train.py --config configs/models/rtdetr_dsconv_nwd_spd.yaml
python scripts/eval.py --config configs/models/rtdetr_dsconv_nwd_spd.yaml \
  --checkpoint output/rtdetr_dsconv_nwd_spd/best.pth --split val \
  --ap-score-threshold 0.001 --operating-score-threshold 0.25 \
  --report output/reports/val.json
python scripts/summarize_nwd.py output/reports/*.json --output output/comparison.csv
```

## Step 3: Evaluation and comparison

Detections match ground truth one-to-one within each image and class. mAP averages 101-point interpolated AP over ten IoU thresholds from 0.50 through 0.95. Classes without ground truth are excluded from mAP. Their false positives still count toward precision. Re-evaluate old runs before comparing results. The dashboard recomputes legacy caches on the next evaluation request.

- `eval.ap_score_threshold` sets the candidate confidence floor for AP and defaults to 0.001.
- `eval.operating_score_threshold` and `eval.operating_iou_threshold` set the thresholds for precision, recall and detection counts. Defaults are 0.25 and 0.50. Legacy `eval.score_threshold` remains a fallback for operating confidence.
- Set `VIZ_FONT_PATH` to a CJK font for Chinese labels. Without one, the renderer falls back to class IDs for non-ASCII names.

```bash
python scripts/eval.py --config configs/models/retinanet.yaml --checkpoint output/retinanet/best.pth --split test
```

Optional visualization (first N images):

```bash
python scripts/eval.py --config configs/models/retinanet.yaml --checkpoint output/retinanet/best.pth --split test --save-viz output/viz --max-viz 20
```

Export a Markdown table for multiple config/checkpoint pairs:

```bash
python scripts/export_compare.py --split test --output output/compare.md --pairs "configs/models/retinanet.yaml,output/retinanet/best.pth" "configs/models/fcos.yaml,output/fcos/best.pth"
```

- **Code**: `src/evaluation/metrics.py`, `evaluator.py`, `visualize.py`.

## Web dashboard

[Set up the optional Laoyang assistant](docs/laoyang.md) to discuss experiments, inspect code and approve training jobs in a streaming chat. The assistant serves the UI on port 8003 and connects to a single dashboard on port 18003.

### Multi-project and global GPU scheduling

- **Projects**: `GET/POST/PATCH/DELETE /api/projects`; first boot seeds a **default project** named `默认项目` with slug `default`. Existing project names and slugs are preserved. New projects default data under `data/projects/<project_id>/`.
- **Dataset APIs**: `/api/projects/{id}/scan-classes`, `apply-scanned-classes`, `split`, **`import/huggingface`**—same flows as **Project settings** in the UI (LabelMe class scan, splits, optional HF import).
- **Tasks**: require `project_id`; outputs mostly under `output/projects/<project_id>/runs/<run>/`. Only **one** task is `running` globally; others are `queued` by `queue_order` and creation time.
- **GPU single slot**: `global_gpu_slot` serializes train / eval / inference.
- **Scenarios**: `projects.task_type` is **`detection`** only for now; see `src/dashboard/core/scenario_registry.py`.

**FastAPI** backend; **Vue 3 + Element Plus + ECharts** SPA (CDN, no Node) with:

- **New training tasks**, **edit params / resume** (`train.num_workers`, CUDA sync, debug mode, …)
- **Queue**, drag reorder, single-GPU serial execution
- **Live metrics**: loss, LR, progress, log stream (WebSocket)
- **Resume**: total epochs = completed epochs in checkpoint + extra epochs you set
- **Test eval** tab; training and eval are mutually exclusive
- **Early stopping**, augmentation toggles
- **Inference visualization**, **model compare** (tables, loss curves, radar charts, …)
- **Themes**: light / dark / system
- **Dashboard restart** recovers running tasks. Stop and delete requests preserve the task if the dashboard cannot verify the worker or confirm its exit.
- **Alerts** such as `TRN_GPU_IDLE`, `TRN_RESIDUAL_TRAIN`—see the table below

### Queuing and reproducibility

- Run one dashboard process with a single web worker per GPU. Submitted jobs enter a SQLite queue. Training, evaluation and inference share a GPU slot. The next job starts when the slot becomes available.
- Each dashboard run snapshots existing split lists in its own `splits/` directory at creation or, if the lists do not exist yet, at launch. Before a project re-split, legacy runs still using the shared lists receive copies of the current lists. Lists overwritten before the upgrade cannot be reconstructed. Keep images and annotations unchanged because runs still share those files.
- Resuming copies the parent's `best.pth`, falling back to `last.pth` if needed. A child can start independently and retain the inherited best checkpoint when validation loss never improves.
- Evaluation checks the split list, classes, model and evaluation settings, and checkpoint name, size and modification time before reusing metrics. Older results remain visible as historical records. The comparison view flags differing test lists.
- Upgrades import valid records from legacy `alerts.jsonl` files into SQLite and retain the original files as `.bak` backups.

### GPU alert configuration and codes

- **Database**: `output/dashboard/dashboard.sqlite` (`projects`, `tasks`, `alerts`; WAL). Per-task `metrics.jsonl` stays under each run directory.
- **Defaults**: `configs/dashboard/alert_config.yaml`
- **Local overrides (optional)**: `output/dashboard/alert_config.yaml` (merged on top)

| Key                            | Meaning                                                 | Default (see `configs/dashboard/alert_config.yaml`) |
|--------------------------------|---------------------------------------------------------|-----------------------------------------------------|
| `enabled`                      | Enable background polling                               | `true`                                              |
| `poll_interval_sec`            | Poll interval (s)                                       | `30`                                                |
| `gpu_util_threshold_pct`       | Whole-GPU util ≤ this (%) counts as “low”               | `8`                                                 |
| `gpu_low_duration_sec`         | Seconds of sustained “low” before firing                | `180`                                               |
| `cooldown_sec`                 | Cooldown per task + alert code                          | `3600`                                              |
| `max_alert_lines`              | Max lines scanned for history; oldest trimmed           | `10000`                                             |
| `residual_train_guard_enabled` | Before new train, detect stray `train.py`               | `true`                                              |
| `residual_train_guard_kill`    | Kill stray process tree if found                        | `true`                                              |
| `trn_gpu_idle_pyspy_dump`      | After `TRN_GPU_IDLE`, run `py-spy dump` on train PID    | `true`                                              |
| `pyspy_timeout_sec`            | `py-spy` subprocess timeout (s)                         | `30`                                                |
| `pyspy_log_max_bytes`          | Max UTF-8 bytes per log line; overflow → `pyspy_dumps/` | `100000`                                            |

**Alert codes**

| Code              | slug                 | Meaning                                                                       |
|-------------------|----------------------|-------------------------------------------------------------------------------|
| `1001`            | `TRN_GPU_IDLE`       | Training: whole-GPU util stays low; optional `py-spy dump` (install `py-spy`) |
| `1002`            | `TRN_RESIDUAL_TRAIN` | Before new train: stray project `train.py` without owning task; optional kill |
| (reserved) `1010` | `TRN_LOG_STALL`      | `train.log` not growing (future)                                              |

#### Adding a built-in alert (developer checklist)

1. Append a new value to `AlertCode` in `src/dashboard/core/alert_registry.py` (never change existing numeric codes).
2. If legacy string `code` exists, map it in `LEGACY_SLUG_TO_ID`.
3. Add YAML keys to `configs/dashboard/alert_config.yaml` and `_FALLBACK_ALERT_KEYS`.
4. Implement `poll_tick` / `before_train_start` / `post_fire` as needed (see existing alerts).
5. Append an `AlertDefinition` at the end of `_builtin_alert_definitions()` in `alert_definitions.py`.
6. Update **both** `README.md` and `README_CN.md` alert tables; customize UI summaries in `src/dashboard/static/js/views/AlertsHistory.js` if needed.

**Related modules**: `alert_registry.py`, `alert_definitions.py`, `alert_monitor.py`, `manager.py`, `api/alerts.py`, `residual_train_guard.py`.

### Run the dashboard

```bash
# Example: any venv/conda with PyTorch installed
conda activate cannibal-train   # or your venv
pip install -r requirements.txt
python scripts/dashboard.py
```

Default **8003**: `http://127.0.0.1:8003`. Use `--port` / `--host` to change binding. Ctrl+C is a normal shutdown.

For development, install test dependencies with `python -m pip install -r requirements-dev.txt` and run `python -m unittest discover -s tests -v`.

### Dashboard code layout

- `src/dashboard/app.py`: FastAPI app and static index
- `src/dashboard/api/`: tasks, projects, metrics, WebSocket, inference, eval, alerts, …
- `src/dashboard/core/db.py`: SQLite
- `src/dashboard/core/run_artifacts.py` handles split snapshots, checkpoint selection and evaluation keys.
- `src/dashboard/core/manager.py`: training subprocess + queue
- `src/dashboard/core/monitor.py`: metrics tail + push
- `src/dashboard/core/dataset_service.py`: class scan + splits
- `src/dashboard/core/hf_import/`: Hugging Face Hub import (phase 1: detection → LabelMe)
- `src/dashboard/core/eval_lock.py`, `global_gpu_slot.py`: mutual exclusion
- `src/dashboard/static/`: frontend SPA
- `scripts/dashboard.py`: entrypoint

## Roadmap

- Desktop inference / live display ideas live under `docs/` (e.g. `docs/软件详设方案.md`), alongside the current web dashboard.
- Additional **Hugging Face import profiles** (classification, OCR, …) and optional **background jobs** for very large datasets may be added later; detection remains the first supported path.
