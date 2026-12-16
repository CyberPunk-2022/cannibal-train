"""
训练入口：读取配置 → 构建 DataLoader/模型/优化器 → 训练与验证 → 保存 checkpoint。
用法：python scripts/train.py --config configs/models/retinanet.yaml [--resume output/xxx/last.pth]
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import traceback
from pathlib import Path

import common
ROOT = common.setup_path()

import yaml

from src.utils.train_env import ENV_CUDA_LAUNCH_BLOCKING


def _bootstrap_cuda_launch_blocking_from_config() -> None:
    """在 import torch 之前根据 --config 中 train.cuda_launch_blocking 设置环境变量（与看板注入二选一即可）。"""
    ep = argparse.ArgumentParser(add_help=False)
    ep.add_argument("--config", type=str, default="configs/models/retinanet.yaml")
    ns, _ = ep.parse_known_args()
    p = Path(ns.config)
    if not p.is_file():
        p = ROOT / ns.config
    if not p.is_file():
        return
    try:
        with open(p, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except Exception:
        return
    train = raw.get("train") or {}
    if "cuda_launch_blocking" not in train:
        return
    v = train["cuda_launch_blocking"]
    if isinstance(v, str):
        on = v.strip().lower() in ("1", "true", "yes")
    else:
        on = bool(v)
    os.environ[ENV_CUDA_LAUNCH_BLOCKING] = "1" if on else "0"


_bootstrap_cuda_launch_blocking_from_config()

import torch

from src.data import build_dataloader
from src.models import build_model
from src.training import run_train_epoch, run_val_epoch, save_checkpoint, load_checkpoint, MetricsLogger
from src.utils import get_logger, init_logging, merge_config

logger = get_logger(__name__)


def build_scheduler(optimizer, sched_cfg: dict, epochs: int, start_epoch: int = 0):
    """Reconstruct the LR from the epoch, including when extending an older run."""

    if sched_cfg.get("name", "cosine") != "cosine":
        raise ValueError("This training entrypoint currently supports scheduler.name=cosine only")
    warmup_epochs = int(sched_cfg.get("warmup_epochs", 0))
    min_lr_ratio = float(sched_cfg.get("min_lr_ratio", 0.01))

    if warmup_epochs < 0:
        raise ValueError("scheduler.warmup_epochs must be >= 0")

    if warmup_epochs >= epochs:
        logger.warning(
            "训练轮数 epochs=%d 不足以完成 warmup_epochs=%d，"
            "本次运行自动关闭 Warmup，仅用于短期测试。",
            epochs,
            warmup_epochs,
        )
        warmup_epochs = 0
    if not (0 < min_lr_ratio <= 1):
        raise ValueError("Require 0 < scheduler.min_lr_ratio <= 1")

    # LambdaLR is stepped once after each training epoch, not per batch.
    # At epoch 1 use the initial multiplier. Warm up until warmup_epochs,
    # then cosine-decay to min_lr_ratio.
    def lr_factor(epoch_index: int) -> float:
        if warmup_epochs > 0 and epoch_index < warmup_epochs:
            return (epoch_index + 1) / warmup_epochs
        t = (epoch_index - warmup_epochs) / max(epochs - warmup_epochs - 1, 1)
        t = min(max(t, 0.0), 1.0)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))


    logger.info(
        "Scheduler: warmup_epochs=%d, min_lr_ratio=%.4f, total_epochs=%d",
        warmup_epochs, min_lr_ratio, epochs,
    )

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lr_factor, last_epoch=start_epoch - 1
    )


def main() -> None:
    init_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/models/retinanet.yaml")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs (e.g. 3 for quick test)")
    parser.add_argument("--metrics-log", type=str, default=None,
                        help="Path to JSONL metrics log (used by dashboard)")
    parser.add_argument("--early-stop", type=int, default=0,
                        help="Early stop patience (0=disabled). Stop if val_loss has not improved for N epochs.")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)
    data_config_path = train_cfg.get("data_config", "configs/data/default.yaml")
    data_path = ROOT / data_config_path
    if data_path.exists():
        with open(data_path, encoding="utf-8") as f:
            data_cfg = yaml.safe_load(f)
        cfg = merge_config(train_cfg, data_cfg)
    else:
        cfg = train_cfg

    seed = cfg.get("train", {}).get("seed", 42)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = list(cfg.get("class_names") or [])
    if not class_names or len(set(class_names)) != len(class_names):
        raise ValueError("class_names must be non-empty and unique")
    num_classes = len(class_names)
    model_cfg = cfg.get("model", {})
    image_size = tuple(model_cfg.get("image_size", [640, 640]))
    train_opts = cfg.get("train", {})

    train_loader = build_dataloader(
        cfg,
        "train",
        is_train=True,
        batch_size=train_opts.get("batch_size", 16),
        num_workers=train_opts.get("num_workers", 8),
        image_size=image_size,
        pin_memory=train_opts.get("pin_memory", True),
    )
    val_loader = build_dataloader(
        cfg,
        "val",
        is_train=False,
        batch_size=train_opts.get("batch_size", 16),
        num_workers=train_opts.get("num_workers", 8),
        image_size=image_size,
        pin_memory=False,
    )

    model = build_model(cfg, num_classes=num_classes)
    model = model.to(device)
    opt_cfg = cfg.get("optimizer", {})
    lr = float(opt_cfg.get("lr", 1e-4))
    # Windows + CUDA：默认 foreach=False，避免 _multi_tensor_adam 内对 state_steps 做 _get_value/.item()
    # 时与 GPU 同步卡死（见 .cursor/rules/rtdetr-training-hang-archive.mdc）。train.adam_foreach 可覆盖。
    _foreach_def = False if sys.platform == "win32" else True
    adam_foreach = train_opts.get("adam_foreach", _foreach_def)
    if isinstance(adam_foreach, str):
        adam_foreach = adam_foreach.strip().lower() in ("true", "1", "yes")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=opt_cfg.get("weight_decay", 1e-4),
        foreach=bool(adam_foreach),
    )
    logger.info(
        "AdamW 配置: train.adam_foreach=%r → optimizer.defaults['foreach']=%r (platform=%s)",
        adam_foreach,
        optimizer.defaults.get("foreach"),
        sys.platform,
    )
    epochs = args.epochs if args.epochs is not None else train_opts.get("epochs", 50)
    start_epoch = 0
    best_val_loss = float("inf")
    if args.resume:
        metadata = {}
        start_epoch = load_checkpoint(
            args.resume, model, optimizer=optimizer, device=device, metadata=metadata,
        ) + 1
        best_val_loss = float(metadata.get("best_val_loss", metadata.get("val_loss", float("inf"))))
        # load_state_dict 会用 checkpoint 里的 param_groups 覆盖当前组；旧 ckpt 常带 foreach=True，
        # 会把上面 AdamW(..., foreach=False) 盖掉，导致仍走 _multi_tensor_adam 卡死。
        _fe = bool(adam_foreach)
        optimizer.defaults["foreach"] = _fe
        for g in optimizer.param_groups:
            g["foreach"] = _fe
            if "weight_decay" in opt_cfg:
                g["weight_decay"] = float(opt_cfg["weight_decay"])
        logger.info("续训: 已按 train.adam_foreach=%r 写回 optimizer.foreach（覆盖 checkpoint param_groups）", _fe)

    # Rebuild from the selected total epoch count. Legacy checkpoints saved
    # CosineAnnealingLR state, which cannot be loaded by LambdaLR.
    for group in optimizer.param_groups:
        group["initial_lr"] = lr
    scheduler = build_scheduler(optimizer, cfg.get("scheduler") or {}, epochs, start_epoch)

    out_cfg = cfg.get("output", {})
    out_dir = Path(out_cfg.get("dir", "output")) / out_cfg.get("exp_name", "retinanet")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_best = out_cfg.get("save_best", True)
    save_last = out_cfg.get("save_last", True)
    save_interval = out_cfg.get("save_interval_epochs", 1)

    amp = train_opts.get("amp", True)
    grad_clip = train_opts.get("grad_clip_norm", 0.1)

    metrics_log_path = args.metrics_log or str(out_dir / "metrics.jsonl")
    ml = MetricsLogger(metrics_log_path)

    early_stop_patience = args.early_stop or train_opts.get("early_stop_patience", 0)
    no_improve_count = 0

    for epoch in range(start_epoch, epochs):
        train_losses = run_train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            image_size=image_size,
            num_classes=num_classes,
            amp=amp,
            grad_clip_norm=grad_clip,
        )
        val_loss = run_val_epoch(model, val_loader, device, image_size=image_size, num_classes=num_classes)
        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(
            "Epoch %d/%d  train_loss=%.4f  val_loss=%.4f  lr=%.2e",
            epoch + 1, epochs, train_losses["loss"], val_loss, current_lr,
        )

        # Prepare next epoch LR before checkpointing to make resume consistent.
        scheduler.step()
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            no_improve_count = 0
        else:
            no_improve_count += 1
        extra = {"val_loss": val_loss, "best_val_loss": best_val_loss}
        if is_best and save_best:
            save_checkpoint(out_dir / "best.pth", model, epoch, optimizer=optimizer,
                            scheduler=scheduler, extra=extra)
            logger.info("Saved best checkpoint (val_loss=%.4f)", val_loss)
        if save_last and ((epoch + 1) % save_interval == 0 or epoch + 1 == epochs):
            save_checkpoint(out_dir / "last.pth", model, epoch, optimizer=optimizer,
                            scheduler=scheduler, extra=extra)

        early_stopped = (early_stop_patience > 0 and no_improve_count >= early_stop_patience)

        ml.log({
            "epoch": epoch + 1,
            "total_epochs": epochs,
            "train_loss": round(train_losses["loss"], 6),
            "val_loss": round(val_loss, 6),
            "lr": current_lr,
            "best_val_loss": round(best_val_loss, 6),
            "is_best": is_best,
            "no_improve_count": no_improve_count,
            "early_stopped": early_stopped,
        })

        if early_stopped:
            logger.info(
                "Early stopping: val_loss 连续 %d 轮未改善 (patience=%d)，停止训练。best_val_loss=%.4f",
                no_improve_count, early_stop_patience, best_val_loss,
            )
            break

    logger.info("Training finished. Output dir: %s", out_dir)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.exception("训练异常退出: %s", e)
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        sys.exit(1)
