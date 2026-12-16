"""
Checkpoint 保存与加载，支持断点续训。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer

from src.utils import get_logger

logger = get_logger(__name__)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    epoch: int,
    *,
    optimizer: Optimizer | None = None,
    scheduler: Any = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """保存 checkpoint；path 建议为 .pth 或 .pt。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "epoch": epoch,
        "model": model.state_dict(),
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        state["scheduler"] = scheduler.state_dict()
    if extra:
        state.update(extra)
    torch.save(state, path)
    logger.info("Saved checkpoint to %s (epoch %d)", path, epoch)


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    optimizer: Optimizer | None = None,
    scheduler: Any = None,
    device: torch.device | None = None,
    metadata: dict[str, Any] | None = None,
) -> int:
    """
    加载 checkpoint，返回 epoch。
    若 optimizer/scheduler 传入且 checkpoint 中有则加载。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    if metadata is not None:
        for key in ("val_loss", "best_val_loss"):
            if key in ckpt:
                metadata[key] = ckpt[key]
    epoch = int(ckpt.get("epoch", 0))
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt and hasattr(scheduler, "load_state_dict"):
        scheduler.load_state_dict(ckpt["scheduler"])
    logger.info("Loaded checkpoint from %s (epoch %d)", path, epoch)
    return epoch
