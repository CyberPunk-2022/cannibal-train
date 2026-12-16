"""
训练与验证一个 epoch；与数据格式、模型接口对接。
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models import batch_to_torchvision_targets
from src.utils import get_logger
from src.utils.train_env import is_debug_train_env, read_cuda_launch_blocking_str

# 默认同步。看板 / train.py 按 train.cuda_launch_blocking 注入 CVTRAIN_CUDA_LAUNCH_BLOCKING；
# 未设置时沿用默认「同步」。仍识别已弃用的 COTTON_CUDA_LAUNCH_BLOCKING。
_cuda_block = read_cuda_launch_blocking_str(default="1")
if _cuda_block in ("1", "true", "yes"):
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
else:
    os.environ["CUDA_LAUNCH_BLOCKING"] = "0"
logger = get_logger(__name__)

# 诊断模式：CVTRAIN_DEBUG=1（或已弃用的 COTTON_DEBUG_TRAIN）时在关键步骤打 trace
_DEBUG_TRAIN = is_debug_train_env()


def _trace(msg: str) -> None:
    if _DEBUG_TRAIN:
        ts = time.strftime("%H:%M:%S", time.localtime())
        print(f"[TRACE] {ts} {msg}", file=sys.stderr, flush=True)


def run_train_epoch(
        model: nn.Module,
        loader: DataLoader[dict[str, Any]],
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        *,
        image_size: tuple[int, int] = (640, 640),
        num_classes: int | None = None,
        amp: bool = True,
        grad_clip_norm: float | None = 0.1,
) -> dict[str, float]:
    """跑一个 epoch 训练，返回 loss 字典（各项取均值）。"""
    model.train()
    scaler = torch.amp.GradScaler("cuda") if amp and device.type == "cuda" else None
    total_loss = 0.0
    loss_components: dict[str, float] = {}
    n_batches = 0
    pbar = tqdm(
        loader,
        desc="Train",
        leave=True,
        unit="batch",
        ascii=True,
        ncols=120,
        dynamic_ncols=False,
        bar_format="{desc}: {percentage:3.0f}%|{bar:40}| {n:4d}/{total:4d} [{elapsed}<{remaining}, {rate_fmt}]{postfix}",
        postfix={"loss": "  0.0000"},
    )
    for batch in pbar:
        n = n_batches + 1
        _trace(f"batch_start {n}")
        images = batch["images"].to(device)
        _trace(f"batch_gpu {n}")
        targets = batch_to_torchvision_targets(
            images,
            batch["boxes"],
            batch["labels"],
            image_size=image_size,
            device=device,
            num_classes=num_classes,
        )
        optimizer.zero_grad(set_to_none=True)
        if amp and device.type == "cuda" and scaler is not None:
            with torch.amp.autocast("cuda"):
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
            _trace(f"batch_forward {n}")
            scaler.scale(loss).backward()
            _trace(f"batch_backward {n}")
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                _trace(f"batch_unscale {n}")
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                _trace(f"batch_clip {n}")
            scaler.step(optimizer)
            _trace(f"batch_opt_step {n}")
            scaler.update()
            _trace(f"batch_scaler_update {n}")
        else:
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            _trace(f"batch_forward {n}")
            loss.backward()
            _trace(f"batch_backward {n}")
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                _trace(f"batch_clip {n}")
            optimizer.step()
            _trace(f"batch_opt_step {n}")
        _trace(f"batch_step {n}")
        total_loss += loss.item()
        for k, v in loss_dict.items():
            loss_components[k] = loss_components.get(k, 0.0) + v.item()
        n_batches += 1
        pbar.set_postfix(loss=f"{loss.item():8.4f}", refresh=True)
        _trace(f"batch_done {n}")
    n = max(n_batches, 1)
    out = {"loss": total_loss / n}
    for k in loss_components:
        out[k] = loss_components[k] / n
    return out


def run_val_epoch(
        model: nn.Module,
        loader: DataLoader[dict[str, Any]],
        device: torch.device,
        *,
        image_size: tuple[int, int] = (640, 640),
        num_classes: int | None = None,
) -> float:
    """跑一个 epoch 验证，返回平均 loss（不反传）。
    torchvision 检测模型仅在 training 模式下传入 targets 时才返回 loss 字典，故此处用 train() 做前向以拿到 loss，不反传。
    """
    model.train()
    # Keep detection losses enabled without updating statistics on validation images.
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
    total_loss = 0.0
    n_batches = 0
    pbar = tqdm(
        loader,
        desc="Val",
        leave=True,
        unit="batch",
        ascii=True,
        ncols=120,
        dynamic_ncols=False,
        bar_format="{desc}: {percentage:3.0f}%|{bar:40}| {n:4d}/{total:4d} [{elapsed}<{remaining}, {rate_fmt}]{postfix}",
        postfix={"loss": "  0.0000"},
    )
    with torch.no_grad():
        for batch in pbar:
            images = batch["images"].to(device)
            targets = batch_to_torchvision_targets(
                images,
                batch["boxes"],
                batch["labels"],
                image_size=image_size,
                device=device,
                num_classes=num_classes,
            )
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            total_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():8.4f}", refresh=True)
    return total_loss / max(n_batches, 1)
