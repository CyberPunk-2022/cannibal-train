"""
训练与验证一个 epoch；与数据格式、模型接口对接。
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

from src.models import batch_to_torchvision_targets
from src.utils import get_logger

# 同步执行：移除会导致 Windows 上训练卡住；保留则 GPU 利用率偏低但稳定
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
logger = get_logger(__name__)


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
    pbar = tqdm(loader, desc="Train", leave=True, unit="batch")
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
        optimizer.zero_grad(set_to_none=True)
        if amp and device.type == "cuda" and scaler is not None:
            with torch.amp.autocast("cuda"):
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
            scaler.scale(loss).backward()
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
        total_loss += loss.item()
        for k, v in loss_dict.items():
            loss_components[k] = loss_components.get(k, 0.0) + v.item()
        n_batches += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}", refresh=True)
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
    model.train()  # 保证 forward(images, targets) 返回 loss_dict 而非推理 list
    total_loss = 0.0
    n_batches = 0
    pbar = tqdm(loader, desc="Val", leave=True, unit="batch")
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
            pbar.set_postfix(loss=f"{loss.item():.4f}", refresh=True)
    return total_loss / max(n_batches, 1)
