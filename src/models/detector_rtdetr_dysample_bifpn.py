"""Shared RT-DETR adapter for DySample/BiFPN configurations with or without P2."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.ops import xywh2xyxy

from .modules.dysample_bifpn import register_ultralytics_modules

logger = logging.getLogger(__name__)
register_ultralytics_modules()


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _ultralytics_weights_dir() -> Path:
    d = _project_root() / "weights"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _resolve_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else _project_root() / p


class RTDETRDySampleBiFPNDetector(nn.Module):
    """Unified detector wrapper compatible with the existing training loop."""

    def __init__(
        self,
        num_classes: int,
        image_size: tuple[int, int] = (640, 640),
        *,
        model_yaml: str | Path = "src/models/ultralytics_yamls/rtdetr-dysample-bifpn.yaml",
        pretrained: bool = True,
        pretrained_from: str = "rtdetr-l",
        conf_thres: float = 0.05,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.image_size = tuple(image_size)
        self.model_yaml = str(_resolve_path(model_yaml))
        self.pretrained_from = pretrained_from
        self.conf_thres = float(conf_thres)

        self._model = self._create_model(pretrained)
        self._model.args = get_cfg()
        self._model.nc = self.num_classes

    def _create_model(self, pretrained: bool) -> nn.Module:
        fresh = RTDETRDetectionModel(cfg=self.model_yaml, nc=self.num_classes)
        if not pretrained:
            return fresh

        pt_path = _ultralytics_weights_dir() / f"{self.pretrained_from}.pt"
        pre = YOLO(str(pt_path)).model
        self._transfer_weights(pre, fresh)
        return fresh

    @staticmethod
    def _transfer_weights(src: nn.Module, dst: nn.Module) -> None:
        src_sd, dst_sd = src.state_dict(), dst.state_dict()
        n = 0
        for k, v in dst_sd.items():
            if k in src_sd and src_sd[k].shape == v.shape:
                dst_sd[k] = src_sd[k]
                n += 1
        dst.load_state_dict(dst_sd, strict=True)
        logger.info("Transferred %d/%d params from baseline RT-DETR", n, len(dst_sd))

    def forward(
        self,
        images: torch.Tensor,
        targets: list[dict[str, torch.Tensor]] | None = None,
    ) -> dict[str, torch.Tensor] | list[dict[str, Any]]:
        if targets is not None:
            return self._compute_loss(images, targets)
        return self._inference(images)

    def _to_ul_batch(
        self,
        images: torch.Tensor,
        targets: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        """
        Convert the existing training target format to Ultralytics RT-DETR.

        The project's batch_to_torchvision_targets() provides:
          - boxes: pixel-space xyxy in the resized image coordinates;
          - labels: 1-based IDs in [1, num_classes].

        Ultralytics RT-DETR requires:
          - bboxes: normalized cxcywh;
          - cls: 0-based IDs in [0, num_classes - 1].

        Keep the 1-based -> 0-based conversion here because the trainer
        currently calls batch_to_torchvision_targets() for all detectors.
        """
        h, w = images.shape[-2:]
        dev = images.device
        idx_parts: list[torch.Tensor] = []
        cls_parts: list[torch.Tensor] = []
        box_parts: list[torch.Tensor] = []

        if len(targets) != images.shape[0]:
            raise ValueError(
                f"Number of targets ({len(targets)}) does not match batch size ({images.shape[0]})"
            )

        for i, target in enumerate(targets):
            boxes = target["boxes"].to(device=dev, dtype=torch.float32)
            labels = target["labels"].to(device=dev, dtype=torch.long).reshape(-1)

            if boxes.ndim != 2 or boxes.shape[1] != 4:
                raise ValueError(
                    f"Image {i}: expected boxes shape [N, 4], got {tuple(boxes.shape)}"
                )
            n = boxes.shape[0]
            if labels.numel() != n:
                raise ValueError(f"Image {i}: boxes count {n} != labels count {labels.numel()}")
            if n == 0:
                continue

            if not torch.isfinite(boxes).all():
                raise ValueError(f"Image {i}: GT boxes contain NaN/Inf")

            # Input is pixel-space xyxy, NOT normalized xyxy.
            tol = 1e-4
            x1, y1, x2, y2 = boxes.unbind(dim=1)
            invalid = (
                (x1 < -tol)
                | (y1 < -tol)
                | (x2 > w + tol)
                | (y2 > h + tol)
                | (x2 <= x1)
                | (y2 <= y1)
            )
            if invalid.any():
                raise ValueError(
                    f"Image {i}: pixel xyxy GT boxes invalid for H={h}, W={w}; "
                    f"boxes={boxes[invalid].detach().cpu().tolist()}"
                )

            # The shared torchvision adapter adds one to 0-based dataset IDs.
            # Do not clamp invalid IDs: fail loudly rather than corrupt labels.
            if ((labels < 1) | (labels > self.num_classes)).any():
                raise ValueError(
                    f"Image {i}: expected 1-based labels in "
                    f"[1, {self.num_classes}], got {labels.unique().tolist()}"
                )
            labels_zero_based = labels - 1

            # Pixel xyxy -> normalized cxcywh for RT-DETR loss.
            xywh = torch.stack(
                (
                    (x1 + x2) / (2.0 * w),
                    (y1 + y2) / (2.0 * h),
                    (x2 - x1) / w,
                    (y2 - y1) / h,
                ),
                dim=1,
            ).clamp(0.0, 1.0)

            idx_parts.append(torch.full((n,), i, device=dev, dtype=torch.float32))
            cls_parts.append(labels_zero_based.float().unsqueeze(1))
            box_parts.append(xywh)

        if idx_parts:
            return {
                "img": images,
                "batch_idx": torch.cat(idx_parts, dim=0),
                "cls": torch.cat(cls_parts, dim=0),
                "bboxes": torch.cat(box_parts, dim=0),
            }

        return {
            "img": images,
            "batch_idx": torch.zeros((0,), device=dev, dtype=torch.float32),
            "cls": torch.zeros((0, 1), device=dev, dtype=torch.float32),
            "bboxes": torch.zeros((0, 4), device=dev, dtype=torch.float32),
        }

    def _compute_loss(
        self,
        images: torch.Tensor,
        targets: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        batch = self._to_ul_batch(images, targets)
        if not hasattr(self._model, "criterion") or self._model.criterion is None:
            self._model.criterion = self._model.init_criterion()

        result = self._model.loss(batch)
        loss = result[0] if isinstance(result, tuple) else result
        if loss.dim() > 0:
            loss = loss.sum()
        return {"loss": loss / images.shape[0]}

    @torch.no_grad()
    def _inference(self, images: torch.Tensor) -> list[dict[str, Any]]:
        preds = self._model.predict(images)
        pred = self._unwrap_pred(preds)

        nd = pred.shape[-1]
        bboxes_cxcywh, scores = pred.split((4, nd - 4), dim=-1)
        h, w = images.shape[2], images.shape[3]
        scale = torch.tensor([w, h, w, h], device=pred.device, dtype=pred.dtype)
        bboxes_xyxy = xywh2xyxy(bboxes_cxcywh * scale)

        out: list[dict[str, Any]] = []
        for i in range(bboxes_xyxy.shape[0]):
            max_scores, cls = scores[i].max(dim=-1)
            keep = max_scores >= self.conf_thres
            if keep.any():
                out.append(
                    {
                        "boxes": bboxes_xyxy[i][keep],
                        "scores": max_scores[keep],
                        "labels": cls[keep].to(torch.int64),
                    }
                )
            else:
                out.append(_empty_det(images.device))
        return out

    @staticmethod
    def _unwrap_pred(preds: Any) -> torch.Tensor:
        if isinstance(preds, torch.Tensor):
            return preds
        if isinstance(preds, (list, tuple)):
            for item in reversed(preds):
                if isinstance(item, torch.Tensor):
                    return item
            for item in preds:
                if isinstance(item, (list, tuple)):
                    for sub in reversed(item):
                        if isinstance(sub, torch.Tensor):
                            return sub
        raise TypeError(f"Unsupported RT-DETR prediction type: {type(preds)!r}")


def _empty_det(device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "boxes": torch.zeros(0, 4, device=device),
        "scores": torch.zeros(0, device=device),
        "labels": torch.zeros(0, dtype=torch.int64, device=device),
    }
