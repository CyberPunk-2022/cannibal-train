"""
Ultralytics 目标检测模型封装（YOLOv8 / RT-DETR），对齐 TorchVisionDetector 的统一接口。

训练使用 PyTorch 原生循环（非 ultralytics trainer），通过 ultralytics 内置 loss 计算。
targets 格式与 TorchVisionDetector 完全一致：pixel xyxy boxes + 1-indexed labels，
内部自动转换为 ultralytics 所需的 normalized xywh + 0-indexed 格式。

预训练权重下载目录：项目根目录下的 weights/，不再使用当前工作目录。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# 预训练 .pt 存放目录（项目根/weights），避免堆在根目录
def _ultralytics_weights_dir() -> Path:
    root = Path(__file__).resolve().parent.parent.parent
    d = root / "weights"
    d.mkdir(parents=True, exist_ok=True)
    return d


class UltralyticsDetector(nn.Module):
    """
    封装 ultralytics 检测模型，统一接口：
    - 训练：forward(images, targets) -> dict[str, Tensor]  (可反传)
    - 推理：forward(images) -> list[dict]，含 boxes (xyxy pixel)、scores、labels (0-indexed)
    """

    model_name: str
    num_classes: int
    image_size: tuple[int, int]

    def __init__(
        self,
        num_classes: int,
        image_size: tuple[int, int] = (640, 640),
        *,
        model_name: str = "yolov8s",
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes
        self.image_size = image_size
        self._is_rtdetr = "rtdetr" in model_name.lower()

        det_model = self._create_model(model_name, num_classes, pretrained)

        from ultralytics.cfg import get_cfg
        det_model.args = get_cfg()

        if not hasattr(det_model, "nc"):
            det_model.nc = num_classes

        self._model = det_model

    # ------------------------------------------------------------------ #
    # model construction helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _create_model(name: str, nc: int, pretrained: bool) -> nn.Module:
        from ultralytics import YOLO

        if pretrained:
            pt_path = _ultralytics_weights_dir() / f"{name}.pt"
            pre = YOLO(str(pt_path))
            pre_nc = getattr(pre.model, "nc", None) or pre.model.yaml.get("nc", 80)
            if pre_nc == nc:
                return pre.model
            fresh = UltralyticsDetector._build_from_yaml(name, nc)
            UltralyticsDetector._transfer_weights(pre.model, fresh, nc)
            return fresh
        return UltralyticsDetector._build_from_yaml(name, nc)

    @staticmethod
    def _build_from_yaml(name: str, nc: int) -> nn.Module:
        if "rtdetr" in name.lower():
            from ultralytics.nn.tasks import RTDETRDetectionModel
            return RTDETRDetectionModel(cfg=f"{name}.yaml", nc=nc)
        from ultralytics.nn.tasks import DetectionModel
        return DetectionModel(cfg=f"{name}.yaml", nc=nc)

    @staticmethod
    def _transfer_weights(src: nn.Module, dst: nn.Module, nc: int = 0) -> None:
        """Transfer matching weights (backbone/neck) from pretrained to fresh model."""
        src_sd, dst_sd = src.state_dict(), dst.state_dict()
        n = 0
        for k in dst_sd:
            if k in src_sd and src_sd[k].shape == dst_sd[k].shape:
                dst_sd[k] = src_sd[k]
                n += 1
        dst.load_state_dict(dst_sd)
        logger.info(
            "Transferred %d/%d pretrained params (head rebuilt for nc=%d)",
            n, len(dst_sd), nc,
        )

    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #

    def forward(
        self,
        images: torch.Tensor,
        targets: list[dict[str, torch.Tensor]] | None = None,
    ) -> dict[str, torch.Tensor] | list[dict[str, Any]]:
        if targets is not None:
            return self._compute_loss(images, targets)
        return self._inference(images)

    # ------------------------------------------------------------------ #
    # training: target conversion + loss
    # ------------------------------------------------------------------ #

    def _to_ul_batch(
        self,
        images: torch.Tensor,
        targets: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        """Convert torchvision-style targets (pixel xyxy, 1-indexed) to ultralytics batch."""
        h, w = self.image_size
        dev = images.device
        idx_parts: list[torch.Tensor] = []
        cls_parts: list[torch.Tensor] = []
        box_parts: list[torch.Tensor] = []

        for i, t in enumerate(targets):
            boxes, labels = t["boxes"], t["labels"]
            n = boxes.shape[0]
            if n == 0:
                continue
            x1, y1, x2, y2 = boxes.unbind(1)
            xywh = torch.stack(
                [((x1 + x2) / 2) / w, ((y1 + y2) / 2) / h,
                 (x2 - x1) / w, (y2 - y1) / h],
                dim=1,
            )
            idx_parts.append(torch.full((n,), i, device=dev, dtype=torch.float32))
            cls_parts.append((labels - 1).clamp(min=0).float().unsqueeze(1))
            box_parts.append(xywh)

        if idx_parts:
            return {
                "img": images,
                "batch_idx": torch.cat(idx_parts),
                "cls": torch.cat(cls_parts),
                "bboxes": torch.cat(box_parts),
            }
        return {
            "img": images,
            "batch_idx": torch.zeros(0, device=dev),
            "cls": torch.zeros(0, 1, device=dev),
            "bboxes": torch.zeros(0, 4, device=dev),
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

        if isinstance(result, tuple):
            total_loss = result[0]
        else:
            total_loss = result

        if total_loss.dim() > 0:
            total_loss = total_loss.sum()

        return {"loss": total_loss / images.shape[0]}

    # ------------------------------------------------------------------ #
    # inference: predict + postprocess
    # ------------------------------------------------------------------ #

    def _inference(self, images: torch.Tensor) -> list[dict[str, Any]]:
        preds = self._model.predict(images)
        if self._is_rtdetr:
            return self._post_rtdetr(preds, images)
        return self._post_yolo(preds, images)

    def _post_yolo(
        self, preds: Any, images: torch.Tensor,
    ) -> list[dict[str, Any]]:
        from ultralytics.utils.nms import non_max_suppression

        dets = non_max_suppression(
            preds, conf_thres=0.05, iou_thres=0.45, nc=self.num_classes,
        )
        out: list[dict[str, Any]] = []
        for d in dets:
            if d is not None and len(d):
                out.append({
                    "boxes": d[:, :4],
                    "scores": d[:, 4],
                    "labels": d[:, 5].to(torch.int64),
                })
            else:
                out.append(_empty_det(images.device))
        return out

    def _post_rtdetr(
        self, preds: Any, images: torch.Tensor,
    ) -> list[dict[str, Any]]:
        from ultralytics.utils.ops import xywh2xyxy

        if isinstance(preds, (list, tuple)):
            pred = preds[0] if len(preds) == 1 else preds[-1]
            if not isinstance(pred, torch.Tensor):
                pred = preds[0]
        else:
            pred = preds

        nd = pred.shape[-1]
        bboxes_cxcywh, scores = pred.split((4, nd - 4), dim=-1)

        h, w = images.shape[2], images.shape[3]
        scale = torch.tensor([w, h, w, h], device=pred.device, dtype=pred.dtype)
        bboxes_xyxy = xywh2xyxy(bboxes_cxcywh * scale)

        out: list[dict[str, Any]] = []
        for i in range(bboxes_xyxy.shape[0]):
            max_scores, cls = scores[i].max(dim=-1)
            mask = max_scores > 0.05
            if mask.any():
                out.append({
                    "boxes": bboxes_xyxy[i][mask],
                    "scores": max_scores[mask],
                    "labels": cls[mask].to(torch.int64),
                })
            else:
                out.append(_empty_det(images.device))
        return out


def _empty_det(device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "boxes": torch.zeros(0, 4, device=device),
        "scores": torch.zeros(0, device=device),
        "labels": torch.zeros(0, dtype=torch.int64, device=device),
    }
