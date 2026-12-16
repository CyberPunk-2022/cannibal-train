"""Independent normalized weighted-sum fusion variant.
Native Conv declarations give the stock Ultralytics parser correct c2=256.
Those declarations are replaced before pretrained transfer or any real forward.
"""

import logging
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics import YOLO
from ultralytics.nn.tasks import RTDETRDetectionModel
from .detector_rtdetr_dysample_bifpn_ema import RTDETRDySampleBiFPNEMADetector
from .detector_rtdetr_dysample_bifpn import _ultralytics_weights_dir

logger = logging.getLogger(__name__)


class BiFPNWeightedSum(nn.Module):
    def __init__(self, n=2, channels=256, eps=1e-4):
        super().__init__()
        self.n, self.channels, self.eps = n, channels, eps
        self.w = nn.Parameter(torch.ones(n, dtype=torch.float32))

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.n * self.channels:
            raise ValueError(
                f"Expected BCHW with {self.n * self.channels} channels, got {tuple(x.shape)}"
            )
        weights = F.relu(self.w.float())
        weights = (weights / (weights.sum() + self.eps)).to(x.dtype)
        parts = x.split(self.channels, dim=1)
        return sum(w * t for w, t in zip(weights, parts))


class RTDETRBiFPNSumEMADetector(RTDETRDySampleBiFPNEMADetector):
    def __init__(self, *args, fusion_sum=True, transfer_policy="backbone_only", **kwargs):
        self.fusion_sum = bool(fusion_sum)
        self.transfer_policy = transfer_policy
        if transfer_policy not in {"backbone_only", "legacy"}:
            raise ValueError("Unknown transfer policy")
        super().__init__(*args, **kwargs)

    def _create_model(self, pretrained):
        fresh = RTDETRDetectionModel(cfg=self.model_yaml, nc=self.num_classes)
        if self.fusion_sum:
            for i in (17, 21, 25, 29):
                previous = fresh.model[i]
                if previous.__class__.__name__ != "Conv":
                    raise RuntimeError(f"Layer {i} is not the expected channel declaration")
                if previous.conv.in_channels != 512 or previous.conv.out_channels != 256:
                    raise RuntimeError(f"Layer {i} has unexpected channel declaration")
                new = BiFPNWeightedSum()
                for attr in ("i", "f", "type", "np"):
                    setattr(new, attr, getattr(previous, attr))
                new.type = "BiFPNWeightedSum"
                new.np = sum(p.numel() for p in new.parameters())
                fresh.model[i] = new
                # Check the actual RepC3 branch projections, not just the YAML.
                rep = fresh.model[i + 1]
                if rep.cv1.conv.in_channels != 256 or rep.cv2.conv.in_channels != 256:
                    raise RuntimeError(f"RepC3 {i + 1} was not parsed with 256 input channels")
        if pretrained:
            pre = YOLO(str(_ultralytics_weights_dir() / f"{self.pretrained_from}.pt")).model
            if self.transfer_policy == "legacy":
                self._transfer_weights(pre, fresh)
            else:
                src, dst = pre.state_dict(), fresh.state_dict()
                matched = {}
                for k, v in dst.items():
                    parts = k.split(".")
                    if (
                        len(parts) > 2
                        and parts[0] == "model"
                        and parts[1].isdigit()
                        and int(parts[1]) < 10
                    ):
                        if k in src and src[k].shape == v.shape:
                            matched[k] = src[k]
                if not matched:
                    raise RuntimeError("No matching backbone state tensors")
                for i in range(10):
                    if type(pre.model[i]) is not type(fresh.model[i]):
                        raise RuntimeError(f"Backbone module mismatch at layer {i}")
                fresh.load_state_dict(matched, strict=False)
                logger.info(
                    "Backbone-only transfer: %d/%d state entries; neck/decoder freshly initialized",
                    len(matched),
                    len(dst),
                )
        return fresh
