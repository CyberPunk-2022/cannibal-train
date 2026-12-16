"""
DySample + BiFPN helper modules for an Ultralytics RT-DETR variant.

This file is additive: put it in src/models/modules/ and import it once before
RTDETRDetectionModel parses the YAML. It does not modify ultralytics source code.
"""

from __future__ import annotations


import torch
import torch.nn as nn
import torch.nn.functional as F


class DySample(nn.Module):
    def __init__(self, scale: int = 2, groups: int = 1, channels: int = 256) -> None:
        super().__init__()
        self.scale = int(scale)
        self.groups = int(groups)

        out_channels = 2 * self.groups * self.scale * self.scale

        self.offset = nn.Conv2d(channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.scope = nn.Conv2d(channels, out_channels, kernel_size=1, stride=1, padding=0)

        nn.init.normal_(self.offset.weight, std=0.001)
        nn.init.constant_(self.offset.bias, 0.0)
        nn.init.constant_(self.scope.weight, 0.0)
        nn.init.constant_(self.scope.bias, -2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        s = self.scale
        g = self.groups

        if c != self.offset.in_channels:
            return F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)

        offset = self.offset(x) * self.scope(x).sigmoid() * 0.25
        offset = F.pixel_shuffle(offset, s)
        offset = offset.view(b, g, 2, h * s, w * s)

        yy, xx = torch.meshgrid(
            torch.arange(h * s, device=x.device, dtype=x.dtype),
            torch.arange(w * s, device=x.device, dtype=x.dtype),
            indexing="ij",
        )

        base_x = (xx + 0.5) / s - 0.5
        base_y = (yy + 0.5) / s - 0.5
        base = torch.stack((base_x, base_y), dim=0).view(1, 1, 2, h * s, w * s)

        coord = base + offset
        coord_x = coord[:, :, 0] / max(w - 1, 1) * 2 - 1
        coord_y = coord[:, :, 1] / max(h - 1, 1) * 2 - 1

        grid = torch.stack((coord_x, coord_y), dim=-1).view(b * g, h * s, w * s, 2)
        x = x.view(b * g, c // g, h, w)

        return F.grid_sample(
            x,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).view(b, c, h * s, w * s)


class BiFPNAdd(nn.Module):
    def __init__(self, n: int = 2, channels: int = 256, eps: float = 1e-4):
        super().__init__()
        self.n = n
        self.channels = channels
        self.eps = eps
        self.w = nn.Parameter(torch.ones(n, dtype=torch.float32))

    def forward(self, x):
        xs = torch.chunk(x, self.n, dim=1)

        w = F.relu(self.w)
        w = w / (w.sum() + self.eps)

        xs = [w[i] * xs[i] for i in range(self.n)]

        return torch.cat(xs, dim=1)


def register_ultralytics_modules() -> None:
    """Expose custom modules to ultralytics YAML parser without editing site-packages."""
    import ultralytics.nn.tasks as tasks

    tasks.DySample = DySample
    tasks.BiFPNAdd = BiFPNAdd
    tasks.DySampleV2 = DySampleV2
    tasks.BiFPNFuseV2 = BiFPNFuseV2


class DySampleV2(nn.Module):
    """Learnable 2x sampling; zero offsets exactly match bilinear upsampling.

    Use align_corners=False consistently, explicit input-channel checks,
    and normalized sampling coordinates for every spatial dimension.
    """

    def __init__(self, scale: int = 2, groups: int = 1, channels: int = 256) -> None:
        super().__init__()
        self.scale = int(scale)
        self.groups = int(groups)
        self.channels = int(channels)
        if self.scale < 1 or self.groups < 1 or self.channels % self.groups:
            raise ValueError("Invalid scale/groups/channels for DySampleV2")
        n = 2 * self.groups * self.scale**2
        self.offset = nn.Conv2d(self.channels, n, 1)
        self.scope = nn.Conv2d(self.channels, n, 1)
        nn.init.normal_(self.offset.weight, 0.0, 0.001)
        nn.init.zeros_(self.offset.bias)
        nn.init.zeros_(self.scope.weight)
        nn.init.constant_(self.scope.bias, -2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"DySampleV2 expects BCHW, C={self.channels}, got {tuple(x.shape)}")
        b, c, h, w = x.shape
        s, g = self.scale, self.groups
        offsets = F.pixel_shuffle(self.offset(x) * self.scope(x).sigmoid() * 0.25, s).reshape(
            b, g, 2, h * s, w * s
        )
        # align_corners=False coordinates use pixel centers:
        # output center (j + 0.5) / s in the input image's [0, W] space.
        yy, xx = torch.meshgrid(
            torch.arange(h * s, device=x.device, dtype=x.dtype),
            torch.arange(w * s, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        nx = (xx + 0.5) * (2.0 / (w * s)) - 1.0
        ny = (yy + 0.5) * (2.0 / (h * s)) - 1.0
        base = torch.stack((nx, ny), dim=0).reshape(1, 1, 2, h * s, w * s)
        offsets = offsets * x.new_tensor([2.0 / w, 2.0 / h]).reshape(1, 1, 2, 1, 1)
        grid = (base + offsets).permute(0, 1, 3, 4, 2)
        grid = grid.reshape(b * g, h * s, w * s, 2)
        sampled = F.grid_sample(
            x.reshape(b * g, c // g, h, w),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        return sampled.reshape(b, c, h * s, w * s)


class BiFPNFuseV2(nn.Module):
    """Shape-preserving weighted cross-branch fusion (BiFPN-inspired).

    The Ultralytics parser currently infers 512 channels after Concat.
    Real weighted sum would yield 256 and break the downstream RepC3.
    Instead, we mix two 256-channel inputs *within* a 512-channel output.
    This is explicitly NOT canonical 256-channel BiFPN Add.

    Small initial gate preserves most of the original two-branch information,
    while allowing gradient-driven weighted feature exchange.
    """

    def __init__(self, n: int = 2, channels: int = 256, eps: float = 1e-4):
        super().__init__()
        if int(n) != 2 or int(channels) < 1:
            raise ValueError("BiFPNFuseV2 requires two equal-channel branches")
        self.n = 2
        self.channels = int(channels)
        self.eps = float(eps)
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32))
        self.mix_logit = nn.Parameter(torch.tensor(-2.1972246))  # sigmoid ~ 0.10

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 2 * self.channels:
            raise ValueError(
                f"BiFPNFuseV2 expects BCHW, C={2 * self.channels}, got {tuple(x.shape)}"
            )
        x1, x2 = x.split(self.channels, dim=1)
        weights = F.relu(self.w)
        weights = weights / (weights.sum() + self.eps)
        fused = weights[0].to(x.dtype) * x1 + weights[1].to(x.dtype) * x2
        gate = torch.sigmoid(self.mix_logit).to(dtype=x.dtype)
        return torch.cat(
            (x1 + gate * (fused - x1), x2 + gate * (fused - x2)),
            dim=1,
        )


register_ultralytics_modules()
