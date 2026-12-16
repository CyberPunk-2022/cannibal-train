"""Lightweight residual dynamic snake sampling for axis-aligned detection.
Adapted from the idea of ICCV 2023 Dynamic Snake Convolution, not a verbatim
reproduction of its segmentation network or topological loss.
"""

import torch
from torch import nn
from torch.nn import functional as F


class DynamicSnakeConv(nn.Module):
    """One direction, cumulative perpendicular offsets, K samples per pixel."""

    def __init__(self, channels, kernel_size=9, direction="horizontal", extend_scope=1.0):
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd and >= 3")
        if direction not in {"horizontal", "vertical"}:
            raise ValueError("Invalid snake direction")
        if extend_scope <= 0:
            raise ValueError("extend_scope must be positive")
        self.k = int(kernel_size)
        self.direction = direction
        self.extend_scope = float(extend_scope)
        self.offset = nn.Conv2d(channels, self.k - 1, 3, padding=1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.aggregate = nn.Conv2d(channels, channels, (1, self.k), stride=(1, self.k), bias=False)
        self.norm = nn.GroupNorm(8 if channels % 8 == 0 else 1, channels)
        self.act = nn.SiLU()

    def cumulative_offsets(self, raw):
        # The center stays fixed; each successive sample depends on the
        # preceding offset. No detach or in-place writes break the gradient.
        r = self.k // 2
        delta = raw.float().tanh() * self.extend_scope
        left = delta[:, :r].flip(1).cumsum(1).flip(1)
        right = delta[:, r:].cumsum(1)
        center = torch.zeros_like(delta[:, :1])
        return torch.cat((left, center, right), dim=1)

    def forward(self, x):
        b, c, h, w = x.shape
        raw = self.offset(x)
        # Grid generation and interpolation in FP32 are stable under AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            d = self.cumulative_offsets(raw).permute(0, 2, 3, 1)
            yy = torch.arange(h, device=x.device, dtype=torch.float32).view(1, h, 1, 1)
            xx = torch.arange(w, device=x.device, dtype=torch.float32).view(1, 1, w, 1)
            t = torch.arange(
                -(self.k // 2), self.k // 2 + 1, device=x.device, dtype=torch.float32
            ).view(1, 1, 1, self.k)
            if self.direction == "horizontal":
                sx = (xx + t).expand(b, h, w, self.k)
                sy = yy + d
            else:
                sx = xx + d
                sy = (yy + t).expand(b, h, w, self.k)
            gx = 2.0 * (sx + 0.5) / w - 1.0
            gy = 2.0 * (sy + 0.5) / h - 1.0
            grid = torch.stack((gx, gy), dim=-1).reshape(b, h, w * self.k, 2)
            samples = F.grid_sample(
                x.float(), grid, mode="bilinear", padding_mode="border", align_corners=False
            )
        # Both directions pack K samples on the last axis; this convolution
        # learns the K sample weights without changing H or W.
        y = self.aggregate(samples.to(x.dtype))
        return self.act(self.norm(y))


class DSConvResidual(nn.Module):
    """P3 residual enhancement with two snake directions and fixed output width."""

    def __init__(
        self, channels=256, branch_channels=64, kernel_size=9, extend_scope=1.0, residual_init=0.1
    ):
        super().__init__()
        if channels <= 0 or branch_channels <= 0:
            raise ValueError("Invalid DSConv channel count")
        self.channels = int(channels)
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, branch_channels, 1, bias=False),
            nn.GroupNorm(8 if branch_channels % 8 == 0 else 1, branch_channels),
            nn.SiLU(),
        )
        self.horizontal = DynamicSnakeConv(branch_channels, kernel_size, "horizontal", extend_scope)
        self.vertical = DynamicSnakeConv(branch_channels, kernel_size, "vertical", extend_scope)
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * branch_channels, channels, 1, bias=False),
            nn.GroupNorm(8 if channels % 8 == 0 else 1, channels),
        )
        self.alpha = nn.Parameter(torch.tensor(float(residual_init)))

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"DSConvResidual expected {self.channels} channels: {x.shape}")
        z = self.reduce(x)
        y = self.fuse(torch.cat((self.horizontal(z), self.vertical(z)), dim=1))
        return x + self.alpha.to(y.dtype) * y


class LayerWithDSConv(nn.Module):
    """Preserve Ultralytics routing metadata and original projection."""

    def __init__(self, original, enhancement):
        super().__init__()
        self.original = original
        self.enhancement = enhancement
        for attr in ("i", "f", "type", "np", "save", "stride"):
            if hasattr(original, attr):
                setattr(self, attr, getattr(original, attr))
        self.type = "LayerWithDSConv"
        self.np = sum(p.numel() for p in self.parameters())

    def forward(self, x):
        return self.enhancement(self.original(x))
