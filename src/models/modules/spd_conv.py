"""Space-to-Depth downsampling followed by stride-1 convolution."""

from torch import nn
from ultralytics.nn.modules.conv import Conv


class SPDConv(nn.Module):
    def __init__(self, c1, c2, kernel_size=3, scale=2):

        super().__init__()

        if scale != 2:
            raise ValueError("This implementation requires scale=2")

        self.c1 = int(c1)
        self.c2 = int(c2)
        self.scale = int(scale)

        self.spd = nn.PixelUnshuffle(self.scale)

        self.conv = Conv(self.c1 * self.scale**2, self.c2, k=kernel_size, s=1)

    def forward(self, x):

        if x.ndim != 4:
            raise ValueError(f"Expected BCHW input, got {x.shape}")

        b, c, h, w = x.shape

        if c != self.c1:
            raise ValueError(f"Expected {self.c1} channels, got {c}")

        if h % self.scale != 0 or w % self.scale != 0:
            raise ValueError(f"SPD input size must be divisible by {self.scale}: {x.shape}")

        x = self.spd(x)
        x = self.conv(x)

        return x
