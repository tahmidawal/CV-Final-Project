"""
DelightingNet — V8 stage-2 model.

Takes V7's geometrically-correct-but-shaded dewarped output and produces
the flat-lit, sharp version. Small UNet (~5M params).

V8 = (V7 frozen) -> inverse warp -> DelightingNet -> flat-lit output.

The point of having V7 frozen and V8 separate is:
  - V7 already does geometry at 80% of the empirical UV-only ceiling.
  - The remaining 20% gap is photometric (shadows baked into renders).
  - V8 only needs to learn delighting + sharpening, not geometry.
  - Inverse-warp pre-stage gives V8 a clean (no-hole) input.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.conv = ConvBlock(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class DelightingNet(nn.Module):
    """Small UNet that maps shaded dewarp -> flat-lit dewarp.

    Residual skip from input is added before the final sigmoid so the network
    starts as approximately identity (output ~= input clamped to [0,1]).
    """

    def __init__(self, base: int = 32):
        super().__init__()
        self.enc1 = ConvBlock(3, base)         # 448
        self.enc2 = ConvBlock(base, base * 2)  # 224
        self.enc3 = ConvBlock(base * 2, base * 4)  # 112
        self.enc4 = ConvBlock(base * 4, base * 8)  # 56
        self.bottle = ConvBlock(base * 8, base * 16)  # 28

        self.dec4 = UpBlock(base * 16, base * 8, base * 8)
        self.dec3 = UpBlock(base * 8, base * 4, base * 4)
        self.dec2 = UpBlock(base * 4, base * 2, base * 2)
        self.dec1 = UpBlock(base * 2, base, base)

        self.head = nn.Conv2d(base, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 3, H, W] in [0, 1]. Returns same shape, in [0, 1]."""
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        e4 = self.enc4(F.avg_pool2d(e3, 2))
        b = self.bottle(F.avg_pool2d(e4, 2))

        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)

        delta = self.head(d1)  # zero-init -> initial output == input
        return (x + delta).clamp(0.0, 1.0)


if __name__ == "__main__":
    m = DelightingNet(base=32)
    n = sum(p.numel() for p in m.parameters())
    x = torch.randn(2, 3, 448, 448).clamp(0, 1)
    y = m(x)
    print(f"DelightingNet params={n/1e6:.2f}M  in={tuple(x.shape)} out={tuple(y.shape)}")
    print(f"initial |out - in| max = {(y - x).abs().max().item():.6f} (should be ~0)")
