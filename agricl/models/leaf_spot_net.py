"""Three-class version of the big lesion model: background, healthy leaf, disease spots (notebook 12).

LesionSAM2UNet answers at a quarter of the photo's size, which blurs spots of a few pixels. Here its last
features are enlarged step by step together with features taken from the photo itself at half and full size.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.GELU(),
    )


def _up(x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, size=like.shape[-2:], mode="bilinear", align_corners=False)


class LeafSpotNet(nn.Module):
    """base: a LesionSAM2UNet (its one-class heads are not used). Returns (full-size logits, two
    coarse ones)."""

    def __init__(self, base: nn.Module, classes: int = 3) -> None:
        super().__init__()
        self.base = base
        for head in (base.side1, base.side2, base.head):
            for p in head.parameters():
                p.requires_grad = False
        self.fine1 = _conv(3, 16)
        self.fine2 = _conv(16, 32, stride=2)
        self.join_half = _conv(64 + 32, 48)
        self.join_full = _conv(48 + 16, 32)
        self.head = nn.Conv2d(32, classes, 1)
        self.coarse1, self.coarse2 = nn.Conv2d(64, classes, 1), nn.Conv2d(64, classes, 1)

    def forward(self, x):
        b = self.base
        x1, x2, x3, x4 = b.encoder(x)
        x1, x2, x3, x4 = b.rfb1(x1), b.rfb2(x2), b.rfb3(x3), b.rfb4(x4)
        d2 = b.up2(b.up1(x4, x3), x2)  # /8
        d1 = b.up3(d2, x1)  # /4
        full = self.fine1(x)
        half = self.fine2(full)
        h = self.join_half(torch.cat([_up(d1, half), half], 1))
        f = self.join_full(torch.cat([_up(h, full), full], 1))
        return self.head(f), _up(self.coarse1(d1), x), _up(self.coarse2(d2), x)
