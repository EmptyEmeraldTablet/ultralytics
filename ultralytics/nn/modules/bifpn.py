# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""BiFPN fusion blocks adapted for YOLO feature fusion."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SeparableConvBlock(nn.Module):
    """Depthwise separable conv block with BN and SiLU."""

    def __init__(self, in_channels: int, out_channels: int | None = None):
        super().__init__()
        out_channels = out_channels or in_channels
        self.dw = nn.Conv2d(in_channels, in_channels, 3, 1, 1, groups=in_channels, bias=False)
        self.dw_bn = nn.BatchNorm2d(in_channels)
        self.pw = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.dw_bn(self.dw(x)))
        x = self.act(self.pw_bn(self.pw(x)))
        return x


class BiFPNFuse(nn.Module):
    """Weighted feature fusion for BiFPN nodes."""

    def __init__(self, c2: int, in_channels: list[int], eps: float = 1e-4):
        super().__init__()
        self.eps = eps
        self.align = nn.ModuleList(
            nn.Identity() if c == c2 else nn.Sequential(nn.Conv2d(c, c2, 1, 1, 0, bias=False), nn.BatchNorm2d(c2))
            for c in in_channels
        )
        self.weights = nn.Parameter(torch.ones(len(in_channels), dtype=torch.float32), requires_grad=True)
        self.conv = SeparableConvBlock(c2)

    def forward(self, x: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)):
            raise ValueError("BiFPNFuse expects a list/tuple of tensors.")
        if len(x) != len(self.align):
            raise ValueError("BiFPNFuse input count does not match configured channels.")

        feats = [align(xi) for align, xi in zip(self.align, x, strict=False)]
        w = F.relu(self.weights)
        w = w / (w.sum() + self.eps)
        out = sum(wi * fi for wi, fi in zip(w, feats, strict=False))
        return self.conv(out)

