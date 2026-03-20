# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""SimAM attention module."""

from __future__ import annotations

import torch
import torch.nn as nn


class SimAM(nn.Module):
    """SimAM: A parameter-free attention module."""

    def __init__(self, channels: int | None = None, e_lambda: float = 1e-4):
        super().__init__()
        self.activation = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        n = h * w - 1
        x_minus_mu_square = (x - x.mean(dim=(2, 3), keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=(2, 3), keepdim=True) / n + self.e_lambda)) + 0.5
        return x * self.activation(y)
