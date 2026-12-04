"""Conv building blocks: conv-IN-LeakyReLU and residual blocks."""
from __future__ import annotations

import torch
import torch.nn as nn


def norm(c: int) -> nn.Module:
    """Instance norm with affine parameters."""
    return nn.InstanceNorm2d(c, affine=True)


class ConvNormAct(nn.Sequential):
    """conv3x3 - InstanceNorm - LeakyReLU(0.01)."""

    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), norm(cout), nn.LeakyReLU(0.01, inplace=True))


class ResBlock(nn.Module):
    """conv-IN-act-(dropout)-conv-IN + identity (1x1 conv if channels differ), then LeakyReLU."""

    def __init__(self, cin: int, cout: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
        self.n1 = norm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = norm(cout)
        self.act = nn.LeakyReLU(0.01, inplace=False)
        # Judgement call: the optional dropout sits between the two convolutions of the block.
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.skip = None if cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), norm(cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.n1(self.conv1(x))))
        h = self.n2(self.conv2(h))
        return self.act(h + (x if self.skip is None else self.skip(x)))
