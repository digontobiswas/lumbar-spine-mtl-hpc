"""Pixel decoder: decoder features -> D-dim multi-scale memory + mask features; gradient scaling utility."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn


class _GradScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:  # noqa: D102
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):  # noqa: D102
        return grad * ctx.scale, None


def grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Identity forward, gradient multiplied by `scale` backward (0.0 == detach)."""
    if scale == 1.0:
        return x
    if scale == 0.0:
        return x.detach()
    return _GradScale.apply(x, scale)


def sine_position_encoding(b: int, h: int, w: int, dim: int, device, dtype=torch.float32) -> torch.Tensor:
    """2D sine/cosine positional encoding (B,dim,H,W); dim must be divisible by 4."""
    q = dim // 4
    freq = 1.0 / (10000.0 ** (torch.arange(q, device=device, dtype=torch.float32) / q))
    ys = torch.arange(h, device=device, dtype=torch.float32)[:, None] * freq[None]     # (H,q)
    xs = torch.arange(w, device=device, dtype=torch.float32)[:, None] * freq[None]     # (W,q)
    py = torch.cat([ys.sin(), ys.cos()], -1)[:, None, :].expand(h, w, 2 * q)
    px = torch.cat([xs.sin(), xs.cos()], -1)[None, :, :].expand(h, w, 2 * q)
    pos = torch.cat([py, px], -1).permute(2, 0, 1)
    return pos[None].expand(b, -1, -1, -1).to(dtype)


def _gn(dim: int) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(dim, 32), dim)


class PixelDecoder(nn.Module):
    """1x1 conv + GroupNorm projection of d3/d2/d1 to D (+ sine positions) and mask features from d1 (1/2 res).

    Judgement call: d0 is not projected - neither the memory ([d3,d2,d1]) nor the 1/2-res mask features use it.
    """

    def __init__(self, chans: Dict[str, int], dim: int, scales: Sequence[str] = ("d3", "d2", "d1")):
        super().__init__()
        self.scales = list(scales)
        self.dim = dim
        self.proj = nn.ModuleDict({n: nn.Sequential(nn.Conv2d(chans[n], dim, 1), _gn(dim)) for n in self.scales})
        self.mask_proj = nn.Sequential(nn.Conv2d(chans["d1"], dim, 1), _gn(dim), nn.ReLU(inplace=True),
                                       nn.Conv2d(dim, dim, 1))

    def forward(self, feats: Dict[str, torch.Tensor]) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        """(memory = [(feat (B,D,h,w), pos (B,D,h,w)) per scale], mask_features (B,D,H/2,W/2))."""
        memory = []
        for n in self.scales:
            f = self.proj[n](feats[n])
            memory.append((f, sine_position_encoding(f.shape[0], f.shape[2], f.shape[3], self.dim, f.device, f.dtype)))
        return memory, self.mask_proj(feats["d1"])
