"""Spine-Axis Attention: axial (column-wise then row-wise) multi-head self-attention with layer scale."""
from __future__ import annotations

import torch
import torch.nn as nn


class SpineAxisAttention(nn.Module):
    """X' = X + g_h * MHSA_H(LN(DW(X) + X));  X'' = X' + g_w * MHSA_W(LN(X'))."""

    def __init__(self, channels: int, heads: int = 4, init: float = 1e-4):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels)
        self.ln_h, self.ln_w = nn.LayerNorm(channels), nn.LayerNorm(channels)
        self.attn_h = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.attn_w = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.gamma_h = nn.Parameter(torch.full((channels,), init))
        self.gamma_w = nn.Parameter(torch.full((channels,), init))

    @staticmethod
    def _axial(attn: nn.MultiheadAttention, x_cl: torch.Tensor, axis: str) -> torch.Tensor:
        """Self-attention along H (per column) or W (per row) for channel-last x (B,H,W,C)."""
        b, h, w, c = x_cl.shape
        if axis == "h":
            seq = x_cl.permute(0, 2, 1, 3).reshape(b * w, h, c)
        else:
            seq = x_cl.reshape(b * h, w, c)
        out, _ = attn(seq, seq, seq, need_weights=False)
        if axis == "h":
            return out.reshape(b, w, h, c).permute(0, 2, 1, 3)
        return out.reshape(b, h, w, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pos = (self.dw(x) + x).permute(0, 2, 3, 1)
        x_cl = x.permute(0, 2, 3, 1)
        x_cl = x_cl + self.gamma_h * self._axial(self.attn_h, self.ln_h(pos), "h")
        x_cl = x_cl + self.gamma_w * self._axial(self.attn_w, self.ln_w(x_cl), "w")
        return x_cl.permute(0, 3, 1, 2).contiguous()
