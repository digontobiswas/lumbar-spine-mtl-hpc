"""Disc-Token Feedback (DTF): inject disc tokens back into the full-resolution decoder features."""
from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import norm


def _branch(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, 1, 1, bias=False), norm(c_out), nn.LeakyReLU(0.01),
                         nn.Conv2d(c_out, c_out, 3, 1, 1))


class DiscTokenFeedback(nn.Module):
    """E = sum_k m_k W t_k;  F' = F + sigmoid(g([F,E])) * h([F,E]);  refined logits = 1x1 conv(F')."""

    def __init__(self, c_feat: int, dim: int, n_classes: int, zero: bool = False):
        super().__init__()
        self.zero = zero
        self.proj = nn.Linear(dim, c_feat)
        self.gate, self.delta = _branch(2 * c_feat, c_feat), _branch(2 * c_feat, c_feat)
        self.out = nn.Conv2d(c_feat, n_classes, 1)

    @staticmethod
    def normalise_regions(soft: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Mask padded discs and rescale so that overlapping discs sum to at most 1 per pixel."""
        m = soft * valid[:, :, None, None].to(soft.dtype)
        return m / m.sum(1, keepdim=True).clamp(min=1.0)

    def forward(self, f0: torch.Tensor, tokens: torch.Tensor, soft: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Returns refined logits (B,n_classes,H,W). `soft` = p_hat * dilated region, (B,D,H,W)."""
        if self.zero:
            e = torch.zeros_like(f0)
        else:
            m = self.normalise_regions(soft.float(), valid)
            with torch.autocast(device_type=f0.device.type, enabled=False):  # keep the feedback sum in fp32
                e = torch.einsum("bdhw,bdc->bchw", m, self.proj(tokens.float())).to(f0.dtype)
        fe = torch.cat([f0, e], dim=1)
        refined = f0 + torch.sigmoid(self.gate(fe)) * self.delta(fe)
        return self.out(refined)
