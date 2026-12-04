"""DiscFormer: per-disc pooled multi-scale tokens, a small transformer, and the clinical heads."""
from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class DiscFormer(nn.Module):
    """Tokens t_k = MLP([c_k, q_k] over scales) + phi(centroid); optional transformer; heads per disc token."""

    def __init__(self, feat_ch: Dict[str, int], scales: Sequence[str], dim: int = 256, depth: int = 2,
                 heads: int = 4, use_ring: bool = True, relational: bool = True, n_levels: int = 7,
                 dropout: float = 0.1):
        super().__init__()
        self.scales, self.use_ring, self.relational, self.dim = list(scales), use_ring, relational, dim
        in_dim = sum(feat_ch[s] for s in self.scales) * (2 if use_ring else 1)
        self.token_mlp = _mlp(in_dim, dim, dim)
        self.pos_mlp = _mlp(2, 64, dim)
        self.global_mlp = _mlp(feat_ch["b"], dim, dim)
        if relational:
            layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        else:
            self.encoder = _mlp(dim, 2 * dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.head_path = nn.Linear(dim, 7)
        self.head_corn = nn.Linear(dim, 4)
        self.head_level = nn.Linear(dim, n_levels)

    @staticmethod
    def _pool(feat: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """sum_x w F / (sum_x w + eps): weights (B,D,H,W) already at the feature scale -> (B,D,C)."""
        w = weights.float()
        with torch.autocast(device_type=feat.device.type, enabled=False):  # keep pooling in fp32
            num = torch.einsum("bdhw,bchw->bdc", w, feat.float())
            return num / (w.sum((2, 3))[..., None] + EPS)

    def pool_tokens(self, feats: Dict[str, torch.Tensor], weights: torch.Tensor, rings: torch.Tensor) -> torch.Tensor:
        """Concatenate core (c_k) and ring (q_k) pooled features over all configured scales."""
        parts = []
        for name in self.scales:
            f = feats[name]
            size = f.shape[-2:]
            w_s = F.interpolate(weights.float(), size=size, mode="area")
            parts.append(self._pool(f, w_s))
            if self.use_ring:
                q_s = F.interpolate(rings.float(), size=size, mode="area")
                parts.append(self._pool(f, q_s))
        return torch.cat(parts, dim=-1)

    def forward(self, feats: Dict[str, torch.Tensor], weights: torch.Tensor, rings: torch.Tensor,
                cents: torch.Tensor, valid: torch.Tensor) -> Dict[str, torch.Tensor]:
        """weights/rings (B,D,H,W) float, cents (B,D,2), valid (B,D) -> tokens and head outputs."""
        tok = self.token_mlp(self.pool_tokens(feats, weights, rings)) + self.pos_mlp(cents.to(weights.dtype))
        if self.relational:
            glob = self.global_mlp(feats["b"].float().mean((2, 3)))[:, None]
            pad = torch.cat([~valid, torch.zeros_like(valid[:, :1])], dim=1)
            seq = self.encoder(torch.cat([tok, glob.to(tok.dtype)], dim=1), src_key_padding_mask=pad)
            tok = seq[:, :-1]
        else:
            tok = tok + self.encoder(tok)
        tok = self.norm(tok)
        return {"tokens": tok, "path": self.head_path(tok), "corn": self.head_corn(tok), "level": self.head_level(tok)}
