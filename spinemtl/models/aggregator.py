"""Gated-attention multiple-instance aggregator (Ilse et al. 2018) over per-slice disc tokens."""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


class GatedAttentionMIL(nn.Module):
    """a_s = softmax_s(v^T (tanh(V h_s) * sigmoid(U h_s))); z = sum_s a_s h_s; heads on z."""

    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.2, n_levels: int = 7):
        super().__init__()
        self.V, self.U = nn.Linear(in_dim, hidden), nn.Linear(in_dim, hidden)
        self.v = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)
        self.head_path = nn.Linear(in_dim, 7)
        self.head_corn = nn.Linear(in_dim, 4)
        self.head_level = nn.Linear(in_dim, n_levels)

    def forward(self, h: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """h (B,S,dim) bags, mask (B,S) bool (True = real slice). Returns logits and attention (B,S)."""
        h = self.drop(h)
        score = self.v(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        if mask is not None:
            score = score.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(score, dim=1)
        z = self.drop((attn[..., None] * h).sum(1))
        return {"path": self.head_path(z), "corn": self.head_corn(z), "level": self.head_level(z), "attn": attn}
