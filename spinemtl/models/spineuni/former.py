"""SpineFormer: query decoder with detached masked cross-attention, text cross-attention, self-attention, FFN."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .heads import GradingHeads, PredictionHeads


class Attention(nn.Module):
    """Multi-head attention with an optional boolean mask (True = may attend), via scaled_dot_product_attention."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: Optional[torch.Tensor] = None):
        b, nq, d = q.shape
        split = lambda t, lin: lin(t).view(b, -1, self.h, d // self.h).transpose(1, 2)
        out = F.scaled_dot_product_attention(split(q, self.q), split(k, self.k), split(v, self.v),
                                             attn_mask=None if mask is None else mask[:, None])
        return self.o(out.transpose(1, 2).reshape(b, nq, d))


def make_attn_mask(mask_logits: torch.Tensor, size: Tuple[int, int], detach: bool = True) -> torch.Tensor:
    """Boolean attention mask (B,Q,h*w) from predicted mask logits: sigmoid > 0.5 at the memory resolution.

    With `detach=True` (default) the result never carries gradient (computed under no_grad on detached logits).
    A query with an empty mask attends everywhere. `detach=False` reproduces the 'soft mask' ablation: the
    thresholded mask is still boolean, but is built from non-detached logits (graph is kept for the logits).
    """
    ctx = torch.no_grad() if detach else torch.enable_grad()
    with ctx:
        logits = mask_logits.detach() if detach else mask_logits
        m = F.interpolate(logits.float(), size=size, mode="bilinear", align_corners=False).sigmoid() > 0.5
        flat = m.flatten(2)
        return flat | ~flat.any(-1, keepdim=True)


class DecoderLayer(nn.Module):
    """Pre-norm: masked cross-attn (pixels) -> cross-attn (text) -> self-attn -> FFN."""

    def __init__(self, dim: int, heads: int, ffn: int):
        super().__init__()
        self.n1, self.n2, self.n3, self.n4 = (nn.LayerNorm(dim) for _ in range(4))
        self.pix, self.txt, self.slf = Attention(dim, heads), Attention(dim, heads), Attention(dim, heads)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.GELU(), nn.Linear(ffn, dim))

    def forward(self, q, qpos, mem, mem_pos, attn_mask, text, text_mask):
        h = self.n1(q) + qpos
        q = q + self.pix(h, mem + mem_pos, mem, attn_mask)
        q = q + self.txt(self.n2(q), text, text, text_mask[:, None, :].expand(-1, q.shape[1], -1))
        h = self.n3(q) + qpos
        q = q + self.slf(h, h, self.n3(q))
        return q + self.ffn(self.n4(q))


class SpineFormer(nn.Module):
    """Object queries (+task embedding) refined over `layers` decoder layers, round-robin over memory levels."""

    def __init__(self, dim: int, num_queries: int, layers: int, heads: int, ffn: int, n_levels: int,
                 n_memory: int = 3, detach_mask: bool = True, query_mask: bool = True, n_classes: int = 3):
        super().__init__()
        self.detach_mask, self.query_mask = detach_mask, query_mask
        self.query_feat, self.query_pos = nn.Embedding(num_queries, dim), nn.Embedding(num_queries, dim)
        self.level_embed = nn.Embedding(n_memory, dim)
        self.layers = nn.ModuleList(DecoderLayer(dim, heads, ffn) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.pred = PredictionHeads(dim, n_classes, query_mask)
        self.grading = GradingHeads(dim, n_levels)
        self.last_mask_requires_grad: List[bool] = []   # introspection hook used by the tests

    def forward(self, memory: Sequence[Tuple[torch.Tensor, torch.Tensor]], mask_features: torch.Tensor,
                text: torch.Tensor, text_mask: torch.Tensor, task_emb: torch.Tensor) -> Dict[str, object]:
        b = mask_features.shape[0]
        flat = [((f + self.level_embed.weight[i][None, :, None, None]).flatten(2).transpose(1, 2),
                 p.flatten(2).transpose(1, 2), f.shape[-2:]) for i, (f, p) in enumerate(memory)]
        qpos = self.query_pos.weight[None].expand(b, -1, -1)
        q = self.query_feat.weight[None].expand(b, -1, -1) + task_emb[:, None]
        self.last_mask_requires_grad = []
        prev = self.pred(self.norm(q), mask_features)["masks"]          # initial masks -> first attention mask
        layers_out = []
        for i, layer in enumerate(self.layers):
            mem, pos, size = flat[i % len(flat)]
            if prev is None:   # no query-mask head: attend everywhere
                attn = None
            else:
                attn = make_attn_mask(prev, tuple(size), self.detach_mask)
                self.last_mask_requires_grad.append(bool(attn.requires_grad))
            q = layer(q, qpos, mem, pos, attn, text, text_mask)
            out = self.pred(self.norm(q), mask_features)
            layers_out.append(out)
            prev = out["masks"]
        embed = self.norm(q)
        return {"layers": layers_out, "embed": embed, "grading": self.grading(embed)}
