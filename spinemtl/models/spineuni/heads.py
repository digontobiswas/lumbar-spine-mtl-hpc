"""Prediction heads of the SpineFormer, disc grading heads and the templated-report decoder."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ...data.report import BOS_ID, EOS_ID, PAD_ID, VOCAB


def mlp(i: int, h: int, o: int, n: int) -> nn.Sequential:
    """n-layer MLP with ReLU."""
    dims = [i] + [h] * (n - 1) + [o]
    layers: List[nn.Module] = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers[:-1])


class PredictionHeads(nn.Module):
    """class logits (n_classes + no-object), sigmoid boxes (cx,cy,w,h) and (optional) per-query masks."""

    def __init__(self, dim: int, n_classes: int = 3, query_mask: bool = True):
        super().__init__()
        self.cls = nn.Linear(dim, n_classes + 1)
        self.box = mlp(dim, dim, 4, 3)
        self.mask_embed = mlp(dim, dim, dim, 3) if query_mask else None

    def forward(self, q: torch.Tensor, mask_features: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        masks = None
        if self.mask_embed is not None:
            masks = torch.einsum("bqc,bchw->bqhw", self.mask_embed(q), mask_features)
        return {"logits": self.cls(q), "boxes": self.box(q).sigmoid(), "masks": masks}


class GradingHeads(nn.Module):
    """7 pathology logits, 4 CORN logits, level logits on each query embedding."""

    def __init__(self, dim: int, n_levels: int):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(dim, dim), nn.GELU())
        self.path, self.corn, self.level = nn.Linear(dim, 7), nn.Linear(dim, 4), nn.Linear(dim, n_levels)

    def forward(self, e: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.trunk(e)
        return {"path": self.path(h), "corn": self.corn(h), "level": self.level(h)}


class ReportDecoder(nn.Module):
    """Small autoregressive transformer decoder over the template vocabulary.

    Memory = [text tokens of the report prompt ; disc embeddings (+ disc-index embedding)].
    """

    def __init__(self, dim: int, layers: int = 3, heads: int = 8, max_len: int = 256, max_disc: int = 10):
        super().__init__()
        self.max_len = max_len
        self.tok = nn.Embedding(len(VOCAB), dim)
        self.pos = nn.Embedding(max_len + 1, dim)
        self.disc_proj = nn.Linear(dim, dim)
        self.disc_idx = nn.Embedding(max_disc + 1, dim)   # index 0 = unknown
        layer = nn.TransformerDecoderLayer(dim, heads, 4 * dim, 0.0, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, len(VOCAB))

    def build_memory(self, text: torch.Tensor, text_mask: torch.Tensor, disc: torch.Tensor, disc_k: torch.Tensor,
                     disc_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(memory (B,T+M,D), key_padding_mask (B,T+M) True = pad). disc (B,M,D), disc_k (B,M) long, mask (B,M)."""
        d = self.disc_proj(disc) + self.disc_idx(disc_k.clamp(0, self.disc_idx.num_embeddings - 1))
        return torch.cat([text, d], 1), ~torch.cat([text_mask, disc_mask], 1)

    def forward(self, tokens: torch.Tensor, memory: torch.Tensor, mem_pad: torch.Tensor) -> torch.Tensor:
        """Teacher-forced logits (B,L,V) for input tokens (B,L)."""
        length = tokens.shape[1]
        x = self.tok(tokens) + self.pos(torch.arange(length, device=tokens.device))[None]
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=tokens.device), 1)
        h = self.dec(x, memory, tgt_mask=causal, tgt_key_padding_mask=tokens == PAD_ID,
                     memory_key_padding_mask=mem_pad)
        return self.out(self.norm(h))

    @torch.no_grad()
    def generate(self, memory: torch.Tensor, mem_pad: torch.Tensor) -> List[List[int]]:
        """Greedy decoding (max `max_len` tokens); returns token-id lists without <bos>."""
        b = memory.shape[0]
        seq = torch.full((b, 1), BOS_ID, dtype=torch.long, device=memory.device)
        done = torch.zeros(b, dtype=torch.bool, device=memory.device)
        for _ in range(self.max_len - 1):
            nxt = self.forward(seq, memory, mem_pad)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD_ID), nxt)
            seq = torch.cat([seq, nxt[:, None]], 1)
            done |= nxt == EOS_ID
            if bool(done.all()):
                break
        return [s[1:].tolist() for s in seq]


def mil_pool(agg: nn.Module, h: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Attention-pooled bag embedding z = sum_s a_s h_s from a GatedAttentionMIL (uses its returned attention)."""
    attn = agg(h, mask)["attn"]
    return (attn[..., None] * h).sum(1)
