"""SpineResUNet: residual-encoder U-Net with axial attention, deep supervision and a boundary head."""
from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn

from .blocks import ConvNormAct, ResBlock
from .saa import SpineAxisAttention


class SpineResUNet(nn.Module):
    """6-stage encoder (stride 2 per stage after the first), 5-level decoder.

    Decoder feature names: b (1/32 bottleneck), d4 (1/16), d3 (1/8), d2 (1/4), d1 (1/2), d0 (1/1).
    Input side lengths must be divisible by 2**(n_stages-1) (=32 for six stages).
    """

    def __init__(self, in_ch: int, n_classes: int, widths: Sequence[int], blocks: Sequence[int],
                 saa_stages: Sequence[int] = (4, 5), saa_heads: int = 4, dropout: float = 0.1,
                 deep_supervision: bool = True, boundary_head: bool = True):
        super().__init__()
        self.widths, n = list(widths), len(widths)
        self.enc = nn.ModuleList()
        for s in range(n):
            layers: List[nn.Module] = []
            if s > 0:
                layers.append(ConvNormAct(widths[s - 1], widths[s], stride=2))
            drop = dropout if s >= n - 2 else 0.0
            for b in range(blocks[s]):
                layers.append(ResBlock(in_ch if (s == 0 and b == 0) else widths[s], widths[s], drop))
            if s in saa_stages:
                layers.append(SpineAxisAttention(widths[s], saa_heads))
            self.enc.append(nn.Sequential(*layers))
        # decoder level i (1..n-1) maps stage-i features to stage-(i-1) resolution
        self.up = nn.ModuleDict({str(i): nn.ConvTranspose2d(widths[i], widths[i - 1], 2, 2) for i in range(1, n)})
        self.dec = nn.ModuleDict({str(i): ResBlock(2 * widths[i - 1], widths[i - 1]) for i in range(1, n)})
        self.head = nn.Conv2d(widths[0], n_classes, 1)
        self.ds_names = ["d1", "d2", "d3"] if deep_supervision else []
        self.ds_heads = nn.ModuleList([nn.Conv2d(widths[int(nm[1])], n_classes, 1) for nm in self.ds_names])
        self.boundary = nn.Conv2d(widths[0], 1, 1) if boundary_head else None

    def feature_channels(self) -> Dict[str, int]:
        """Channel count of each named feature map."""
        w = self.widths
        chans = {"b": w[-1]}
        chans.update({f"d{i - 1}": w[i - 1] for i in range(1, len(w))})
        return chans

    def forward(self, x: torch.Tensor) -> Dict[str, object]:
        skips = []
        h = x
        for stage in self.enc:
            h = stage(h)
            skips.append(h)
        feats = {"b": h}
        for i in range(len(self.widths) - 1, 0, -1):
            h = self.up[str(i)](h)
            h = self.dec[str(i)](torch.cat([h, skips[i - 1]], dim=1))
            feats[f"d{i - 1}"] = h
        return {"logits": self.head(feats["d0"]),
                "ds": [hd(feats[nm]) for nm, hd in zip(self.ds_names, self.ds_heads)],
                "boundary": self.boundary(feats["d0"]) if self.boundary is not None else None,
                "feats": feats}
