"""Compact 2D segmentation baselines trained with the same losses / recipe as the single-task control:
U-Net, Attention U-Net (gated skips) and UNet++ (nested dense skips). Same output dict as SpineResUNet."""
from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn

from .blocks import ConvNormAct

BASELINES = ("unet", "attunet", "unetpp")


def double_conv(cin: int, cout: int) -> nn.Module:
    """Two conv3x3-IN-LeakyReLU layers."""
    return nn.Sequential(ConvNormAct(cin, cout), ConvNormAct(cout, cout))


class AttentionGate(nn.Module):
    """Additive attention gate on a skip connection: skip * sigmoid(psi(relu(Wg g + Wx x)))."""

    def __init__(self, cg: int, cx: int, cmid: int):
        super().__init__()
        self.wg, self.wx = nn.Conv2d(cg, cmid, 1), nn.Conv2d(cx, cmid, 1)
        self.psi = nn.Conv2d(cmid, 1, 1)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.psi(torch.relu(self.wg(g) + self.wx(x))))


class BaselineUNet(nn.Module):
    """kind: 'unet' | 'attunet' | 'unetpp'. Encoder: double conv + stride-2 conv down-sampling per level."""

    def __init__(self, kind: str, in_ch: int, n_classes: int, widths: Sequence[int], deep_supervision: bool = True,
                 boundary_head: bool = True):
        super().__init__()
        assert kind in BASELINES
        self.kind, self.widths, n = kind, list(widths), len(widths)
        self.enc = nn.ModuleList(double_conv(in_ch if i == 0 else widths[i], widths[i]) for i in range(n))
        self.down = nn.ModuleList(ConvNormAct(widths[i], widths[i + 1], stride=2) for i in range(n - 1))
        self.up = nn.ModuleDict()
        self.dec = nn.ModuleDict()
        self.gate = nn.ModuleDict()
        if kind == "unetpp":      # node X[i][j], j >= 1: up(X[i+1][j-1]) + concat(X[i][0..j-1])
            for j in range(1, n):
                for i in range(n - j):
                    self.up[f"{i}_{j}"] = nn.ConvTranspose2d(widths[i + 1], widths[i], 2, 2)
                    self.dec[f"{i}_{j}"] = double_conv(widths[i] * (j + 1), widths[i])
        else:
            for i in range(n - 1):
                self.up[str(i)] = nn.ConvTranspose2d(widths[i + 1], widths[i], 2, 2)
                self.dec[str(i)] = double_conv(2 * widths[i], widths[i])
                if kind == "attunet":
                    self.gate[str(i)] = AttentionGate(widths[i], widths[i], max(widths[i] // 2, 4))
        self.head = nn.Conv2d(widths[0], n_classes, 1)
        self.ds_heads = nn.ModuleList(nn.Conv2d(widths[0] if kind == "unetpp" else widths[i], n_classes, 1)
                                      for i in (1, 2, 3)) if deep_supervision else nn.ModuleList()
        self.boundary = nn.Conv2d(widths[0], 1, 1) if boundary_head else None

    def feature_channels(self) -> Dict[str, int]:
        return {"b": self.widths[-1], **{f"d{i}": self.widths[i] for i in range(len(self.widths) - 1)}}

    def forward(self, x: torch.Tensor) -> Dict[str, object]:
        n = len(self.widths)
        skips: List[torch.Tensor] = []
        h = x
        for i in range(n):
            h = self.enc[i](h if i == 0 else self.down[i - 1](h))
            skips.append(h)
        if self.kind == "unetpp":
            nodes = {(i, 0): skips[i] for i in range(n)}
            for j in range(1, n):
                for i in range(n - j):
                    up = self.up[f"{i}_{j}"](nodes[(i + 1, j - 1)])
                    nodes[(i, j)] = self.dec[f"{i}_{j}"](torch.cat([nodes[(i, k)] for k in range(j)] + [up], 1))
            final = nodes[(0, n - 1)]
            ds = [h_(nodes[(0, j)]) for h_, j in zip(self.ds_heads, (1, 2, 3))]
            feats = {"d0": final, "b": skips[-1]}
        else:
            feats = {"b": h}
            d = h
            for i in range(n - 2, -1, -1):
                up = self.up[str(i)](d)
                skip = self.gate[str(i)](up, skips[i]) if self.kind == "attunet" else skips[i]
                d = self.dec[str(i)](torch.cat([up, skip], 1))
                feats[f"d{i}"] = d
            final = feats["d0"]
            ds = [hd(feats[f"d{i}"]) for hd, i in zip(self.ds_heads, (1, 2, 3))]
        return {"logits": self.head(final), "ds": ds,
                "boundary": self.boundary(final) if self.boundary is not None else None, "feats": feats}
