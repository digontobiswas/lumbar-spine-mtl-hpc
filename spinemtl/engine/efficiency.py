"""Model efficiency: per-module parameters, MACs/FLOPs by forward hooks (conv / linear / attention), latency, memory."""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from ..models.spineuni.former import Attention


class MacCounter:
    """Counts multiply-accumulates of Conv2d / ConvTranspose2d / Linear / MultiheadAttention / former Attention
    (the score and value matmuls) with forward hooks. Norms, activations and softmax are ignored (documented)."""

    def __init__(self, model: nn.Module):
        self.macs: float = 0.0
        self.handles = []
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                self.handles.append(m.register_forward_hook(self._conv))
            elif isinstance(m, nn.ConvTranspose2d):
                self.handles.append(m.register_forward_hook(self._deconv))
            elif isinstance(m, nn.Linear):
                self.handles.append(m.register_forward_hook(self._linear))
            elif isinstance(m, nn.MultiheadAttention):
                self.handles.append(m.register_forward_hook(self._mha))
            elif isinstance(m, Attention):
                self.handles.append(m.register_forward_hook(self._sdpa))

    def _conv(self, m, inp, out):
        self.macs += out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def _deconv(self, m, inp, out):
        self.macs += inp[0].numel() * (m.out_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def _linear(self, m, inp, out):
        self.macs += out.numel() * m.in_features

    def _mha(self, m, inp, out):
        # in/out projections (4 E^2 per token) + score and value matmuls (2 Lq Lk E), batch_first layout assumed
        q, k = inp[0], inp[1]
        b, lq, e = (q.shape if m.batch_first else (q.shape[1], q.shape[0], q.shape[2]))
        lk = k.shape[1] if m.batch_first else k.shape[0]
        self.macs += b * (lq * e * e + 2 * lk * e * e + lq * e * e + 2 * lq * lk * e)

    def _sdpa(self, m, inp, out):
        q, k = inp[0], inp[1]
        self.macs += q.shape[0] * 2 * q.shape[1] * k.shape[1] * q.shape[2]   # projections are counted as Linear

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


@torch.no_grad()
def count_macs(fn, model: nn.Module) -> float:
    """MACs of one call of `fn()` (which runs `model`)."""
    c = MacCounter(model)
    try:
        fn()
    finally:
        c.remove()
    return c.macs


def module_params(model: nn.Module) -> Dict[str, int]:
    """Parameters per top-level child module + total."""
    out = {n: sum(p.numel() for p in m.parameters()) for n, m in model.named_children()}
    out["total"] = sum(p.numel() for p in model.parameters())
    return out


@torch.no_grad()
def efficiency_report(model: nn.Module, in_channels: int, size: int = 512, n_runs: int = 5,
                      device: Optional[torch.device] = None, slices_per_series: int = 15,
                      aggregator: Optional[nn.Module] = None) -> Dict[str, object]:
    """Parameters per module, GMACs / GFLOPs of a full (dense + both former prompts) slice forward at size x size,
    latency (median ms per slice, s per series of `slices_per_series` slices) and peak GPU memory."""
    device = device or next(model.parameters()).device
    model.eval()
    x = torch.randn(1, in_channels, size, size, device=device)

    def forward():
        if hasattr(model, "query_forward") and getattr(model, "use_former", False):
            bb = model.encode(x)
            model.query_forward(bb, 1)
            model.query_forward(bb, 2)
        else:
            (model.encode(x) if hasattr(model, "encode") else model(x))

    macs = count_macs(forward, model)
    forward()   # warm-up
    times = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(n_runs):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        forward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)
    ms = float(np.median(times) * 1000)
    params = module_params(model)
    if aggregator is not None:
        params["aggregator"] = sum(p.numel() for p in aggregator.parameters())
    return {"params": params, "input_size": size, "gmacs": macs / 1e9, "gflops": 2 * macs / 1e9,
            "latency_ms_per_slice": ms, "latency_s_per_series": ms * slices_per_series / 1000.0,
            "slices_per_series": slices_per_series, "device": str(device), "n_runs": n_runs,
            "peak_gpu_memory_mb": (torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else None)}
