"""Synthetic test-time corruptions of (n, C, H, W) image volumes (shape and dtype preserved)."""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import torch
import torch.nn.functional as F


def gaussian_noise(img: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    """Additive Gaussian noise (volumes are z-scored, so sigma is in SD units)."""
    rng = np.random.default_rng(seed)
    return (img.astype(np.float32) + rng.normal(0, sigma, img.shape).astype(np.float32)).astype(img.dtype)


def bias_field(img: np.ndarray, strength: float = 0.3, seed: int = 0) -> np.ndarray:
    """Multiplicative smooth field exp(strength * s), s = random low-order 2D polynomial scaled to [-1, 1]."""
    rng = np.random.default_rng(seed)
    h, w = img.shape[-2:]
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    c = rng.normal(0, 1, 5)
    s = c[0] * xx + c[1] * yy + c[2] * xx * yy + c[3] * xx ** 2 + c[4] * yy ** 2
    s = s / max(np.abs(s).max(), 1e-6)
    return (img.astype(np.float32) * np.exp(strength * s).astype(np.float32)).astype(img.dtype)


def ghosting(img: np.ndarray, step: int = 4, phase: float = np.pi / 3) -> np.ndarray:
    """Motion-like ghosting: every `step`-th phase-encode (row) line of k-space gets a phase error."""
    x = img.astype(np.float32)
    k = np.fft.fft2(x, axes=(-2, -1))
    k[..., ::step, :] *= np.exp(1j * phase)
    return np.real(np.fft.ifft2(k, axes=(-2, -1))).astype(img.dtype)


def downsample(img: np.ndarray, factor: int = 2) -> np.ndarray:
    """Down-sample in-plane by `factor` (nearest) and back up (bilinear)."""
    t = torch.from_numpy(img.astype(np.float32))
    n, c, h, w = t.shape
    small = F.interpolate(t, size=(h // factor, w // factor), mode="nearest")
    return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False).numpy().astype(img.dtype)


CORRUPTIONS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "noise_0.05": lambda a: gaussian_noise(a, 0.05), "noise_0.1": lambda a: gaussian_noise(a, 0.1),
    "bias_field": bias_field, "ghosting": ghosting, "downsample_x2": downsample,
}
