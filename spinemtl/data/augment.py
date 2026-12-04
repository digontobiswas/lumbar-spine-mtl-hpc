"""Torch-based 2D augmentation: shared affine for image and labels, then intensity augmentation."""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F


def _uniform(lo: float, hi: float) -> float:
    return float(torch.empty(1).uniform_(lo, hi))


def random_theta(rot_deg: float, scale: Tuple[float, float], shift: float) -> torch.Tensor:
    """(2,3) affine theta (output->input, normalised coords): rotation, isotropic zoom, shift (fraction of size)."""
    ang = math.radians(_uniform(-rot_deg, rot_deg))
    zoom = _uniform(scale[0], scale[1])
    cos, sin = math.cos(ang) / zoom, math.sin(ang) / zoom
    tx, ty = _uniform(-shift, shift) * 2.0, _uniform(-shift, shift) * 2.0  # normalised range is 2 wide
    return torch.tensor([[cos, -sin, tx], [sin, cos, ty]], dtype=torch.float32)


def augment_sample(x: torch.Tensor, labels: torch.Tensor, aug) -> Tuple[torch.Tensor, torch.Tensor]:
    """Augment image x (C,H,W) float and label maps (L,H,W) long with one random affine + intensity changes.

    Labels use nearest-neighbour sampling (zeros outside); the image uses bilinear (border padding).
    """
    c, h, w = x.shape
    theta = random_theta(aug.rot_deg, tuple(aug.scale), aug.shift)
    grid = F.affine_grid(theta[None], (1, c, h, w), align_corners=False)
    x = F.grid_sample(x[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
    lab = F.grid_sample(labels[None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[0]
    x = gamma_noise(x, tuple(aug.gamma), aug.noise_std)
    return x, lab.round().long()


def gamma_noise(x: torch.Tensor, gamma: Tuple[float, float], noise_std: float) -> torch.Tensor:
    """Per-channel gamma (on min-max normalised channel, mapped back) then additive Gaussian noise."""
    out = x.clone()
    for ch in range(out.shape[0]):
        lo, hi = out[ch].min(), out[ch].max()
        if float(hi - lo) > 1e-6:
            g = _uniform(gamma[0], gamma[1])
            out[ch] = ((out[ch] - lo) / (hi - lo)).clamp(0, 1).pow(g) * (hi - lo) + lo
    return out + noise_std * torch.randn_like(out)


# ----------------------------------------------------------------------------- nnU-Net-style extras (SpineUni)
def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of (C,H,W) with reflect padding."""
    radius = max(int(math.ceil(3 * sigma)), 1)
    t = torch.arange(-radius, radius + 1, dtype=x.dtype)
    ker = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    ker = ker / ker.sum()
    c = x.shape[0]
    h = F.pad(x[None], (radius, radius, 0, 0), mode="reflect")
    h = F.conv2d(h, ker.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    h = F.pad(h, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(h, ker.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)[0]


def low_resolution(x: torch.Tensor, factor: float) -> torch.Tensor:
    """Simulate a low-resolution acquisition: nearest down-sampling by `factor`, bilinear back up."""
    h, w = x.shape[-2:]
    small = F.interpolate(x[None], size=(max(int(round(h / factor)), 1), max(int(round(w / factor)), 1)), mode="nearest")
    return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)[0]


def extra_intensity(x: torch.Tensor, aug) -> torch.Tensor:
    """Blur (sigma 0.5-1.0, p blur_p), brightness x[..] (p), contrast x[..] (p), low-res simulation (p)."""
    if float(torch.rand(1)) < aug.blur_p:
        x = gaussian_blur(x, _uniform(*aug.blur_sigma))
    if float(torch.rand(1)) < aug.brightness_p:
        x = x * _uniform(*aug.brightness)
    if float(torch.rand(1)) < aug.contrast_p:
        lo, hi = x.amin((1, 2), keepdim=True), x.amax((1, 2), keepdim=True)
        mean = x.mean((1, 2), keepdim=True)
        x = torch.max(torch.min((x - mean) * _uniform(*aug.contrast) + mean, hi), lo)
    if float(torch.rand(1)) < aug.lowres_p:
        x = low_resolution(x, _uniform(1.0, 2.0))
    return x


def random_flip(x: torch.Tensor, lab: torch.Tensor, p: float):
    """Anterior-posterior mirroring (flip the last axis) of image and label map with probability p."""
    if float(torch.rand(1)) < p:
        return x.flip(-1), lab.flip(-1)
    return x, lab
