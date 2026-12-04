"""Slice datasets (2.5D input, per-disc clinical labels) and a small memory-mapped series store."""
from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import ndimage as ndi
from torch.utils.data import Dataset

from . import labels as L
from .augment import augment_sample


def n_input_channels(data_cfg) -> int:
    """Number of network input channels for the configured modalities and context."""
    return len(data_cfg.channels) * (2 * int(data_cfg.context) + 1)


def t1_channel_slice(channels: Sequence[str], context: int) -> Optional[slice]:
    """Channel range holding T1 inputs (None when T1 is not used)."""
    if "t1" not in channels:
        return None
    width = 2 * context + 1
    start = list(channels).index("t1") * width
    return slice(start, start + width)


def build_input(img: np.ndarray, idx: int, channels: Sequence[str], context: int) -> np.ndarray:
    """(C,H,W) float32: for each modality the slices idx-context..idx+context (edge replicated)."""
    n = img.shape[0]
    idxs = [min(max(idx + o, 0), n - 1) for o in range(-context, context + 1)]
    chans = [np.asarray(img[i, 0 if ch == "t2" else 1], dtype=np.float32) for ch in channels for i in idxs]
    return np.stack(chans)


def boundary_weight_map(seg: np.ndarray, w0: float, sigma: float) -> np.ndarray:
    """w = 1 + w0 * exp(-d^2 / (2 sigma^2)); d = EDT distance (px) to the nearest GT class boundary.

    Boundary pixels = pixels with a different class among their 4-neighbours. Computed with scipy
    (exact EDT) inside the data workers rather than approximated on the GPU.
    """
    b = np.zeros(seg.shape, dtype=bool)
    diff_v = seg[1:, :] != seg[:-1, :]
    diff_h = seg[:, 1:] != seg[:, :-1]
    b[1:, :] |= diff_v
    b[:-1, :] |= diff_v
    b[:, 1:] |= diff_h
    b[:, :-1] |= diff_h
    if not b.any():
        return np.ones(seg.shape, dtype=np.float32)
    d = ndi.distance_transform_edt(~b)
    return (1.0 + w0 * np.exp(-(d ** 2) / (2.0 * sigma ** 2))).astype(np.float32)


class SeriesStore:
    """LRU cache of memory-mapped (img, msk, meta) triples for processed series."""

    def __init__(self, root: str, capacity: int = 64):
        self.root, self.capacity = Path(root), capacity
        self._cache: "OrderedDict[int, tuple]" = OrderedDict()

    def get(self, pid: int):
        if pid in self._cache:
            self._cache.move_to_end(pid)
            return self._cache[pid]
        base = self.root / "series"
        img = np.load(base / f"{pid}_img.npy", mmap_mode="r")
        msk = np.load(base / f"{pid}_msk.npy", mmap_mode="r")
        with open(base / f"{pid}_meta.json") as fh:
            meta = json.load(fh)
        self._cache[pid] = (img, msk, meta)
        if len(self._cache) > self.capacity:
            self._cache.popitem(last=False)
        return self._cache[pid]


def load_split(cfg, key: str) -> List[int]:
    """Patient ids of split `key` ('train'|'val'|'test') in cfg.data.split."""
    with open(cfg.data.splits_json) as fh:
        return [int(p) for p in json.load(fh)[cfg.data.split][key]]


class SliceDataset(Dataset):
    """Items = (patient, sagittal index). Every slice with >=1 disc voxel + a fixed random fraction of empty ones."""

    def __init__(self, cfg, key: str, train: bool, empty_ratio: Optional[float] = None,
                 patients: Optional[Sequence[int]] = None):
        self.cfg, self.train, self.d = cfg, train, cfg.data
        self.patients = list(patients) if patients is not None else load_split(cfg, key)
        self.store = SeriesStore(self.d.root)
        self.gradings = L.load_gradings(Path(self.d.root) / "radiological_gradings.csv")
        ratio = self.d.empty_ratio if empty_ratio is None else empty_ratio
        rng = np.random.default_rng(cfg.seed)
        self.items: List[Tuple[int, int]] = []
        for pid in self.patients:
            _, msk, _ = self.store.get(pid)
            has = (np.asarray(msk) >= 200).reshape(msk.shape[0], -1).any(1)
            empty = rng.random(len(has)) < ratio
            self.items += [(pid, int(s)) for s in np.nonzero(has | empty)[0]]
        self.t1_slice = t1_channel_slice(self.d.channels, int(self.d.context))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Dict[str, object]:
        pid, s = self.items[i]
        img, msk, _ = self.store.get(pid)
        x = torch.from_numpy(build_input(img, s, self.d.channels, int(self.d.context)))
        m = np.asarray(msk[s])
        seg = torch.from_numpy(L.seg_target(m, self.d.seg_target))
        inst = torch.from_numpy(L.instance_map(m))
        if self.train:
            x, lab = augment_sample(x, torch.stack([seg, inst]), self.d.aug)
            seg, inst = lab[0], lab[1]
            if self.t1_slice is not None and float(torch.rand(1)) < self.d.modality_dropout:
                x[self.t1_slice] = 0.0
        ids = L.disc_ids_from_inst(inst.numpy(), self.d.max_discs)
        ids, path, pfirr, level, valid = L.disc_labels(self.gradings, pid, ids, int(self.d.n_levels), self.d.max_discs)
        wmap = boundary_weight_map(seg.numpy(), self.cfg.loss.boundary_w0, self.cfg.loss.boundary_sigma)
        return {"x": x.float(), "seg": seg, "inst": inst, "wmap": torch.from_numpy(wmap),
                "disc_ids": torch.from_numpy(ids), "path": torch.from_numpy(path),
                "pfirr": torch.from_numpy(pfirr), "level": torch.from_numpy(level),
                "disc_valid": torch.from_numpy(valid),
                "meta": {"patient": pid, "series": f"{pid}_t2", "slice": s}}
