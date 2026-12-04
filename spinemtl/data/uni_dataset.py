"""SpineUni slice dataset: SliceDataset sampling + nnU-Net-style augmentation + per-slice object targets."""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from . import labels as L
from .augment import augment_sample, extra_intensity, random_flip
from .dataset import SliceDataset, boundary_weight_map, build_input
from .objects import extract_objects


class UniSliceDataset(SliceDataset):
    """Like SliceDataset but augments the RAW label slice (so vertebra/canal/disc instances all survive the
    affine), then derives the dense target, the boundary weight map and the object targets from it."""

    @property
    def has_disc(self) -> np.ndarray:
        """Per-item flag: slice contains disc voxels (used for the x2 oversampling of the training sampler)."""
        if not hasattr(self, "_has_disc"):
            self._has_disc = np.array([bool((np.asarray(self.store.get(p)[1][s]) >= 200).any())
                                       for p, s in self.items])
        return self._has_disc

    def __getitem__(self, i: int) -> Dict[str, object]:
        pid, s = self.items[i]
        img, msk, _ = self.store.get(pid)
        x = torch.from_numpy(build_input(img, s, self.d.channels, int(self.d.context)))
        raw = torch.from_numpy(np.asarray(msk[s]).astype(np.int64))
        if self.train:
            x, lab = augment_sample(x, raw[None], self.d.aug)
            raw = lab[0]
            x = extra_intensity(x, self.d.aug)
            x, raw = random_flip(x, raw, float(self.d.aug.flip_p))
            if self.t1_slice is not None and float(torch.rand(1)) < self.d.modality_dropout:
                x[self.t1_slice] = 0.0
        m = raw.numpy()
        seg = L.seg_target(m, self.d.seg_target)
        wmap = boundary_weight_map(seg, self.cfg.loss.boundary_w0, self.cfg.loss.boundary_sigma)
        obj = extract_objects(m, self.gradings, pid, int(self.d.n_levels), int(self.d.max_objects))
        item: Dict[str, object] = {"x": x.float(), "seg": torch.from_numpy(seg), "wmap": torch.from_numpy(wmap)}
        item.update({k: torch.from_numpy(v) for k, v in obj.items()})
        item["meta"] = {"patient": pid, "series": f"{pid}_t2", "slice": s}
        return item
