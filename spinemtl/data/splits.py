"""Patient-level splits: the official train/val/test split and 5-fold CV (all stored in one JSON)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def processed_patients(processed_dir: Path) -> Dict[int, dict]:
    """{patient: meta dict} for every processed T2 series."""
    metas = {}
    for path in sorted((Path(processed_dir) / "series").glob("*_meta.json")):
        with open(path) as fh:
            meta = json.load(fh)
        metas[int(path.name.split("_")[0])] = meta
    return metas


def _check_disjoint(name: str, split: Dict[str, List[int]]) -> None:
    keys = list(split)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            overlap = set(split[a]) & set(split[b])
            if overlap:
                raise ValueError(f"split {name}: {a} and {b} overlap: {sorted(overlap)}")


def make_splits(processed_dir: str, seed: int = 42, n_val: int = 27, n_folds: int = 5) -> Dict[str, Dict[str, List[int]]]:
    """Build `official` and `fold0..fold{n_folds-1}` splits."""
    metas = processed_patients(Path(processed_dir))
    patients = sorted(metas)
    if not patients:
        raise RuntimeError("no processed series found in " + str(processed_dir))
    rng = np.random.default_rng(seed)

    test = [p for p in patients if metas[p].get("subset") == "validation"]
    rest = [p for p in patients if p not in set(test)]
    rest = [int(p) for p in rng.permutation(rest)]
    val, train = rest[:n_val], rest[n_val:]
    splits = {"official": {"train": sorted(train), "val": sorted(val), "test": sorted(test)}}

    order = [int(p) for p in rng.permutation(patients)]
    for k, chunk in enumerate(np.array_split(np.array(order), n_folds)):
        fold_test = [int(p) for p in chunk]
        remaining = [p for p in order if p not in set(fold_test)]
        n_fold_val = max(1, int(round(0.15 * len(remaining)))) if len(remaining) > 1 else 0
        fold_val, fold_train = remaining[:n_fold_val], remaining[n_fold_val:]
        splits[f"fold{k}"] = {"train": sorted(fold_train), "val": sorted(fold_val), "test": sorted(fold_test)}

    for name, split in splits.items():
        _check_disjoint(name, split)
    return splits


def write_splits(processed_dir: str, out_json: str, seed: int = 42, n_val: int = 27) -> Dict[str, Dict[str, List[int]]]:
    """Make the splits, print the official counts and write `out_json`."""
    splits = make_splits(processed_dir, seed, n_val)
    off = splits["official"]
    print(f"official split: train={len(off['train'])} val={len(off['val'])} test={len(off['test'])} "
          f"(expected 150/27/39 for full SPIDER)")
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as fh:
        json.dump(splits, fh, indent=1)
    return splits
