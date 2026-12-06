"""Small shared helpers: seeding, logging, devices, json."""
from __future__ import annotations

import json
import logging
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    """Resolve 'auto' to cuda if available else cpu."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def setup_logger(log_file: Optional[Path] = None, name: str = "spinemtl") -> logging.Logger:
    """Stdout logger, optionally mirrored to a file. Safe to call repeatedly."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="a")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def get_logger() -> logging.Logger:
    """The shared package logger."""
    return logging.getLogger("spinemtl")


def count_params(module: torch.nn.Module, trainable_only: bool = False) -> int:
    """Number of (trainable) parameters."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


def write_json(obj: Any, path: Path) -> None:
    """Write JSON (NaN allowed, numpy scalars converted)."""
    def default(o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=default)


def read_json(path: Path) -> Dict[str, Any]:
    """Read a JSON file."""
    with open(path, "r") as fh:
        return json.load(fh)


def to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Move all tensors of a batch dict to `device`."""
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def atomic_save(obj, path) -> None:
    """torch.save to a temp file, then rename: a job killed mid-write never leaves a corrupt checkpoint."""
    import os
    import torch
    path = str(path)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)
