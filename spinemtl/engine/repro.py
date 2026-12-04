"""Reproducibility helpers: env.json (config, git hash, pip freeze, seed, hardware) and deterministic mode."""
from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from ..utils import write_json

ROOT = Path(__file__).resolve().parents[2]


def _run(cmd, cwd: Optional[Path] = None, timeout: int = 60) -> str:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def hardware_info() -> Dict[str, Any]:
    """CPU / GPU description."""
    info: Dict[str, Any] = {"platform": platform.platform(), "python": sys.version.split()[0], "torch": torch.__version__,
                            "cuda_available": torch.cuda.is_available(), "cpu_count": torch.get_num_threads()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update({"gpu": p.name, "gpu_memory_gb": round(p.total_memory / 2 ** 30, 1), "cuda": torch.version.cuda})
    return info


def write_env_json(out_dir: Path, cfg) -> None:
    """Archive resolved config, git commit (if any), `pip freeze`, seed and hardware into <out_dir>/env.json."""
    freeze = _run([sys.executable, "-m", "pip", "freeze"]).splitlines()
    write_json({"config": cfg.to_dict(), "git_commit": _run(["git", "rev-parse", "HEAD"], ROOT) or None,
                "seed": cfg.seed, "pip_freeze": freeze, "hardware": hardware_info()}, Path(out_dir) / "env.json")


def set_deterministic(flag: bool) -> None:
    """`train.deterministic: true` -> deterministic algorithms (warn only) and cuDNN determinism."""
    if flag:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
