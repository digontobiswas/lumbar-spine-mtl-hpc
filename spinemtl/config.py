"""YAML configuration with `_base_` inheritance, overlays and `--set a.b.c=value` overrides."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence

import yaml


class Config(dict):
    """Nested dict with attribute access (`cfg.data.batch_size`)."""

    def __init__(self, data: Optional[Dict[str, Any]] = None):
        super().__init__()
        for key, value in (data or {}).items():
            self[key] = value

    def __setitem__(self, key: str, value: Any) -> None:
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
        super().__setitem__(key, value)

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def to_dict(self) -> Dict[str, Any]:
        """Plain (JSON/pickle friendly) nested dict copy."""
        return {k: (v.to_dict() if isinstance(v, Config) else copy.deepcopy(v)) for k, v in self.items()}


def deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `over` onto `base` (returns a new dict)."""
    out = copy.deepcopy(dict(base))
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_yaml(path: Path) -> Dict[str, Any]:
    """Load one YAML file, resolving `_base_` (relative to the file) recursively."""
    with open(path, "r") as fh:
        data = yaml.safe_load(fh) or {}
    base_name = data.pop("_base_", None)
    if base_name is not None:
        base = _load_yaml((path.parent / base_name).resolve())
        data = deep_merge(base, data)
    return data


def _parse_value(text: str) -> Any:
    """Parse an override value with yaml.safe_load; also accepts '1e-4' style floats."""
    value = yaml.safe_load(text)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def apply_override(cfg: Dict[str, Any], assignment: str) -> None:
    """Apply a single `a.b.c=value` override in place."""
    if "=" not in assignment:
        raise ValueError(f"override must look like key=value, got: {assignment!r}")
    key, text = assignment.split("=", 1)
    parts = key.strip().split(".")
    node = cfg
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = _parse_value(text)


def load_config(path: str, overlays: Sequence[str] = (), sets: Iterable[str] = ()) -> Config:
    """Load `path`, deep-merge each overlay YAML in order, then apply `sets` overrides."""
    data = _load_yaml(Path(path).resolve())
    for overlay in overlays:
        data = deep_merge(data, _load_yaml(Path(overlay).resolve()))
    for assignment in sets:
        apply_override(data, assignment)
    return Config(data)
