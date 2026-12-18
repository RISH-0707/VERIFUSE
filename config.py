"""Config loading. Keeps every tunable in YAML so logic never hard-codes thresholds."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path | None = None, **overrides: Any) -> dict:
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if path:
        with open(path, encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    cfg = _merge(cfg, {k: v for k, v in overrides.items() if v is not None})
    # resolve repo-relative paths
    for key in ("model_path",):
        p = Path(cfg["fusion"][key])
        cfg["fusion"][key] = str(p if p.is_absolute() else ROOT / p)
    probes = Path(cfg["backbones"]["probes_dir"])
    cfg["backbones"]["probes_dir"] = str(probes if probes.is_absolute() else ROOT / probes)
    return cfg
