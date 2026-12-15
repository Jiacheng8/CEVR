"""Config loading. Relative paths are resolved against the evaluation/ directory."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

# Bump when a change in the code changes any number (invalidates the results cache, not the feature cache).
METRICS_VERSION = "2"
# Bump when a change in the code changes any feature (invalidates the feature cache).
FEATURES_VERSION = "1"


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(Path(path).resolve())
    return cfg


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p).resolve()


def stable_hash(obj, n: int = 16) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


def metric_params(cfg: dict) -> dict:
    """Everything that affects metric values given the features (for the results cache)."""
    keep = {k: copy.deepcopy(cfg[k]) for k in ("preprocess", "models", "metrics", "bootstrap", "baselines",
                                                "selection", "classes")}
    keep["max_turns"] = cfg["max_turns"]
    keep["_version"] = METRICS_VERSION
    return keep
