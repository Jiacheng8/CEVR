"""Configuration loading.

`load_config(path)` reads a YAML file. A config may contain `inherit: <path>`;
the inherited file is loaded first and this file's keys are deep-merged on top
(used by test configs). Relative paths in the config are resolved against the
harness directory with `resolve_path`.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

HARNESS_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = HARNESS_DIR / "config.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    path = Path(path) if path else DEFAULT_CONFIG
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        parent_path = Path(parent)
        if not parent_path.is_absolute():
            parent_path = (path.parent / parent_path).resolve()
        cfg = _deep_merge(load_config(parent_path), cfg)
    cfg.setdefault("_meta", {})["config_path"] = str(path)
    return cfg


def resolve_path(p: str | os.PathLike) -> Path:
    """Resolve a config path: absolute paths stay, relative ones are relative to harness/."""
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else (HARNESS_DIR / p).resolve()


def load_env() -> None:
    """Load API keys from harness/.env into the process environment (never logged)."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover
        return
    load_dotenv(HARNESS_DIR / ".env", override=False)


def outputs_dir(cfg: dict) -> Path:
    return resolve_path(cfg["paths"]["outputs_dir"])


def all_harnesses(cfg: dict) -> dict:
    """Main harnesses (`harnesses`) plus the ablation variants (`harness_variants`)."""
    out = dict(cfg.get("harnesses") or {})
    for k, v in (cfg.get("harness_variants") or {}).items():
        out[k] = v
    return out
