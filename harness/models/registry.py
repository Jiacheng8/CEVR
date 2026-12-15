"""Model registry: config entries -> ModelSpec -> adapter instances.

Adapters register themselves with `@register_adapter("<name>")`. Every module in the
`models` package is imported on first lookup, so adding a provider means adding one
file (e.g. models/google_adapter.py) that defines and registers a BaseAdapter subclass.
"""
from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass, field
from typing import Any

from .base import BaseAdapter

_ADAPTERS: dict[str, type[BaseAdapter]] = {}
_DISCOVERED = False


def register_adapter(name: str):
    def deco(cls: type[BaseAdapter]) -> type[BaseAdapter]:
        if name in _ADAPTERS and _ADAPTERS[name] is not cls:
            raise ValueError(f"adapter {name!r} registered twice")
        cls.adapter_name = name
        _ADAPTERS[name] = cls
        return cls
    return deco


def _discover() -> None:
    global _DISCOVERED
    if _DISCOVERED:
        return
    import models as pkg
    for mod in pkgutil.iter_modules(pkg.__path__):
        if mod.name not in ("base", "registry"):
            importlib.import_module(f"models.{mod.name}")
    _DISCOVERED = True


def get_adapter_class(name: str) -> type[BaseAdapter]:
    _discover()
    if name not in _ADAPTERS:
        raise KeyError(f"no adapter registered as {name!r}; known: {sorted(_ADAPTERS)}")
    return _ADAPTERS[name]


def known_adapters() -> list[str]:
    _discover()
    return sorted(_ADAPTERS)


@dataclass
class ModelSpec:
    key: str
    provider: str
    adapter: str
    model_name: str
    prices: dict[str, float | None]
    reasoning_effort: str | None
    max_concurrency: int
    enabled: bool
    max_output_tokens: int | None = None
    extra_params: dict[str, Any] = field(default_factory=dict)

    def missing_price_keys(self) -> list[str]:
        return [k for k in ("input", "cached_input", "output") if self.prices.get(k) is None]


def load_registry(cfg: dict) -> dict[str, ModelSpec]:
    providers = cfg.get("providers", {}) or {}
    out: dict[str, ModelSpec] = {}
    for key, m in (cfg.get("models") or {}).items():
        if not isinstance(m, dict):
            raise ValueError(f"models.{key} must be a mapping")
        for req in ("provider", "model_name"):
            if req not in m:
                raise ValueError(f"models.{key} is missing {req!r}")
        pcfg = providers.get(m["provider"], {}) or {}
        out[key] = ModelSpec(
            key=key,
            provider=m["provider"],
            adapter=pcfg.get("adapter", m["provider"]),
            model_name=m["model_name"],
            prices=dict(m.get("price_per_1m") or {}),
            reasoning_effort=m.get("reasoning_effort"),
            max_concurrency=int(m.get("max_concurrency", 1)),
            enabled=bool(m.get("enabled", True)),
            max_output_tokens=m.get("max_output_tokens"),
            extra_params=dict(m.get("extra_params") or {}),
        )
    return out


def select_models(cfg: dict, names: list[str] | None, allow_disabled: bool = False) -> list[ModelSpec]:
    """`names` = model keys, or ["all"] (= every enabled model). Order follows the config."""
    reg = load_registry(cfg)
    names = names or ["all"]
    if "all" in names:
        return [s for s in reg.values() if s.enabled]
    out = []
    for n in names:
        if n not in reg:
            raise KeyError(f"unknown model {n!r}; registry has: {', '.join(reg)}")
        if not reg[n].enabled and not allow_disabled:
            raise ValueError(f"model {n!r} is disabled (enabled: false) in the config")
        out.append(reg[n])
    return out


def provider_config(cfg: dict, provider: str) -> dict:
    return (cfg.get("providers", {}) or {}).get(provider, {}) or {}


def build_adapter(spec: ModelSpec, cfg: dict) -> BaseAdapter:
    cls = get_adapter_class(spec.adapter)
    return cls(spec, provider_config(cfg, spec.provider), cfg.get("run", {}))
