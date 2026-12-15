"""Acceptance 4: adding / disabling a model in the config works without code changes (dry run)."""
import subprocess
import sys
from pathlib import Path

import yaml

from core.config import load_config
from models.registry import build_adapter, select_models

HARNESS = Path(__file__).resolve().parent.parent


def dry_run(cfg_path, *args):
    p = subprocess.run([sys.executable, str(HARNESS / "run.py"), "--config", str(cfg_path), "--dry-run", "--n", "2", *args],
                       capture_output=True, text=True, cwd=HARNESS)
    return p.returncode, p.stdout + p.stderr


def write_cfg(tmp_path, extra):
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump({"inherit": str(HARNESS / "config.yaml"), **extra}))
    return p


def test_default_enabled_models():
    keys = [s.key for s in select_models(load_config(), ["all"])]
    assert keys == ["astra-6.2", "fable-5.2", "sol-6.2", "opus-5.5"]


def test_add_model_via_config_only(tmp_path):
    cfg = write_cfg(tmp_path, {
        "models": {"my-vllm": {"provider": "local_vllm", "model_name": "Qwen/Qwen3-VL-8B", "reasoning_effort": None,
                               "price_per_1m": {"input": 0.0, "cached_input": 0.0, "output": 0.0},
                               "max_concurrency": 2, "enabled": True},
                   "sol-6.2": {"enabled": True}},
        "providers": {"local_vllm": {"adapter": "openai_compatible", "base_url": "http://localhost:8000/v1",
                                     "max_concurrency": 2}}})
    code, out = dry_run(cfg, "--model", "all")
    assert code == 0, out
    assert "my-vllm" in out and "OpenAICompatibleAdapter" in out and "sol-6.2" in out
    assert "astra-6.2" in out and "fable-5.2" in out


def test_disable_model_via_config_only(tmp_path):
    cfg = write_cfg(tmp_path, {"models": {"fable-5.2": {"enabled": False}}})
    code, out = dry_run(cfg, "--model", "all")
    assert code == 0, out
    assert "astra-6.2" in out and "fable-5.2" not in out
    code, out = dry_run(cfg, "--model", "fable-5.2")         # explicitly naming a paused model is refused
    assert code != 0 and "disabled" in out


def test_same_adapter_class_for_models_of_one_provider():
    cfg = load_config()
    a, b = (build_adapter(s, cfg) for s in select_models(cfg, ["astra-6.2", "sol-6.2"], allow_disabled=True))
    assert type(a) is type(b) and a.model_name != b.model_name
