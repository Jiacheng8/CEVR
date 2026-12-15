"""Offline end-to-end run with the mock model: logs complete, resume skips, budget guard."""
import json
import subprocess
import sys
from pathlib import Path

import yaml

HARNESS = Path(__file__).resolve().parent.parent


def run(cfg, *args):
    p = subprocess.run([sys.executable, str(HARNESS / "run.py"), "--config", str(cfg), *args],
                       capture_output=True, text=True, cwd=HARNESS)
    return p.returncode, p.stdout + p.stderr


def make_cfg(tmp_path, **over):
    d = {"inherit": str(HARNESS / "tests" / "config.test.yaml"),
         "paths": {"outputs_dir": str(tmp_path / "out"), "cache_dir": str(tmp_path / "cache")}, **over}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(d))
    return p


def test_mock_end_to_end_and_resume(tmp_path):
    cfg = make_cfg(tmp_path)
    code, out = run(cfg, "--model", "mock", "--harness", "canvas2d", "--n", "4")
    assert code == 0, out
    logs = sorted((tmp_path / "out").glob("*/mock/*/log.json"))
    assert len(logs) == 4
    for p in logs:
        lg = json.loads(p.read_text())
        assert lg["status"] == "complete" and lg["summary"]["end_reason"] == "DONE"
        for k in ("harness", "model_key", "provider", "model_name", "reasoning_effort", "image_id", "wnid",
                  "caption", "start_time", "end_time"):
            assert lg["meta"][k], k
        for t in lg["turns"]:
            for k in ("response_text", "code_blocks", "usage", "cost_usd", "api_latency_s", "png"):
                assert k in t, k
            assert (tmp_path / "out" / t["png"]).exists()
        assert (p.parent / "final.png").exists()
        s = lg["summary"]
        assert s["n_turns"] == 4 and s["total_cost_usd"] > 0 and s["wall_time_s"] > 0
        assert s["missing_prices"] == ["cached_input"] and "price missing" in s["cost_note"]
    code, out = run(cfg, "--model", "mock", "--harness", "canvas2d", "--n", "4")
    assert code == 0 and "4 already complete, 0 to run" in out


def test_budget_guard_stops_new_images(tmp_path):
    cfg = make_cfg(tmp_path, budget_usd=0.000001)
    code, out = run(cfg, "--model", "mock", "--harness", "canvas2d", "--n", "8")
    man = json.loads(sorted((tmp_path / "out" / "runs").glob("run_*.json"))[-1].read_text())
    assert man["budget_stopped"] and man["counts"]["not_started_budget"] > 0
    assert man["counts"]["complete"] <= 4          # only images already in flight (model concurrency 4)


def test_api_error_marks_job_error_and_is_retried_next_run(tmp_path):
    cfg = make_cfg(tmp_path, models={"mock": {"extra_params": {"fail_always": True}}})
    code, out = run(cfg, "--model", "mock", "--harness", "canvas2d", "--n", "1")
    assert code == 1
    lg = json.loads(next((tmp_path / "out").glob("canvas2d/mock/*/log.json")).read_text())
    assert lg["status"] == "error" and lg["summary"]["end_reason"] == "error"
    code, out = run(cfg, "--model", "mock", "--harness", "canvas2d", "--n", "1", "--dry-run")
    assert "0 already complete, 1 to run" in out
