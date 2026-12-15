#!/usr/bin/env python
"""Multi-turn drawing runs: (harness x model x image) jobs with concurrency, retries,
resume and a budget guard.

Examples
  python run.py --dry-run                                  # plan only, no API calls
  python run.py --model astra-6.2 --harness all --n 2      # pilot: 2 images per config
  python run.py --model all --harness canvas2d             # every enabled model

Concurrency (two levels, both from config.yaml):
  * models.<key>.max_concurrency      images in flight for that model; each image has at
                                      most one request in flight, so this also caps the
                                      model's concurrent requests
  * providers.<name>.max_concurrency  API requests in flight across all models of a provider
Resume: jobs whose log.json has status "complete" are skipped; anything else is re-run
from scratch.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from core.config import all_harnesses, load_config, load_env, outputs_dir, resolve_path  # noqa: E402
from core.prompts import build_system_prompt  # noqa: E402
from core.data import load_dataset, select_images  # noqa: E402
from core.job import Budget, JobContext, is_complete, job_dir, read_log, run_job, write_json_atomic  # noqa: E402
from models.registry import build_adapter, select_models  # noqa: E402
from renderers.base import get_renderer_class  # noqa: E402

log = logging.getLogger("run")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--harness", nargs="+", default=["all"],
                    help="harness names; all = the main-table harnesses; variants = the ablations; everything = both")
    ap.add_argument("--model", nargs="+", default=["all"], help="model keys from the registry, or all (= enabled)")
    ap.add_argument("--n", type=int, default=None, help="only the first n images (stratified order)")
    ap.add_argument("--per-class", type=int, default=None, help="only the first k images of each class")
    ap.add_argument("--image-ids", nargs="+", default=None, help="restrict to these image ids")
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--tag", default=None,
                    help="output label: outputs go to <harness>__<tag> (keeps earlier runs of the same harness)")
    ap.add_argument("--budget-usd", type=float, default=None, help="override config budget_usd")
    ap.add_argument("--dry-run", action="store_true", help="print the job plan and exit (no API calls)")
    ap.add_argument("--allow-disabled", action="store_true", help="allow explicitly named disabled models")
    ap.add_argument("--log-level", default="INFO")
    return ap.parse_args(argv)


def select_harnesses(cfg, names):
    base = list(cfg["harnesses"])
    merged = all_harnesses(cfg)
    variants = [k for k, v in (cfg.get("harness_variants") or {}).items() if not v.get("offline")]
    out: list[str] = []
    for n in names:
        if n == "all":
            out += base
        elif n == "variants":
            out += variants
        elif n == "everything":
            out += base + variants
        elif n not in merged:
            raise SystemExit(f"unknown harness {n!r}; known: {list(merged)}")
        else:
            out.append(n)
    return list(dict.fromkeys(out))


def read_text(p) -> str:
    return resolve_path(p).read_text(encoding="utf-8")


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    outs = outputs_dir(cfg)
    outs.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    runs_dir = outs / "runs"
    runs_dir.mkdir(exist_ok=True)
    handlers = [logging.StreamHandler()]
    if not args.dry_run:
        handlers.append(logging.FileHandler(runs_dir / f"run_{run_id}.log", encoding="utf-8"))
    logging.basicConfig(level=args.log_level.upper(), handlers=handlers,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "openai", "anthropic", "httpcore", "httpcore2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    load_env()

    harnesses = select_harnesses(cfg, args.harness)
    try:
        models = select_models(cfg, args.model, allow_disabled=args.allow_disabled)
    except (KeyError, ValueError) as e:
        raise SystemExit(f"model selection error: {e}")
    if not models:
        raise SystemExit("no models selected (are all models disabled?)")
    ds = load_dataset(cfg)
    ids = args.image_ids
    images = select_images(ds, int(cfg["data"].get("order_seed", 0)), n=args.n, per_class=args.per_class,
                           image_ids=ids)
    suffix = f"__{args.tag}" if args.tag else ""
    label = lambda h: f"{h}{suffix}"  # noqa: E731
    max_turns = args.max_turns or int(cfg["run"]["max_turns"])
    budget_limit = args.budget_usd if args.budget_usd is not None else cfg.get("budget_usd")

    # Jobs in image-major order so early stops still cover every config.
    jobs, skipped = [], []
    for img in images:
        for spec in models:
            for h in harnesses:
                d = job_dir(outs, label(h), spec.key, img.image_id)
                (skipped if is_complete(d) else jobs).append((h, spec, img))

    prior_spend = 0.0
    for h, spec, img in [*jobs, *skipped]:
        lg = read_log(job_dir(outs, label(h), spec.key, img.image_id))
        if lg:
            prior_spend += sum(t.get("cost_usd") or 0 for t in lg.get("turns", []))

    print(f"\nPlan: {len(images)} images x {len(models)} models x {len(harnesses)} harnesses "
          f"= {len(jobs) + len(skipped)} jobs ({len(skipped)} already complete, {len(jobs)} to run)")
    print(f"max_turns={max_turns}  budget_usd={budget_limit}  prior spend on these jobs=${prior_spend:.4f}")
    print(f"{'model':<14}{'provider':<12}{'adapter':<20}{'model_name':<20}{'effort':<9}{'conc':>5}{'prov.conc':>10}")
    for s in models:
        pc = (cfg.get("providers", {}).get(s.provider) or {}).get("max_concurrency", "-")
        print(f"{s.key:<14}{s.provider:<12}{s.adapter:<20}{s.model_name:<20}{str(s.reasoning_effort):<9}"
              f"{s.max_concurrency:>5}{str(pc):>10}")
        miss = s.missing_price_keys()
        if miss:
            print(f"    note: price missing for {miss} -> those cost terms are counted as $0 and flagged")
    if args.dry_run:
        for s in models:  # instantiating adapters checks registration without any network
            a = build_adapter(s, cfg)
            print(f"  {s.key}: adapter class {type(a).__name__}, request params {a.request_params_for_log()}")
        for h, spec, img in jobs[:20]:
            print(f"  would run: {h:<9} {spec.key:<12} {img.image_id} ({img.wnid})")
        if len(jobs) > 20:
            print(f"  ... and {len(jobs) - 20} more")
        return 0
    if not jobs:
        print("Nothing to do.")
        return 0

    budget = Budget(limit_usd=budget_limit, spent_usd=prior_spend)
    t0 = time.perf_counter()
    started_at = datetime.now().isoformat(timespec="seconds")
    results = asyncio.run(_run_all(cfg, jobs, harnesses, models, outs, budget, max_turns, label))
    wall = time.perf_counter() - t0

    n_ok = sum(r == "complete" for r in results.values())
    n_err = sum(r == "error" for r in results.values())
    n_budget = sum(r == "budget" for r in results.values())
    manifest = {
        "run_id": run_id, "started_at": started_at, "finished_at": datetime.now().isoformat(timespec="seconds"),
        "wall_time_s": round(wall, 2), "argv": sys.argv[1:], "config": cfg["_meta"]["config_path"],
        "harnesses": harnesses, "models": [s.key for s in models], "n_images": len(images),
        "max_turns": max_turns, "budget_usd": budget_limit, "spent_usd_total": round(budget.spent_usd, 6),
        "prior_spend_usd": round(prior_spend, 6), "budget_stopped": n_budget > 0,
        "missing_price_flags": sorted(budget.missing_price_flags),
        "concurrency": {
            "models": {s.key: s.max_concurrency for s in models},
            "providers": {p: (cfg["providers"].get(p) or {}).get("max_concurrency") for p in {s.provider for s in models}},
            "max_concurrent_jobs": cfg["run"].get("max_concurrent_jobs"),
            "renderers": {k: v.get("max_parallel") for k, v in cfg["renderers"].items()},
        },
        "jobs": {f"{h}/{m}/{i}": r for (h, m, i), r in results.items()},
        "counts": {"complete": n_ok, "error": n_err, "not_started_budget": n_budget, "skipped_complete": len(skipped)},
    }
    write_json_atomic(runs_dir / f"run_{run_id}.json", manifest)
    print(f"\nDone in {wall:.1f}s: {n_ok} complete, {n_err} error, {n_budget} not started (budget), "
          f"{len(skipped)} skipped. Total spend on selected jobs: ${budget.spent_usd:.4f}")
    if budget.missing_price_flags:
        print(f"Note: price missing for {sorted(budget.missing_price_flags)} (counted as $0)")
    print(f"Manifest: {runs_dir / f'run_{run_id}.json'}")
    return 0 if n_err == 0 else 1


async def _run_all(cfg, jobs, harnesses, models, outs, budget, max_turns, label=lambda h: h):
    providers_cfg = cfg.get("providers", {}) or {}
    H_ALL = all_harnesses(cfg)
    run_hs = list(harnesses)
    judge_keys = {H_ALL[h]["judge"]["model"] for h in run_hs if H_ALL[h].get("judge")}
    judge_providers = {cfg["models"][k]["provider"] for k in judge_keys}   # may differ from the drawer's provider
    used_providers = {s.provider for s in models} | judge_providers
    provider_sems = {p: asyncio.Semaphore(int((providers_cfg.get(p) or {}).get("max_concurrency", 4)))
                     for p in used_providers}
    model_sems = {s.key: asyncio.Semaphore(s.max_concurrency) for s in models}
    judges: dict = {}                                       # judge model key -> adapter (harness option judge)
    job_sem = asyncio.Semaphore(int(cfg["run"].get("max_concurrent_jobs", 64)))
    adapters = {s.key: build_adapter(s, cfg) for s in models}
    seed = int(cfg["run"].get("canvas_seed", 0))
    renderers = {h: get_renderer_class(H_ALL[h]["renderer"]).from_config(cfg, H_ALL[h], seed) for h in run_hs}
    templates = {k: read_text(cfg["prompts"][k]) for k in ("user_initial", "user_feedback", "user_nudge")}
    # a harness variant may replace a user-message template (harness_variants.<h>.templates); baselines do not
    templates_h = {h: {**templates, **{k: read_text(v) for k, v in (H_ALL[h].get("templates") or {}).items()}}
                   for h in run_hs}
    systems = {h: build_system_prompt(cfg, h) for h in run_hs}   # fixed for the whole run (prompt cache)
    results: dict = {}

    async def one(h, spec, img):
        key = (label(h), spec.key, img.image_id)
        async with job_sem, model_sems[spec.key]:
            if budget.exceeded:
                results[key] = "budget"
                log.warning("budget $%.2f reached (spent $%.4f): not starting %s/%s/%s",
                            budget.limit_usd, budget.spent_usd, *key)
                return
            max_load = float(os.environ.get("C2I_MAX_LOAD", "0") or 0)   # opt-in: hold new images while the host is overloaded
            while max_load and os.getloadavg()[0] > max_load:
                log.info("load %.0f > %.0f: holding %s/%s/%s", os.getloadavg()[0], max_load, *key)
                await asyncio.sleep(60)
            log.info("start %s / %s / %s", *key)
            hb = h
            factory = None
            if H_ALL[hb].get("judge"):                        # realism judge (core/judge.py), a different model
                from core.judge import JudgeJob, make_judge_adapter
                jk = H_ALL[hb]["judge"]["model"]
                if jk not in judges:
                    judges[jk] = make_judge_adapter(cfg, jk)
                factory = (lambda image, h=hb, a=judges[jk]: JudgeJob(cfg, H_ALL[h], image, provider_sems, budget, a))
            ctx = JobContext(cfg=cfg, harness=label(h), harness_cfg=H_ALL[hb], system_prompt=systems[hb],
                             templates=templates_h[hb], adapter=adapters[spec.key], provider_sem=provider_sems[spec.provider],
                             renderer=renderers[hb], outputs=outs, budget=budget, max_turns=max_turns,
                             plugin_factory=factory)
            try:
                lg = await run_job(ctx, img)
                s = lg["summary"]
                results[key] = lg["status"]
                log.info("end   %s / %s / %s: %s after %d turns, $%.4f, %.1fs (api %.1fs, render %.1fs)%s",
                         *key, s["end_reason"], s["n_turns"], s["total_cost_usd"], s["wall_time_s"],
                         s["api_wait_s"], s["render_time_s"], f" error: {s['error']}" if s["error"] else "")
            except Exception as e:  # never let one job kill the run
                log.exception("job %s/%s/%s crashed: %s", *key, e)
                results[key] = "error"

    try:
        await asyncio.gather(*(one(h, s, i) for h, s, i in jobs))
    finally:
        for a in adapters.values():
            await a.aclose()
    return results


if __name__ == "__main__":
    sys.exit(main())
