#!/usr/bin/env python
"""Evaluate code2img generated images against ImageNet (Imagenette) real images.

  python evaluate.py --harness all --model all --turns all
  python evaluate.py --harness s10_ours_fin --model astra-6.2 --turns final
  python evaluate.py --compare svg/astra-6.2 canvas2d/astra-6.2          # final turn by default
  python evaluate.py --compare svg/astra-6.2/3 svg/fable-5.2/3

Outputs (results/): summary.csv, summary.md, per_class.csv, turn_curves.png, compare_*.{md,csv}.
Features are cached per image and rows per (config, turn); re-running only computes what changed.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS (must precede CUDA init)
# Cap CPU thread pools before numpy/torch load: on a loaded many-core machine the default
# (one BLAS thread per core) makes even small numpy matmuls take seconds.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, os.environ.get("C2I_CPU_THREADS", "8"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from c2ieval.config import load_config  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="config.yaml (default: next to this script)")
    ap.add_argument("--harness", nargs="+", default=["all"])
    ap.add_argument("--model", nargs="+", default=["all"])
    ap.add_argument("--turns", nargs="+", default=["all"], help="all | final | turn numbers (e.g. 1 3 final)")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"),
                    help="paired comparison of two configs, each harness/model_key[/turn] (turn defaults to final)")
    ap.add_argument("--outputs-dir", default=None, help="override paths.outputs_dir")
    ap.add_argument("--results-dir", default=None, help="override paths.results_dir")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--n-bootstrap", type=int, default=None)
    ap.add_argument("--no-baselines", action="store_true", help="skip the three reference baselines")
    ap.add_argument("--force", action="store_true", help="recompute rows even if cached (features stay cached)")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "urllib3", "huggingface_hub", "filelock", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = load_config(args.config)
    if args.batch_size:
        cfg["runtime"]["batch_size"] = args.batch_size
    if args.n_bootstrap is not None:
        cfg["bootstrap"]["n"] = args.n_bootstrap

    from c2ieval import report
    from c2ieval.pipeline import Evaluator

    ev = Evaluator(cfg, outputs_dir=args.outputs_dir, results_dir=args.results_dir, device=args.device,
                   force=args.force)
    logging.getLogger("evaluate").info("device %s | outputs %s | results %s", ev.device, ev.outputs_dir,
                                       ev.results_dir)
    ev.results_dir.mkdir(parents=True, exist_ok=True)

    if args.compare:
        res = ev.compare(*args.compare)
        md, csvp = report.write_compare(ev.results_dir, res)
        print(md.read_text(encoding="utf-8"))
        print(f"written: {md}, {csvp}")
        return 0 if not res.get("error") else 1

    full_scan = all("all" in x for x in (args.harness, args.model, args.turns))
    ev.run(args.harness, args.model, args.turns, baselines=not args.no_baselines, prune=full_scan)
    cached = ev.all_cached_rows()
    rows = [d["row"] for d in cached]
    per_class = [r for d in cached for r in d.get("per_class", [])]
    report.write_summary(ev.results_dir, rows, ev.metric_names, cfg)
    report.write_per_class(ev.results_dir, per_class, ev.metric_names)
    outs = [ev.results_dir / "summary.csv", ev.results_dir / "summary.md", ev.results_dir / "per_class.csv"]
    if not args.no_plot:
        outs.append(report.plot_turn_curves(ev.results_dir, rows, int(cfg["max_turns"])))
    print((ev.results_dir / "summary.md").read_text(encoding="utf-8"))
    print("written:", ", ".join(str(p) for p in outs))
    extracted = {k: v for k, v in ev.engine.n_extracted.items() if v}
    print("newly extracted features:", extracted or "none (all from cache)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
