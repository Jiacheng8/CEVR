#!/usr/bin/env python
"""Ablations 2-5: finish, evaluate, compare, write per-experiment results.json
(summary.md / summary.csv: scripts/ablations/write_report.py).

Offline (no API calls). Every image gets the same finishing as the main table (core/finishing.camera_jpeg):
3D harnesses: the composite before the preview finishing (final_raw.png); Canvas 2D: final.png. For the judge
variants these are the judge-picked turn's images; without a judge, the last turn's.
Pairs are by caption id (sorted ids; bootstrap over captions, 1,000 resamples, seed 0).

    python scripts/ablations/summarize.py --device cuda:0 [--only exp2 exp3 exp4 exp5]
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "harness")]
from core.finishing import camera_jpeg  # noqa: E402
from scripts.ablations.abl_eval import METRICS, evaluate  # noqa: E402

H = ROOT / "harness/outputs"
IMG = H / "ablations"
OUT = ROOT / "results/ablations"
MODEL = "astra-6.2"

# variant -> (run folder, image file, description)
RUNS = {
    "Full harness (paintover_judge_tools)": ("paintover_judge_tools__scene10", "final_raw.png"),
    "No judge (paintover_tools)": ("paintover_tools__scene10", "final_raw.png"),
    "No parts / scene kit (paintover_judge_noparts)": ("paintover_judge_noparts__scene10", "final_raw.png"),
    "Canvas 2D": ("canvas2d__scene10", "final.png"),
    "Canvas 2D + judge (canvas2d_judge)": ("canvas2d_judge__scene10", "final.png"),
    "Raw Blender": ("blender_plain__scene10", "final.png"),
}
FULL, C2D = "Full harness (paintover_judge_tools)", "Canvas 2D"
# Extra rows: what the judge variants were meant to output. In the paintover runs final_raw.png is the LAST turn's
# composite (PaintoverSession has no current_raw_png(), so the judge-picked turn's raw image is never passed on);
# the picked turn's composite is rebuilt from the per-turn turn_<k>_raw.png files (k = the latest turn <= the picked
# turn that ran code). canvas2d_judge's final.png is the picked turn; final_last.png is its last turn.
PICKED = {"Full harness, judge-picked turn": "paintover_judge_tools__scene10",
          "No parts / scene kit, judge-picked turn": "paintover_judge_noparts__scene10"}
EXTRA = {"Canvas 2D + judge, last turn": ("canvas2d_judge__scene10", "final_last.png")}


def picked_raw(run, i):
    d = H / run / MODEL / i
    ft = json.load(open(d / "log.json"))["meta"].get("final_turn")
    if ft is None:
        return d / "final_raw.png"
    for k in range(int(ft), 0, -1):
        if (d / f"turn_{k}_raw.png").exists():
            return d / f"turn_{k}_raw.png"
    return d / "final_raw.png"


def ids(n):
    return sorted(json.load(open(OUT / "caption_ids.json"))[f"ids{n}"])


def finished(name, run, fn, id_list, src_dir=None):
    """Paths of camera_jpeg-finished copies (cached under harness/outputs/ablations/finished/)."""
    tag = name.split(" (")[0].replace(" ", "_").replace("/", "-")
    out = []
    for i in id_list:
        o = IMG / "finished" / tag / i / "final.png"
        if not o.exists():
            if callable(fn):
                src = fn(i)
            else:
                src = (src_dir / i / fn) if src_dir else (H / run / MODEL / i / fn)
            o.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(camera_jpeg(np.asarray(Image.open(src).convert("RGB")))).save(o)
        out.append(str(o))
    return out


def run_stats(run, id_list):
    """Per-image API cost (drawer + judge), wall time, turns and failures of a run on these ids."""
    cost, wall, turns, prob = [], [], [], []
    missing = []
    for i in id_list:
        f = H / run / MODEL / i / "log.json"
        if not f.exists():
            missing.append(i)
            continue
        lg = json.load(open(f))
        s = lg["summary"]
        cost.append(s.get("total_cost_with_reviewer_usd") or s.get("total_cost_usd") or 0.0)
        wall.append(s.get("wall_time_s") or 0.0)
        turns.append(s.get("n_turns") or 0)
        errs = sum(1 for t in lg["turns"] if t.get("errors"))
        timeouts = sum(1 for t in lg["turns"] if "exceeded 600 s" in str(t.get("errors") or ""))
        if lg["status"] != "complete" or s.get("error"):
            prob.append(f"{i}: job {lg['status']} ({s.get('error')})")
        elif errs:
            prob.append(f"{i}: {errs} turn(s) with a render error ({timeouts} Blender timeout(s)); final image evaluated")
    return {"n_logs": len(cost), "missing": missing, "cost_per_image_usd": float(np.mean(cost)) if cost else None,
            "median_wall_s": float(np.median(wall)) if wall else None, "mean_turns": float(np.mean(turns)) if turns else None,
            "problems": prob}


def experiment(name, sets, pairs, id_list, device, stats):
    res = evaluate(sets, pairs, device=device)
    res["ids"] = id_list
    res["run_stats"] = stats
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--only", nargs="*", default=["exp2", "exp3", "exp4", "exp5"])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    i50, i100 = ids(50), ids(100)

    def S(v, id_list):
        if v in PICKED:
            return finished(v, None, lambda i, r=PICKED[v]: picked_raw(r, i), id_list)
        run, fn = RUNS[v] if v in RUNS else EXTRA[v]
        return finished(v, run, fn, id_list)

    if "exp2" in a.only:
        v = "No judge (paintover_tools)"
        P = "Full harness, judge-picked turn"
        experiment("exp2_no_judge", {FULL: S(FULL, i50), P: S(P, i50), v: S(v, i50)}, [(v, FULL), (v, P), (P, FULL)], i50, a.device,
                   {k: run_stats(RUNS[k][0], i50) for k in (FULL, v)})
    if "exp3" in a.only:
        v = "No parts / scene kit (paintover_judge_noparts)"
        P, PN = "Full harness, judge-picked turn", "No parts / scene kit, judge-picked turn"
        experiment("exp3_no_parts", {FULL: S(FULL, i50), v: S(v, i50), P: S(P, i50), PN: S(PN, i50)},
                   [(v, FULL), (PN, P)], i50, a.device,
                   {k: run_stats(RUNS[k][0], i50) for k in (FULL, v)})
    if "exp4" in a.only:
        v = "Canvas 2D + judge (canvas2d_judge)"
        L = "Canvas 2D + judge, last turn"
        experiment("exp4_canvas2d_judge", {FULL: S(FULL, i50), C2D: S(C2D, i50), v: S(v, i50), L: S(L, i50)},
                   [(v, C2D), (v, FULL), (L, C2D), (L, FULL), (FULL, C2D)], i50, a.device,
                   {k: run_stats(RUNS[k][0], i50) for k in (FULL, C2D, v)})
    if "exp5" in a.only:
        rep = IMG / "exp5_nodev"
        have = [i for i in i100 if (rep / "control" / i / "final_raw.png").exists() and (rep / "nodev" / i / "final_raw.png").exists()]
        sets = {FULL: S(FULL, have),
                "Replay, development on (control)": finished("Replay control", None, "final_raw.png", have, rep / "control"),
                "Replay, no development (no haze, no metering)": finished("Replay nodev", None, "final_raw.png", have, rep / "nodev")}
        ctl, nod = "Replay, development on (control)", "Replay, no development (no haze, no metering)"
        # replay fidelity: mean absolute pixel difference of the control replay vs the run's own image
        fid = []
        for i in have:
            x = np.asarray(Image.open(rep / "control" / i / "final_raw.png").convert("RGB"), np.float32)
            y = np.asarray(Image.open(H / RUNS[FULL][0] / MODEL / i / "final_raw.png").convert("RGB"), np.float32)
            fid.append(float(np.abs(x - y).mean()))
        errs = {}
        for m in ("control", "nodev"):
            for i in have:
                r = json.load(open(rep / m / i / "replay.json"))
                if r["errors"]:
                    errs[f"{m}/{i}"] = r["errors"]
        res = experiment("exp5_no_development", sets, [(nod, ctl), (nod, FULL), (ctl, FULL)], have, a.device,
                         {"replay_fidelity_mean_abs_diff_0_255": float(np.mean(fid)), "per_image_mad": dict(zip(have, fid)),
                          "replay_errors": errs, "n": len(have)})
        print("exp5 n", res["n"], "control vs run MAD", np.mean(fid))
    print("results written; build summary.md / summary.csv with scripts/ablations/write_report.py")


if __name__ == "__main__":
    main()
