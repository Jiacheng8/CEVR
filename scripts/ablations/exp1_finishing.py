#!/usr/bin/env python
"""Ablation 1 (free): which finishing step matters. 3 methods x 4 finishing settings on the main 100 captions.

Unfinished images (astra-6.2, scene10 main run): Canvas 2D final.png, Raw Blender final.png, Ours final_raw.png (the
last turn's composite before the preview development; the image the main table finishes). Settings (core/finishing.finish):
none, levels only (auto-levels + saturation x0.9), JPEG only (q60 4:2:0), both (= camera_jpeg, the main table).
Also: tone statistics of the unfinished images (luminance mean, contrast = luminance std, HSV saturation mean).

    python scripts/ablations/exp1_finishing.py --device cuda:0 [--check]
--check first re-evaluates the main table's finished sets and asserts that the numbers match.
"""
import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "harness")]
from core.finishing import finish  # noqa: E402
from scripts.ablations.abl_eval import METRICS, evaluate  # noqa: E402

H = ROOT / "harness/outputs"
IMG = H / "ablations/exp1_finishing"
OUT = ROOT / "results/ablations/exp1_finishing"
METHODS = {"Canvas 2D": ("canvas2d__scene10", "final.png"), "Raw Blender": ("blender_plain__scene10", "final.png"),
           "Ours": ("paintover_judge_tools__scene10", "final_raw.png")}
SETTINGS = {"none": (False, False), "levels only": (True, False), "JPEG only": (False, True), "both": (True, True)}
LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def ids100():
    return sorted(json.load(open(ROOT / "results/ablations/caption_ids.json"))["ids100"])


def build(ids):
    paths = {}
    for m, (run, fn) in METHODS.items():
        for s, (lv, jp) in SETTINGS.items():
            key = f"{m} | {s}"
            paths[key] = []
            for i in ids:
                o = IMG / f"{m.replace(' ', '_')}__{s.replace(' ', '_')}" / i / "final.png"
                if not o.exists():
                    o.parent.mkdir(parents=True, exist_ok=True)
                    u8 = np.asarray(Image.open(H / run / "astra-6.2" / i / fn).convert("RGB"))
                    Image.fromarray(finish(u8, levels=lv, compress=jp)).save(o)
                paths[key].append(str(o))
    return paths


def tone_stats(ids):
    rows = []
    for m, (run, fn) in METHODS.items():
        L, C, S = [], [], []
        for i in ids:
            x = np.asarray(Image.open(H / run / "astra-6.2" / i / fn).convert("RGB"), np.float32) / 255
            y = x @ LUMA
            mx, mn = x.max(2), x.min(2)
            L.append(y.mean()); C.append(y.std()); S.append(np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0).mean())
        rows.append((m, L, C, S))
    # the same statistics of the 100 source photos (evaluation side only: not seen by any harness)
    L, C, S = [], [], []
    for i in ids:
        x = np.asarray(Image.open(H / "s10_real_src/astra-6.2" / i / "final.png").convert("RGB"), np.float32) / 255
        y = x @ LUMA
        mx, mn = x.max(2), x.min(2)
        L.append(y.mean()); C.append(y.std()); S.append(np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0).mean())
    rows.append(("Real photographs (sources)", L, C, S))
    return [{"set": m, "luminance_mean": float(np.mean(l)), "contrast_luma_std": float(np.mean(c)),
             "saturation_mean": float(np.mean(s)), "n": len(l)} for m, l, c, s in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    ids = ids100()
    if a.check:   # the evaluator must reproduce the main table (metric_battery, astra-6.2)
        main_sets = {m: [str(H / d / "astra-6.2" / i / "final.png") for i in ids]
                     for m, d in (("Canvas 2D", "s10_canvas2d_fin"), ("Raw Blender", "s10_plain_fin"), ("Ours", "s10_ours_fin"))}
        r = evaluate(main_sets, device=a.device)
        bat = {(x["space"], x["metric"]): x for x in json.load(open(H / "report/metric_battery/battery_astra-6.2.json"))["rows"]}
        keymap = {"CMMD": ("clip", "MMD-RBF", 1), "KD-DINOv2": ("dino", "KD", 1), "KID": ("inception", "KD", 1),
                  "Color KD": ("color", "KD", 1), "FD-DINOv2": ("dino", "FD", 1), "FD-CLIP": ("clip", "FD", 1),
                  "Realism": ("dino", "realism", 1), "Recall": ("dino", "recall", 1), "Coverage x100": ("dino", "coverage", 100)}
        worst = 0.0
        for m in main_sets:
            for col, (sp, mt, sc) in keymap.items():
                ref = bat[(sp, mt)][m]["point"] * sc
                got = r["sets"][m][col]["point"]
                worst = max(worst, abs(got - ref) / max(abs(ref), 1e-9))
                print(f"check {m:12s} {col:14s} main {ref:.4f}  here {got:.4f}")
        print(f"max relative deviation from the main table: {worst:.2e}")
        assert worst < 1e-3, "evaluator does not reproduce the main table"
    paths = build(ids)
    pairs = [(f"{m} | {s}", f"{m} | none") for m in METHODS for s in SETTINGS if s != "none"]
    pairs += [(f"Ours | {s}", f"{b} | {s}") for s in SETTINGS for b in ("Canvas 2D", "Raw Blender")]
    res = evaluate(paths, pairs, device=a.device)
    res["tone_unfinished"] = tone_stats(ids)
    res["ids"] = ids
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "finishing", "n"] + [c for c, _, _ in METRICS] + [f"{c}_lo" for c, _, _ in METRICS]
                   + [f"{c}_hi" for c, _, _ in METRICS])
        for k, v in res["sets"].items():
            m, s = k.split(" | ")
            w.writerow([m, s, res["n"]] + [v[c]["point"] for c, _, _ in METRICS] + [v[c]["lo"] for c, _, _ in METRICS]
                       + [v[c]["hi"] for c, _, _ in METRICS])
    print("wrote", OUT / "results.json")


if __name__ == "__main__":
    main()
