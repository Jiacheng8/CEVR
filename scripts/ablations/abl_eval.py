#!/usr/bin/env python
"""Ablation evaluator: the 9 main-table metrics for any named image sets + paired bootstrap differences.

Same estimators, reference set (12,790 scene10 photos), preprocessing and bootstrap (1,000 resamples, seed 0,
95% percentile intervals) as scripts/metric_battery.py, so a set evaluated here on the main 100 ids reproduces
the main table. Offline: no API calls.

    from scripts.ablations.abl_eval import evaluate
    res = evaluate({"name": [path_of_id1, path_of_id2, ...], ...}, pairs=[("A", "B"), ...], device="cuda:5")

Every set must list the images of the same caption ids in the same order (pairing is by position).
Returns {"n", "sets": {name: {metric: {point, lo, hi}}}, "pairs": {"A - B": {metric: {diff, lo, hi, sig}}}}.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "evaluation")]
import metric_battery as MB  # noqa: E402
from c2ieval import metrics as M  # noqa: E402
from c2ieval.config import load_config, resolve  # noqa: E402
from c2ieval.data import load_reference  # noqa: E402
from c2ieval.features import FeatureEngine  # noqa: E402
from c2ieval.preprocess import preprocess_params  # noqa: E402

log = logging.getLogger("abl_eval")

# (column, higher_better, format) - the main table's 9 metrics
METRICS = [("CMMD", False, "{:.3f}"), ("KD-DINOv2", False, "{:.3f}"), ("KID", False, "{:.2f}"),
           ("Color KD", False, "{:.3f}"), ("FD-DINOv2", False, "{:.0f}"), ("FD-CLIP", False, "{:.1f}"),
           ("Realism", True, "{:.3f}"), ("Recall", True, "{:.3f}"), ("Coverage x100", True, "{:.2f}")]

_REF: dict = {}


def _color(paths, pp, dev):
    dl = torch.utils.data.DataLoader(MB._DS(paths, pp), batch_size=32, num_workers=8, shuffle=False)
    out = []
    for _, u8 in dl:
        x = u8.to(dev).permute(0, 3, 1, 2).float() / 255.0
        with torch.no_grad():
            out.append(MB.color_feats(x).cpu())
    return torch.cat(out).numpy()


def _reference(cfg, pp, dev):
    if "old" not in _REF:
        ref_paths = [e["path"] for e in load_reference(cfg)]
        eng = FeatureEngine(cfg, resolve(cfg["paths"]["cache_dir"]), dev)
        _REF["eng"] = eng
        _REF["old"] = eng.image_features(ref_paths, kinds=("clip", "dino", "inception"), desc="reference")
        # reference colour features: the metric battery's cached file (same 12,790 paths)
        _REF["color"] = MB.extract_new(ref_paths, pp, dev, "ref", MB.SWD_REF_PER_IMG)["color"]
        _REF["knn"] = MB.KNNMetrics(_REF["old"]["dino"], dev)
    return _REF


def evaluate(sets: dict[str, list[str]], pairs: list[tuple[str, str]] = (), device: str = "cuda:0") -> dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(device)
    cfg = load_config(MB.CFG_PATH)
    pp = preprocess_params(cfg)
    ns = {len(v) for v in sets.values()}
    assert len(ns) == 1, f"sets differ in size: { {k: len(v) for k, v in sets.items()} }"
    n = ns.pop()
    ref = _reference(cfg, pp, dev)
    R = ref["old"]
    idx = M.bootstrap_idx(n, MB.N_BOOT, MB.SEED)
    reps: dict = {}           # set -> metric -> (point, replicates)
    for name, paths in sets.items():
        G = ref["eng"].image_features(paths, kinds=("clip", "dino", "inception"), desc=name)
        r = {}
        o = M.CMMD(G["clip"], R["clip"], 10.0, 1000.0, dev, ref_const=ref.get("cmmd_const"))
        ref["cmmd_const"] = o.ref_const
        r["CMMD"] = (o.point("unbiased"), o.replicates(idx, "unbiased"))
        cache = ref.setdefault("kd_cache", {})
        o = M.SubsetPolyMMD(G["dino"], R["dino"], 3, None, 1.0, 100, 1000, 0, 1.0, dev, ref_cache=cache,
                            ref_cache_key="kd|dino")
        r["KD-DINOv2"] = (o.point(), o.replicates(idx))
        o = M.SubsetPolyMMD(G["inception"], R["inception"], 3, None, 1.0, 100, 1000, 0, 1000.0, dev, ref_cache=cache,
                            ref_cache_key="kd|inception")
        r["KID"] = (o.point(), o.replicates(idx))
        g, rr = MB.standardize(_color(paths, pp, dev), ref["color"])
        o = M.SubsetPolyMMD(g, rr, 3, None, 1.0, 100, 1000, 0, 1.0, dev, ref_cache=cache, ref_cache_key="color")
        r["Color KD"] = (o.point(), o.replicates(idx))
        for col, space in (("FD-DINOv2", "dino"), ("FD-CLIP", "clip")):
            st = ref.setdefault("fd_stats", {})
            o = M.FID(G[space], R[space], dev, ref_stats=st.get(space))
            st[space] = o.ref_stats
            r[col] = (o.point(), o.replicates(idx))
        knn = ref["knn"]
        per = knn.per_sample(G["dino"])
        r["Realism"] = (float(per["realism"].mean()), M.mean_replicates(per["realism"], idx))
        Gt = torch.as_tensor(G["dino"], dtype=torch.float32, device=dev)
        for j, col in enumerate(("Recall", "Coverage x100")):
            sc = 100.0 if j == 1 else 1.0
            full = knn.set_level(per["D"], Gt, torch.arange(n, device=dev))[j] * sc
            rp = np.array([knn.set_level(per["D"], Gt, torch.unique(b.to(dev)))[j] for b in idx]) * sc
            r[col] = (full, rp)
        reps[name] = r
        log.info("%s: %s", name, ", ".join(f"{k} {v[0]:.4g}" for k, v in r.items()))
    out = {"n": n, "sets": {}, "pairs": {}}
    for name, r in reps.items():
        out["sets"][name] = {}
        for k, (pt, rp) in r.items():
            lo, hi = M.ci(rp, 0.95)
            out["sets"][name][k] = {"point": float(pt), "lo": float(lo), "hi": float(hi)}
    for a, b in pairs:
        d = {}
        for col, hb, _ in METRICS:
            diff = reps[a][col][1] - reps[b][col][1]
            lo, hi = M.ci(diff, 0.95)
            better = (lo > 0) if hb else (hi < 0)
            worse = (hi < 0) if hb else (lo > 0)
            d[col] = {"diff": float(reps[a][col][0] - reps[b][col][0]), "lo": float(lo), "hi": float(hi),
                      "sig": "better" if better else ("worse" if worse else "n.s.")}
        out["pairs"][f"{a} - {b}"] = d
    return out
