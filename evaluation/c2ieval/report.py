"""summary.csv / summary.md / per_class.csv / turn_curves.png / compare_*.md"""
from __future__ import annotations

import csv
import math
from datetime import datetime
from pathlib import Path

from .pipeline import BASELINE_ORDER, DIST_METRICS, turn_order

LOWER_BETTER = {"cmmd", "cmmd_official", "kid", "kd_dinov2", "fid"}
LABEL = {"cmmd": "CMMD", "cmmd_official": "CMMD (official V-stat)", "kid": "KID", "kd_dinov2": "KD-DINOv2", "fid": "FID*",
         "pair_dino": "paired DINOv2", "pair_clip": "paired CLIP", "r1": "R@1", "r5": "R@5", "class_acc": "class acc.",
         "clipscore": "CLIPScore"}
COUNT_COLS = ["n_sources", "n_caption", "n_eval", "n_missing_image", "n_running", "n_missing_caption", "n_api_error",
              "n_job_error", "n_render_error", "n_blank", "n_no_log"]
DIGITS = {"cmmd": 3, "cmmd_official": 3, "kid": 2, "kd_dinov2": 3, "fid": 1, "pair_dino": 3, "pair_clip": 3,
          "r1": 3, "r5": 3, "class_acc": 3, "clipscore": 2}

# categorical slots (fixed order), chart chrome - dataviz reference palette, light mode
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def sort_rows(rows: list[dict]) -> list[dict]:
    def k(r):
        if r.get("row_type") == "baseline":
            return (0, BASELINE_ORDER.get(r.get("kind"), 9), "", "", 0)
        return (1, 0, r.get("harness", ""), r.get("model_key", ""), turn_order(str(r.get("turn", "final"))))
    return sorted(rows, key=k)


def _is_na(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or v == ""


def _fmt(v, nd=3) -> str:
    return "N/A" if _is_na(v) else f"{float(v):.{nd}f}"


def _cell(r: dict, m: str) -> str:
    v = r.get(m)
    if _is_na(v):
        return "N/A"
    nd = DIGITS.get(m, 3)
    lo, hi = r.get(f"{m}_lo"), r.get(f"{m}_hi")
    if _is_na(lo):
        return _fmt(v, nd)
    return f"{_fmt(v, nd)} [{_fmt(lo, nd)}, {_fmt(hi, nd)}]"


def metric_columns(per_image: list[str]) -> list[str]:
    cols = []
    for m in DIST_METRICS:
        cols += [m, f"{m}_lo", f"{m}_hi"]
    cols += ["cmmd_official", "fid_note"]
    for m in per_image:
        cols += [m, f"{m}_lo", f"{m}_hi"]
    return cols


def write_summary(results_dir: Path, rows: list[dict], per_image: list[str], cfg: dict) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = sort_rows(rows)
    head = ["row_type", "kind", "set", "harness", "model_key", "turn", "n_ref"] + COUNT_COLS
    cols = head + metric_columns(per_image) + ["kid_subset_size", "n_caption_eval", "n_caption_truncated", "notes"]
    with open(results_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("N/A" if c in r and r[c] is None else r.get(c, "")) for c in cols})

    arrow = lambda m: "↓" if m in LOWER_BETTER else "↑"  # noqa: E731
    mets = DIST_METRICS + per_image
    nb = cfg["bootstrap"]["n"]
    lvl = int(round(100 * float(cfg["bootstrap"]["ci"])))
    md = ["# Evaluation summary", "", f"Generated {datetime.now().isoformat(timespec='seconds')}. Each cell: point estimate "
          f"[{lvl}% bootstrap interval] ({nb} resamples, seed {cfg['bootstrap']['seed']}). ↓ lower is better, ↑ higher is better.", ""]
    md.append("| set | turn | n | " + " | ".join(f"{LABEL[m]} {arrow(m)}" for m in mets) + " | notes |")
    md.append("|" + "---|" * (len(mets) + 4))
    for r in rows:
        name = r["set"] if r.get("row_type") == "baseline" else f"{r['harness']} / {r['model_key']}"
        turn = "-" if r.get("row_type") == "baseline" else r.get("turn", "")
        cells = [_cell(r, m) for m in mets]
        md.append(f"| {'**' + name + '**' if r.get('row_type') == 'baseline' else name} | {turn} | {r.get('n_eval', '')} | "
                  + " | ".join(cells) + f" | {r.get('notes', '')} |")
    md += ["", "## Image counts (missing and failed images listed separately)", "",
           "| set | turn | sources | with caption | evaluated | missing image | of which running | missing caption | "
           "API error (not evaluated) | job error (evaluated) | render error (evaluated) | blank (evaluated) |", "|" + "---|" * 12]
    for r in rows:
        if r.get("row_type") == "baseline":
            continue
        g = lambda c: r.get(c, "")  # noqa: E731
        md.append(f"| {r['harness']} / {r['model_key']} | {r['turn']} | {g('n_sources')} | {g('n_caption')} | "
                  f"{g('n_eval')} | {g('n_missing_image')} | {g('n_running')} | {g('n_missing_caption')} | "
                  f"{g('n_api_error')} | {g('n_job_error')} | {g('n_render_error')} | {g('n_blank')} |")
    mc = cfg["metrics"]
    md += ["", "## Notes", "",
           f"- **CMMD**: CLIP {cfg['models']['clip']['name']} image features (L2-normalized), Gaussian RBF kernel "
           f"sigma={mc['cmmd']['sigma']}, x{mc['cmmd']['scale']:g}, estimator = {mc['cmmd']['estimator']} (unbiased = "
           "U-statistic without the kernel diagonal; the official code uses the V-statistic, column cmmd_official).",
           f"- **KID**: clean-fid Inception-v3 features, unbiased cubic-polynomial MMD², subset size = min(n_gen, n_ref, "
           f"{mc['kid']['max_subset_size']}), {mc['kid']['num_subsets']} subsets, x{mc['kid']['scale']:g}.",
           f"- **KD-DINOv2**: the KID estimator on {cfg['models']['dino']['name']} CLS features (not normalized, as in "
           f"dgm-eval), x{mc['kd_dinov2']['scale']:g}.",
           f"- **FID\\***: clean-fid Inception features, Fréchet distance (exact eigenvalue form), for reference only: below "
           f"{mc['fid']['min_samples']} samples FID is biased upwards. Its interval is the bootstrap interval shifted onto "
           "the point estimate (a resample holds only ~63% distinct images, which inflates every resampled FID).",
           "- **paired DINOv2 / paired CLIP**: cosine similarity between a generated image and its source photo. **R@1 / R@5**: "
           "DINOv2 nearest-neighbour retrieval of the own source photo among all sources. N/A for the real upper bound.",
           f"- **class acc.**: timm {cfg['models']['classifier']['name']}, 10-way over the logits of the 10 classes.",
           f"- **CLIPScore**: {mc['clipscore']['weight']:g} x max(cos(image, caption), 0); captions longer than "
           f"{mc['clipscore']['max_tokens']} tokens are truncated (counted in the notes column).",
           "- Intervals of the distribution metrics: the reference set is fixed and only the generated set is resampled; "
           "within-set kernel terms skip pairs of an image with its own duplicate.",
           "- Turn k: an image that ended before turn k contributes its final.png. Only image ids with both an image and a "
           "caption are evaluated."]
    (results_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def write_per_class(results_dir: Path, per_class: list[dict], per_image: list[str]) -> None:
    per_class = sorted(per_class, key=lambda r: (0 if r.get("row_type") == "baseline" else 1,
                                                 BASELINE_ORDER.get(r.get("kind"), 9), r.get("harness", ""),
                                                 r.get("model_key", ""), turn_order(str(r.get("turn") or "final")),
                                                 r.get("wnid", "")))
    cols = ["row_type", "kind", "set", "harness", "model_key", "turn", "wnid", "class_name", "n", "n_blank"]
    for m in per_image:
        cols += [m, f"{m}_lo", f"{m}_hi"]
    cols.append("notes")
    with open(results_dir / "per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in per_class:
            w.writerow({c: ("N/A" if c in r and r[c] is None else r.get(c, "")) for c in cols})


def plot_turn_curves(results_dir: Path, rows: list[dict], max_turns: int) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for fam in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "SimHei", "Source Han Sans SC"):
        if any(fam == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = [fam, "DejaVu Sans"]
            break
    plt.rcParams.update({"axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "text.color": INK, "axes.titlecolor": INK, "font.size": 10})

    gen = [r for r in rows if r.get("row_type") == "generated"]
    base = {r["kind"]: r for r in rows if r.get("row_type") == "baseline"}
    harnesses = sorted({r["harness"] for r in gen}) or ["(none)"]
    models = sorted({r["model_key"] for r in gen})
    color = {m: SERIES[i % len(SERIES)] for i, m in enumerate(models)}
    if len(models) > len(SERIES):
        print(f"warning: {len(models)} models > {len(SERIES)} palette slots; colours repeat")
    mets = [("cmmd", "CMMD ↓"), ("kid", "KID ↓"), ("pair_dino", "paired DINOv2 similarity ↑")]
    x_final = max_turns + 1.2
    fig, axes = plt.subplots(len(mets), len(harnesses), figsize=(4.6 * len(harnesses) + 1.6, 3.1 * len(mets)),
                             squeeze=False, sharex=True)
    base_style = {"real_upper": ("real upper bound", (0, (4, 2))), "real_vs_real": ("real vs real", (0, (1, 2))),
                  "blank": ("blank lower bound", (0, (6, 2, 1, 2)))}
    for ri, (m, title) in enumerate(mets):
        for ci_, h in enumerate(harnesses):
            ax = axes[ri][ci_]
            ax.set_facecolor("#ffffff")
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for mk in models:
                rs = sorted([r for r in gen if r["harness"] == h and r["model_key"] == mk and not _is_na(r.get(m))],
                            key=lambda r: turn_order(str(r["turn"])))
                if not rs:
                    continue
                c = color[mk]
                tr = [r for r in rs if r["turn"] != "final"]
                if tr:
                    xs = [int(r["turn"]) for r in tr]
                    ys = [float(r[m]) for r in tr]
                    lo = [float(r.get(f"{m}_lo", r[m])) if not _is_na(r.get(f"{m}_lo")) else float(r[m]) for r in tr]
                    hi = [float(r.get(f"{m}_hi", r[m])) if not _is_na(r.get(f"{m}_hi")) else float(r[m]) for r in tr]
                    ax.fill_between(xs, lo, hi, color=c, alpha=0.15, linewidth=0)
                    ax.plot(xs, ys, color=c, linewidth=2, marker="o", markersize=5, label=mk)
                fr = [r for r in rs if r["turn"] == "final"]
                if fr:
                    r = fr[0]
                    y = float(r[m])
                    lo = float(r[f"{m}_lo"]) if not _is_na(r.get(f"{m}_lo")) else y
                    hi = float(r[f"{m}_hi"]) if not _is_na(r.get(f"{m}_hi")) else y
                    ax.errorbar([x_final], [y], yerr=[[y - lo], [hi - y]], color=c, marker="D", markersize=6,
                                capsize=3, linewidth=1.5, label=None if tr else mk)
            for kind, (lab, ls) in base_style.items():
                b = base.get(kind)
                if b is None or _is_na(b.get(m)):
                    continue
                ax.axhline(float(b[m]), color=INK2, linewidth=1, linestyle=ls)
            ax.axvline(max_turns + 0.6, color=GRID, linewidth=1)
            ax.set_xticks(list(range(1, max_turns + 1)) + [x_final])
            ax.set_xticklabels([str(k) for k in range(1, max_turns + 1)] + ["final"])
            if ri == 0:
                ax.set_title(f"harness: {h}", fontsize=11)
            if ci_ == 0:
                ax.set_ylabel(title)
            if ri == len(mets) - 1:
                ax.set_xlabel("turn")
    handles, labels = [], []
    for ax in axes.flat:
        for hd, lb in zip(*ax.get_legend_handles_labels()):
            if lb not in labels:
                handles.append(hd)
                labels.append(lb)
    from matplotlib.lines import Line2D
    for kind, (lab, ls) in base_style.items():
        if kind in base:
            handles.append(Line2D([], [], color=INK2, linewidth=1, linestyle=ls))
            labels.append(lab)
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 7), frameon=False,
                   bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.005, "colour = model_key; shading / error bars = 95% bootstrap interval; grey dashed = reference baselines; final on the right",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    out = results_dir / "turn_curves.png"
    fig.savefig(out, dpi=150, facecolor="#ffffff")
    plt.close(fig)
    return out


def write_compare(results_dir: Path, res: dict) -> tuple[Path, Path]:
    import re
    safe = lambda s: re.sub(r"[^A-Za-z0-9._-]+", "_", s)  # noqa: E731
    stem = f"compare_{safe(res['a'])}__vs__{safe(res['b'])}"
    cols = ["metric", "better", "a", "b", "diff", "diff_lo", "diff_hi", "significant", "winner"]
    with open(results_dir / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for m in res["metrics"]:
            w.writerow(m)
    md = [f"# Paired comparison: A = {res['a']}  vs  B = {res['b']}", "",
          f"Common image ids: {res['n_common']} (A has {res['n_a']}, B has {res['n_b']}). Difference = A − B; "
          "the interval is a paired bootstrap over the common image ids.", ""]
    if res.get("note"):
        md += [f"**{res['note']}**", ""]
    if res.get("error"):
        md.append(f"**Cannot compare: {res['error']}**")
    else:
        md += ["| metric | direction | A | B | A − B [95% CI] | significant | better |", "|---|---|---|---|---|---|---|"]
        for m in res["metrics"]:
            nd = DIGITS.get(m["metric"], 3) + 1
            md.append(f"| {LABEL.get(m['metric'], m['metric'])} | {'↓' if m['better'] == 'lower' else '↑'} | "
                      f"{_fmt(m['a'], nd)} | {_fmt(m['b'], nd)} | {_fmt(m['diff'], nd)} "
                      f"[{_fmt(m['diff_lo'], nd)}, {_fmt(m['diff_hi'], nd)}] | "
                      f"{'too few samples' if m['significant'] is None else ('yes' if m['significant'] else 'no')} | "
                      f"{m['winner'] or '-'} |")
    p = results_dir / f"{stem}.md"
    p.write_text("\n".join(md) + "\n", encoding="utf-8")
    return p, results_dir / f"{stem}.csv"
