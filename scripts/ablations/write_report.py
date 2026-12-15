#!/usr/bin/env python
"""Write results/ablations/summary.md and summary.csv from the per-experiment results.json files (no evaluation here).

    python scripts/ablations/write_report.py
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "harness")]
from scripts.ablations.abl_eval import METRICS  # noqa: E402

OUT = ROOT / "results/ablations"
FULL = "Full harness (paintover_judge_tools)"
COLS = [c for c, _, _ in METRICS]
FMT = {c: f for c, _, f in METRICS}
HB = {c: hb for c, hb, _ in METRICS}

# (experiment folder, variant, reference for the Δ columns, [extra comparisons shown in the text])
ROWS = [
    ("exp2_no_judge", FULL, None),
    ("exp2_no_judge", "Full harness, judge-picked turn", FULL),
    ("exp2_no_judge", "No judge (paintover_tools)", FULL),
    ("exp3_no_parts", "No parts / scene kit (paintover_judge_noparts)", FULL),
    ("exp3_no_parts", "No parts / scene kit, judge-picked turn", "Full harness, judge-picked turn"),
    ("exp4_canvas2d_judge", "Canvas 2D", FULL),
    ("exp4_canvas2d_judge", "Canvas 2D + judge (canvas2d_judge)", FULL),
    ("exp4_canvas2d_judge", "Canvas 2D + judge, last turn", FULL),
    ("exp5_no_development", FULL, None),
    ("exp5_no_development", "Replay, development on (control)", FULL),
    ("exp5_no_development", "Replay, no development (no haze, no metering)", FULL),
]
SHORT = {"exp2_no_judge": "2", "exp3_no_parts": "3", "exp4_canvas2d_judge": "4", "exp5_no_development": "5"}
RUNSTAT_KEY = {"Canvas 2D": "Canvas 2D", FULL: FULL, "No judge (paintover_tools)": "No judge (paintover_tools)",
               "No parts / scene kit (paintover_judge_noparts)": "No parts / scene kit (paintover_judge_noparts)",
               "Canvas 2D + judge (canvas2d_judge)": "Canvas 2D + judge (canvas2d_judge)"}


def load(exp):
    return json.load(open(OUT / exp / "results.json"))


def pair(r, a, b):
    """(diff, lo, hi, sig) of a - b; a reversed pair is negated."""
    if f"{a} - {b}" in r["pairs"]:
        return r["pairs"][f"{a} - {b}"], 1
    if f"{b} - {a}" in r["pairs"]:
        return r["pairs"][f"{b} - {a}"], -1
    return None, 0


def dstr(p, s, c, digits=3):
    if p is None:
        return "-"
    d, lo, hi = s * p[c]["diff"], s * p[c]["lo"], s * p[c]["hi"]
    lo, hi = min(lo, hi), max(lo, hi)
    star = "*" if p[c]["sig"] != "n.s." else ""
    return f"{d:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]{star}"


def num(v, f):
    return "-" if v is None else f.format(v)


def main():
    R = {e: load(e) for e in {e for e, _, _ in ROWS}}
    e0 = json.load(open(OUT / "exp0_picked_turn/results.json"))
    e1 = load("exp1_finishing")
    csv_rows = []

    # ---------------------------------------------------------------- main ablation table (exp2-5)
    hdr = ("| exp | variant | n | " + " | ".join(f"{c} {'↑' if HB[c] else '↓'}" for c in COLS)
           + " | $/image | median s | mean turns | ΔCMMD vs full [95% CI] | ΔKD-DINOv2 vs full [95% CI] |")
    T = [hdr, "|" + "---|" * (len(COLS) + 8)]
    for exp, v, ref in ROWS:
        r = R[exp]
        st = (r.get("run_stats") or {}).get(RUNSTAT_KEY.get(v, ""), {})
        st = st if isinstance(st, dict) else {}
        p, s = pair(r, v, ref) if ref else (None, 0)
        T.append(f"| {SHORT[exp]} | {v} | {r['n']} | " + " | ".join(FMT[c].format(r["sets"][v][c]["point"]) for c in COLS)
                 + f" | {num(st.get('cost_per_image_usd'), '{:.2f}')} | {num(st.get('median_wall_s'), '{:.0f}')}"
                 + f" | {num(st.get('mean_turns'), '{:.1f}')} | {dstr(p, s, 'CMMD')} | {dstr(p, s, 'KD-DINOv2')} |")
        row = {"experiment": exp, "variant": v, "drawer": "astra-6.2", "finishing": "camera_jpeg", "n_captions": r["n"],
               "reference": ref or ""}
        row.update({c: r["sets"][v][c]["point"] for c in COLS})
        row.update({"cost_per_image_usd": st.get("cost_per_image_usd"), "median_wall_s": st.get("median_wall_s"),
                    "mean_turns": st.get("mean_turns")})
        for c in ("CMMD", "KD-DINOv2"):
            for k in ("diff", "lo", "hi", "sig"):
                val = None if p is None else p[c][k]
                if p is not None and k in ("diff", "lo", "hi"):
                    val = s * val
                row[f"d_{c}_vs_ref_{k}"] = val
            if p is not None and s < 0:
                row[f"d_{c}_vs_ref_lo"], row[f"d_{c}_vs_ref_hi"] = sorted((row[f"d_{c}_vs_ref_lo"], row[f"d_{c}_vs_ref_hi"]))
        csv_rows.append(row)

    # extra comparisons (all 9 metrics)
    def full_pairs(exp, a, b):
        r = R[exp] if exp in R else exp
        p, s = pair(r, a, b)
        return f"| {a} − {b} | " + " | ".join(dstr(p, s, c, 3 if c not in ("FD-DINOv2", "KID", "FD-CLIP") else 2)
                                           for c in COLS) + " |"
    XH = "| comparison (n=50 unless noted) | " + " | ".join(COLS) + " |"
    X = [XH, "|---|" + "---|" * len(COLS),
         full_pairs("exp2_no_judge", "No judge (paintover_tools)", FULL),
         full_pairs("exp2_no_judge", "No judge (paintover_tools)", "Full harness, judge-picked turn"),
         full_pairs("exp3_no_parts", "No parts / scene kit (paintover_judge_noparts)", FULL),
         full_pairs("exp3_no_parts", "No parts / scene kit, judge-picked turn", "Full harness, judge-picked turn"),
         full_pairs("exp4_canvas2d_judge", "Canvas 2D + judge (canvas2d_judge)", "Canvas 2D"),
         full_pairs("exp4_canvas2d_judge", "Canvas 2D + judge, last turn", "Canvas 2D"),
         full_pairs("exp4_canvas2d_judge", "Canvas 2D + judge (canvas2d_judge)", FULL),
         full_pairs("exp4_canvas2d_judge", FULL, "Canvas 2D"),
         full_pairs("exp5_no_development", "Replay, no development (no haze, no metering)", "Replay, development on (control)"),
         ]

    # ---------------------------------------------------------------- exp0: picked vs last turn
    P0 = ["| drawer | images whose picked turn ≠ last turn | CMMD last → picked | KD-DINOv2 last → picked | Δ CMMD [95% CI] | Δ KD-DINOv2 [95% CI] | other metrics with a significant Δ |",
          "|---|---|---|---|---|---|---|"]
    for m, r in e0.items():
        L, P = f"Ours {m}, last turn (main table)", f"Ours {m}, judge-picked turn"
        p, s = pair(r, P, L)
        sig = [f"{c} {s * p[c]['diff']:+.3f} ({'better' if p[c]['sig'] == 'better' else 'worse'})" for c in COLS
               if p[c]["sig"] != "n.s." and c not in ("CMMD", "KD-DINOv2")]
        P0.append(f"| {m} | {len(r['changed_ids'])} / {r['n']} | {r['sets'][L]['CMMD']['point']:.3f} → {r['sets'][P]['CMMD']['point']:.3f}"
                  f" | {r['sets'][L]['KD-DINOv2']['point']:.3f} → {r['sets'][P]['KD-DINOv2']['point']:.3f}"
                  f" | {dstr(p, s, 'CMMD')} | {dstr(p, s, 'KD-DINOv2')} | {', '.join(sig) or 'none'} |")
        for name in (L, P):
            row = {"experiment": "exp0_picked_turn", "variant": name, "drawer": m, "finishing": "camera_jpeg",
                   "n_captions": r["n"], "reference": L if name == P else ""}
            row.update({c: r["sets"][name][c]["point"] for c in COLS})
            for c in ("CMMD", "KD-DINOv2"):
                for k in ("diff", "lo", "hi", "sig"):
                    row[f"d_{c}_vs_ref_{k}"] = p[c][k] if name == P else None
            csv_rows.append(row)

    # ---------------------------------------------------------------- exp1: 3 x 4
    meths, sets_ = ["Canvas 2D", "Raw Blender", "Ours"], ["none", "levels only", "JPEG only", "both"]
    E1 = ["| method | " + " | ".join(sets_) + " |", "|---|" + "---|" * 4]
    for m in meths:
        E1.append(f"| {m} | " + " | ".join(
            " / ".join(FMT[c].format(e1["sets"][f"{m} | {s}"][c]["point"]) for c in ("CMMD", "KD-DINOv2", "Color KD"))
            for s in sets_) + " |")
    E1d = ["| method | levels only − none | JPEG only − none | both − none |", "|---|---|---|---|"]
    for m in meths:
        cells = []
        for s in sets_[1:]:
            p, sg = pair(e1, f"{m} | {s}", f"{m} | none")
            cells.append(f"CMMD {dstr(p, sg, 'CMMD')}<br>KD {dstr(p, sg, 'KD-DINOv2')}")
        E1d.append(f"| {m} | " + " | ".join(cells) + " |")
    E1v = ["| finishing | Ours − Canvas 2D: ΔCMMD | ΔKD-DINOv2 | Ours − Raw Blender: ΔCMMD | ΔKD-DINOv2 |", "|---|---|---|---|---|"]
    for s in sets_:
        pc, sc = pair(e1, f"Ours | {s}", f"Canvas 2D | {s}")
        pb, sb = pair(e1, f"Ours | {s}", f"Raw Blender | {s}")
        E1v.append(f"| {s} | {dstr(pc, sc, 'CMMD')} | {dstr(pc, sc, 'KD-DINOv2')} | {dstr(pb, sb, 'CMMD')} | {dstr(pb, sb, 'KD-DINOv2')} |")
    E1all = ["| method | finishing | " + " | ".join(COLS) + " |", "|---|---|" + "---|" * len(COLS)]
    for m in meths:
        for s in sets_:
            v = e1["sets"][f"{m} | {s}"]
            E1all.append(f"| {m} | {s} | " + " | ".join(FMT[c].format(v[c]["point"]) for c in COLS) + " |")
            row = {"experiment": "exp1_finishing", "variant": m, "drawer": "astra-6.2", "finishing": s, "n_captions": e1["n"],
                   "reference": f"{m} | none" if s != "none" else ""}
            row.update({c: v[c]["point"] for c in COLS})
            p, sg = pair(e1, f"{m} | {s}", f"{m} | none")
            for c in ("CMMD", "KD-DINOv2"):
                for k in ("diff", "lo", "hi", "sig"):
                    row[f"d_{c}_vs_ref_{k}"] = None if p is None else p[c][k]
            csv_rows.append(row)
    tone = {t["set"]: t for t in e1["tone_unfinished"]}
    lev = {t["set"]: t for t in e1["autolevels_inputs"]}
    TN = ["| set (before finishing) | luminance mean | contrast (luma std) | saturation | black point (p0.5) | white point (p99.5) | auto-levels gain | gain capped at 1.6 |",
          "|---|---|---|---|---|---|---|---|"]
    for k in tone:
        t, a = tone[k], lev[k]
        TN.append(f"| {k} | {t['luminance_mean']:.3f} | {t['contrast_luma_std']:.3f} | {t['saturation_mean']:.3f} | "
                  f"{a['black_point_p0.5']:.3f} | {a['white_point_p99.5']:.3f} | {a['autolevels_gain_mean']:.2f} | {a['gain_capped_frac']:.0%} |")

    # ---------------------------------------------------------------- CSV
    keys = []
    for r in csv_rows:
        keys += [k for k in r if k not in keys]
    with open(OUT / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(csv_rows)

    # ---------------------------------------------------------------- spend
    spend = {}
    for h in ("paintover_tools", "paintover_judge_noparts", "canvas2d_judge"):
        c = 0.0
        for f in (ROOT / f"harness/outputs/{h}__scene10/astra-6.2").glob("*/log.json"):
            lg = json.load(open(f))
            jc = 0.0
            for t in lg["turns"]:
                c += float(t.get("cost_usd") or 0)
                jc = max(jc, float((t.get("judge") or {}).get("cost_usd") or 0))
            c += jc
        spend[h] = c
    r5 = R["exp5_no_development"]["run_stats"]
    mad = r5["per_image_mad"]
    exact = sum(1 for v in mad.values() if v < 1.0)

    text = (Path(__file__).with_name("report_text.md").read_text()
            .replace("{{MAIN}}", "\n".join(T)).replace("{{EXTRA}}", "\n".join(X)).replace("{{EXP0}}", "\n".join(P0))
            .replace("{{EXP1}}", "\n".join(E1)).replace("{{EXP1D}}", "\n".join(E1d)).replace("{{EXP1V}}", "\n".join(E1v))
            .replace("{{EXP1ALL}}", "\n".join(E1all)).replace("{{TONE}}", "\n".join(TN))
            .replace("{{SPEND_TOOLS}}", f"{spend['paintover_tools']:.2f}")
            .replace("{{SPEND_NOPARTS}}", f"{spend['paintover_judge_noparts']:.2f}")
            .replace("{{SPEND_C2DJ}}", f"{spend['canvas2d_judge']:.2f}")
            .replace("{{SPEND_TOTAL}}", f"{sum(spend.values()):.2f}")
            .replace("{{REPLAY_EXACT}}", str(exact)).replace("{{REPLAY_N}}", str(len(mad)))
            .replace("{{REPLAY_MAD}}", f"{r5['replay_fidelity_mean_abs_diff_0_255']:.2f}")
            .replace("{{REPLAY_ERR}}", str(len(r5["replay_errors"]))))
    (OUT / "summary.md").write_text(text)
    print("wrote", OUT / "summary.md", "and", OUT / "summary.csv", f"({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
