#!/usr/bin/env python
"""Check (free): the main table's "Ours" vs the judge-picked turn, both drawers, main 100 captions.

The main table finishes final_raw.png, which in the paintover runs is the LAST turn's composite (PaintoverSession has
no current_raw_png(), so the judge-picked turn's raw image is never passed on; final.png, the developed preview, is the
picked turn). The picked turn's composite is rebuilt from turn_<k>_raw.png (summarize.picked_raw). Both sets get
camera_jpeg; paired bootstrap picked - last. Output: results/ablations/exp0_picked_turn/results.json

    python scripts/ablations/exp0_picked_turn.py --device cuda:0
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
from scripts.ablations import summarize as S  # noqa: E402
from scripts.ablations.abl_eval import evaluate  # noqa: E402

RUN = "paintover_judge_tools__scene10"
OUT = ROOT / "results/ablations/exp0_picked_turn"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ids = S.ids(100)
    res_all = {}
    for model in ("astra-6.2", "sol-6.2"):
        S.MODEL = model
        last = [str(S.H / f"s10_ours_fin/{model}/{i}/final.png") for i in ids]   # the main table's images
        picked, changed = [], []
        for i in ids:
            o = S.IMG / "finished" / f"picked_turn_{model}" / i / "final.png"
            src = S.picked_raw(RUN, i)
            if not o.exists():
                o.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(camera_jpeg(np.asarray(Image.open(src).convert("RGB")))).save(o)
            if src.name != "final_raw.png" and not np.array_equal(
                    np.asarray(Image.open(src).convert("RGB")),
                    np.asarray(Image.open(S.H / RUN / model / i / "final_raw.png").convert("RGB"))):
                changed.append(i)
            picked.append(str(o))
        L, P = f"Ours {model}, last turn (main table)", f"Ours {model}, judge-picked turn"
        r = evaluate({L: last, P: picked}, [(P, L)], device=a.device)
        r["changed_ids"] = changed
        res_all[model] = r
        print(model, "changed", len(changed), {c: (round(r["sets"][L][c]["point"], 4), round(r["sets"][P][c]["point"], 4))
                                               for c in ("CMMD", "KD-DINOv2")}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res_all, indent=1))


if __name__ == "__main__":
    main()
