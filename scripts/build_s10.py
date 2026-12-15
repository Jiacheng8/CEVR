"""Build the scene10 evaluation folders from the run folders (no API calls).

For each drawer model and harness, copies <harness>__<tag>/<model>/<id>/final.png to s10_<short>_raw/<model>/<id>/ and
its camera_jpeg finish to s10_<short>_fin/<model>/<id>/ (log.json copied alongside, as evaluate.py expects).
Ours (paintover_judge_tools): the finish is applied to final_raw.png (the last turn, before the preview finishing; the
judge's pick is final.png and is not used for the main table) and only the finished copy is written.
`--real` also writes s10_real_src/<model>/<id>/final.png: the source photographs of the same captions, decoded
unchanged (the "Real photographs" row of the main table; needs IMAGENET_ROOT).

  python scripts/build_s10.py --model sol-6.2                      # all three harnesses
  python scripts/build_s10.py --model sol-6.2 opus-5.5 --harness ours
  python scripts/build_s10.py --model astra-6.2 --real
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "evaluation")]
from core.finishing import camera_jpeg  # noqa: E402
from c2ieval.data import imagenet_path  # noqa: E402

H = ROOT / "harness/outputs"
ALL = {"canvas2d": "canvas2d", "plain": "blender_plain", "ours": "paintover_judge_tools"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", default=["astra-6.2"])
    ap.add_argument("--harness", nargs="+", default=list(ALL), choices=list(ALL))
    ap.add_argument("--tag", default="scene10")
    ap.add_argument("--real", action="store_true", help="also write s10_real_src (source photographs)")
    args = ap.parse_args()
    for model in args.model:
        for short in args.harness:
            src = H / f"{ALL[short]}__{args.tag}" / model
            if not src.is_dir():
                print(f"skip {src} (not run yet)")
                continue
            n = 0
            for d in sorted(src.iterdir()):
                if not (d / "final.png").exists():
                    continue
                for kind in ("fin",) if short == "ours" else ("raw", "fin"):
                    o = H / f"s10_{short}_{kind}" / model / d.name
                    o.mkdir(parents=True, exist_ok=True)
                    shutil.copy(d / "log.json", o / "log.json")
                    if kind == "raw":
                        shutil.copy(d / "final.png", o / "final.png")
                    else:
                        f = d / "final_raw.png" if short == "ours" and (d / "final_raw.png").exists() else d / "final.png"
                        Image.fromarray(camera_jpeg(np.asarray(Image.open(f).convert("RGB")))).save(o / "final.png")
                n += 1
            print(f"{model} {ALL[short]}: {n} images")
        if args.real:
            # same image ids as the canvas2d run; its log.json carries the caption / wnid metadata evaluate.py reads
            src = H / f"canvas2d__{args.tag}" / model
            recs = {r["image_id"]: r for r in json.loads((ROOT / "data/scene10/sources.json").read_text())}
            n = 0
            for d in sorted(p for p in src.iterdir() if (p / "log.json").exists()):
                o = H / "s10_real_src" / model / d.name
                o.mkdir(parents=True, exist_ok=True)
                shutil.copy(d / "log.json", o / "log.json")
                Image.open(imagenet_path(recs[d.name])).convert("RGB").save(o / "final.png")
                n += 1
            print(f"{model} real photographs: {n} images")


if __name__ == "__main__":
    main()
