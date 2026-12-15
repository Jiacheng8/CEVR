#!/usr/bin/env python
"""Ablation 5, offline (no API calls): re-render the main run's final images without camera development.

The main run did not keep the linear radiance or depth, but it kept every reply. For each of the 100 main captions
(astra-6.2, paintover_judge_tools) the state of the last turn (= the main table's final_raw.png) is rebuilt: the last python block that rendered
successfully at or before that turn, then the paint-over (javascript) blocks accepted after it, each in its original
turn (blocks re-parsed from the logged reply with the run's own parser; blocks that failed or were skipped in the run
are left out, as they had no effect there). Two replays with the same renderer settings as the run:
  control : development as in the run (aerial haze + light-meter correction + AgX)
  nodev   : aerial haze off and light-meter correction off (camera {haze: false, auto_exposure: false});
            AgX tone curve, surface wear and everything else unchanged. A script's own exposure stands.
Output: final_raw.png of each replay (composite before the preview finishing), as the main run's final_raw.png.

    python scripts/ablations/exp5_replay.py --gpu 0 --parallel 3
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "harness")]
from core.config import all_harnesses, load_config  # noqa: E402
from core.parsing import parse_reply  # noqa: E402
from renderers import get_renderer_class  # noqa: E402

H = ROOT / "harness/outputs"
RUN = H / "paintover_judge_tools__scene10/astra-6.2"
IMG = H / "ablations/exp5_nodev"
STEP_TIMEOUT_S = 2400.0   # whole-step backstop (render + paint-over); a hung step is reported, not waited on forever


def plan(image_id):
    """[(turn, [(lang, code), ...]), ...] that rebuilds the judge-picked turn's composite."""
    lg = json.load(open(RUN / image_id / "log.json"))
    # The main table evaluates final_raw.png, which is the LAST turn's composite (PaintoverSession has no
    # current_raw_png(), so the judge-picked turn's raw image is never kept); replay that state.
    ft = len(lg["turns"])
    langs = ["python", "py", "javascript", "js"]
    ok = []
    for t in lg["turns"]:
        if int(t["turn"]) > ft:
            break
        p = parse_reply(t.get("response_text") or "", langs)
        blocks = (t.get("render") or {}).get("blocks") or []
        status = {b["index"]: b["status"] for b in blocks}
        assert len(p.blocks) == len(t.get("code_blocks") or []), (image_id, t["turn"])
        for i, (code, lang) in enumerate(zip(p.blocks, p.block_langs)):
            if status.get(i) == "ok":
                ok.append((int(t["turn"]), "python" if lang in ("python", "py") else "javascript", code))
    last_py = max(k for k, (_, lang, _) in enumerate(ok) if lang == "python")
    steps: dict = {}
    for turn, lang, code in ok[last_py:]:
        steps.setdefault(turn, []).append((lang, code))
    return ft, sorted(steps.items())


async def replay(r, image_id, mode, sem):
    out = IMG / mode / image_id / "final_raw.png"
    if out.exists():
        return image_id, mode, "cached", 0.0
    async with sem:
        t0 = time.time()
        ft, steps = plan(image_id)
        s = r.new_session()
        s.set_caption(json.load(open(RUN / image_id / "log.json"))["meta"]["caption"])
        errs = []
        for turn, blocks in steps:
            print(f"{time.strftime('%H:%M:%S')} {mode} {image_id} turn {turn} {[l for l, _ in blocks]} ...", flush=True)
            st = await asyncio.wait_for(s.step([c for _, c in blocks], turn, langs=[l for l, _ in blocks]), STEP_TIMEOUT_S)
            errs += [f"t{turn}b{b.index}: {(b.error or '')[-120:]}" for b in st.blocks if b.status != "ok"]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(s._raw_png)
        (out.parent / "replay.json").write_text(json.dumps({"final_turn": ft, "turns": [t for t, _ in steps],
                                                            "errors": errs}, indent=1))
        return image_id, mode, ("errors: " + "; ".join(errs)) if errs else "ok", time.time() - t0


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--modes", nargs="+", default=["control", "nodev"])
    ap.add_argument("--ids", nargs="*")
    a = ap.parse_args()
    cfg = load_config(str(ROOT / "harness/config.yaml"))
    h = all_harnesses(cfg)["paintover_judge_tools"]
    ids = a.ids or json.load(open(ROOT / "results/ablations/caption_ids.json"))["ids100"]
    rs = {}
    for mode in a.modes:
        r = get_renderer_class(h["renderer"]).from_config(cfg, h, int(cfg["run"].get("canvas_seed", 0)))
        r.gpu = str(a.gpu)
        r.blender_timeout_s = 1800.0      # replays are free: a busy host must not turn a render into a blank
        r._bsem = asyncio.Semaphore(a.parallel)
        if mode == "nodev":
            r.camera_cfg = {**r.camera_cfg, "haze": False, "auto_exposure": False}
        rs[mode] = r
    sem = asyncio.Semaphore(a.parallel)
    jobs = [replay(rs[m], i, m, sem) for i in ids for m in a.modes]
    for fut in asyncio.as_completed(jobs):
        try:
            i, m, st, dt = await fut
        except Exception as e:  # noqa: BLE001  (a hung or failed replay: reported, the image is left out)
            print(f"{time.strftime('%H:%M:%S')} FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            continue
        print(f"{time.strftime('%H:%M:%S')} {m:7s} {i} {st[:200]} ({dt:.0f}s)", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
