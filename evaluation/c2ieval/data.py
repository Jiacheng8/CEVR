"""Inputs: sources / reference / captions, and the scan of the harness outputs.

A generated "set" is one (harness, model_key, turn). For turn k an image that ended before
turn k contributes its final.png. Only image_ids with BOTH a generated image and a caption
are evaluated; everything else is counted.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from .config import resolve


@dataclass
class Item:
    image_id: str
    wnid: str
    path: str                     # image actually evaluated
    source_path: str | None = None
    caption: str | None = None
    flags: dict = field(default_factory=dict)   # e.g. {"render_error": True, "job_error": "refusal"}


@dataclass
class EvalSet:
    kind: str                     # generated | real_upper | real_vs_real | blank
    harness: str = ""
    model_key: str = ""
    turn: str = ""
    items: list[Item] = field(default_factory=list)
    counts: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        if self.kind == "generated":
            return f"{self.harness}/{self.model_key}/{self.turn}"
        return self.kind


def imagenet_path(rec: dict) -> str:
    """Absolute path of a source / reference image. Records store paths relative to the ImageNet-1k root in the
    standard layout (train/<wnid>/<file>); set IMAGENET_ROOT to that root. Layouts whose class folders are the sorted
    class index (train/00970/...) are found through the record's `folder`."""
    p = rec["path"]
    if os.path.isabs(p):
        return p
    root = os.environ.get("IMAGENET_ROOT")
    if not root:
        raise SystemExit("set IMAGENET_ROOT to the ImageNet-1k root (the directory that contains train/)")
    std = os.path.join(root, p)
    if os.path.exists(std) or not rec.get("folder"):
        return std
    return os.path.join(root, "train", rec["folder"], os.path.basename(p))


def _load_images(p) -> list[dict]:
    with open(resolve(p), encoding="utf-8") as f:
        return [{**r, "path": imagenet_path(r)} for r in json.load(f)]


def load_sources(cfg) -> list[dict]:
    return _load_images(cfg["paths"]["sources"])


def load_reference(cfg) -> list[dict]:
    return _load_images(cfg["paths"]["reference"])


def load_captions(cfg) -> dict[str, str]:
    out = {}
    p = resolve(cfg["paths"]["captions"])
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("caption"):
                out[r["image_id"]] = r["caption"]
    return out


# ----------------------------------------------------------------------------- harness outputs

def discover(outputs_dir: Path, exclude=()) -> dict[str, list[str]]:
    """{harness: [model_key, ...]} for every <harness>/<model>/ containing at least one image dir."""
    res: dict[str, list[str]] = {}
    if not outputs_dir.exists():
        return res
    for h in sorted(p for p in outputs_dir.iterdir() if p.is_dir() and p.name not in set(exclude)):
        models = []
        for m in sorted(p for p in h.iterdir() if p.is_dir()):
            if any((d / "final.png").exists() or (d / "log.json").exists()
                   for d in m.iterdir() if d.is_dir()):
                models.append(m.name)
        if models:
            res[h.name] = models
    return res


def _read_log(d: Path) -> dict | None:
    cands = [d / "log.json"] + sorted(p for p in d.glob("*.json") if p.name != "log.json")
    for p in cands:
        if p.exists():
            try:
                with open(p, encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                return None
    return None


def _job_error_kind(lg: dict) -> str | None:
    if lg.get("status") != "error":
        return None
    err = str((lg.get("summary") or {}).get("error") or "")
    if err.startswith("API call failed"):
        return "api_error"
    if err.startswith("renderer failure"):
        return "renderer_failure"
    if err.startswith("model refused"):
        return "refusal"
    return "other_error"


def scan_config(outputs_dir: Path, harness: str, model_key: str, sources: list[dict], captions: dict[str, str],
                turns: list[str], max_turns: int, selection: dict) -> dict[str, EvalSet]:
    """-> {turn_label: EvalSet}. Items follow the order of sources.json."""
    d = outputs_dir / harness / model_key
    sets = {t: EvalSet("generated", harness, model_key, t) for t in turns}
    c = {"n_sources": len(sources), "n_caption": 0, "n_missing_image": 0, "n_running": 0,
         "n_missing_caption": 0, "n_api_error": 0, "n_job_error": 0, "n_no_log": 0}
    per_turn_render_err = {t: 0 for t in turns}
    for s in sources:
        iid = s["image_id"]
        cap = captions.get(iid)
        c["n_caption"] += cap is not None
        jd = d / iid
        final = jd / "final.png"
        lg = _read_log(jd) if jd.is_dir() else None
        if lg is not None and lg.get("status") == "running":
            c["n_running"] += 1
            c["n_missing_image"] += 1
            continue
        if not final.exists():
            c["n_missing_image"] += 1
            continue
        if cap is None:
            c["n_missing_caption"] += 1
            continue
        flags = {}
        if lg is None:
            c["n_no_log"] += 1
            existing = sorted(int(p.stem.split("_")[1]) for p in jd.glob("turn_*.png") if p.stem.split("_")[1].isdigit())
            n_turns = existing[-1] if existing else 0
            turn_logs = []
        else:
            ek = _job_error_kind(lg)
            if ek == "api_error" and selection.get("exclude_api_errors", True):
                c["n_api_error"] += 1
                continue
            if ek is not None:
                if not selection.get("include_job_errors", True):
                    c["n_job_error"] += 1
                    continue
                c["n_job_error"] += 1
                flags["job_error"] = ek
            turn_logs = lg.get("turns") or []
            n_turns = int((lg.get("summary") or {}).get("n_turns") or len(turn_logs))
            flags["end_reason"] = (lg.get("summary") or {}).get("end_reason")
            flags["n_turns"] = n_turns
        err_turns = [int(t.get("turn", i + 1)) for i, t in enumerate(turn_logs) if t.get("errors") or t.get("render_error")]
        for t in turns:
            if t == "final":
                p, upto = final, max_turns
            else:
                k = int(t)
                upto = k
                p = final
                if k <= n_turns:
                    # last existing render at or before turn k (a turn without code still writes turn_k.png)
                    for j in range(k, 0, -1):
                        if (jd / f"turn_{j}.png").exists():
                            p = jd / f"turn_{j}.png"
                            break
            rerr = any(e <= upto for e in err_turns)
            per_turn_render_err[t] += rerr
            sets[t].items.append(Item(iid, s["wnid"], str(p), s["path"], cap, {**flags, "render_error": rerr}))
    for t in turns:
        sets[t].counts = {**c, "n_eval": len(sets[t].items), "n_render_error": per_turn_render_err[t]}
    return sets


# ----------------------------------------------------------------------------- baselines

def real_upper_set(sources: list[dict], captions: dict[str, str]) -> EvalSet:
    items = [Item(s["image_id"], s["wnid"], s["path"], s["path"], captions.get(s["image_id"])) for s in sources]
    es = EvalSet("real_upper", items=items)
    es.counts = {"n_sources": len(sources), "n_eval": len(items), "n_caption": sum(i.caption is not None for i in items)}
    return es


def real_vs_real_sets(reference: list[dict], n: int, seed: int) -> tuple[EvalSet, list[dict]]:
    """Two disjoint random groups of n reference images: A plays 'generated', B plays 'reference'."""
    import numpy as np
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(reference))
    a = [reference[i] for i in sorted(perm[:n])]
    b = [reference[i] for i in sorted(perm[n:2 * n])]
    items = [Item(r["image_id"], r["wnid"], r["path"]) for r in a]
    es = EvalSet("real_vs_real", items=items)
    es.counts = {"n_eval": len(items)}
    return es, b


def blank_set(sources: list[dict], captions: dict[str, str], blank_path: str, n: int) -> EvalSet:
    """n white images; blank i is paired with source i (for paired / retrieval / CLIPScore metrics)."""
    items = [Item(s["image_id"], s["wnid"], blank_path, s["path"], captions.get(s["image_id"])) for s in sources[:n]]
    es = EvalSet("blank", items=items)
    es.counts = {"n_eval": len(items), "n_caption": sum(i.caption is not None for i in items)}
    return es


def ensure_blank_image(cache_dir: Path, size: int, color) -> str:
    from PIL import Image
    p = cache_dir / f"blank_{size}_{'-'.join(map(str, color))}.png"
    if not p.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (size, size), tuple(color)).save(p)
    return str(p)


def file_sig(path: str) -> str:
    st = os.stat(path)
    return f"{os.path.abspath(path)}|{st.st_mtime_ns}|{st.st_size}"
