"""Evaluation pipeline: sets -> features -> metrics (+ bootstrap CIs) -> cached rows.

Rows are cached in <cache_dir>/rows/<key>.json together with a fingerprint of everything they
depend on (metric parameters, code version, every evaluated file's path/mtime/size, the
captions and the reference set). Re-running recomputes only rows whose inputs changed, and
the summary is rebuilt from all cached rows, so adding a model simply adds rows.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import metrics as M
from .config import metric_params, resolve, stable_hash
from .data import (EvalSet, Item, blank_set, discover, ensure_blank_image, file_sig, load_captions, load_reference,
                   load_sources, real_upper_set, real_vs_real_sets, scan_config)
from .features import FeatureEngine, pick_device, setup_determinism

log = logging.getLogger(__name__)

DIST_METRICS = ["cmmd", "kid", "kd_dinov2", "fid"]
BASELINE_ORDER = {"real_upper": 0, "real_vs_real": 1, "blank": 2}
BASELINE_LABEL = {"real_upper": "Real upper bound (the source photographs)",
                  "real_vs_real": "Real vs real (two disjoint reference subsets)",
                  "blank": "Blank lower bound (white 512x512 images)"}


def per_image_metric_names(cfg) -> list[str]:
    return ["pair_dino", "pair_clip"] + [f"r{k}" for k in cfg["metrics"]["retrieval"]["ks"]] + ["class_acc", "clipscore"]


def turn_order(t: str) -> int:
    return 99 if t == "final" else int(t)


@dataclass
class RefBundle:
    name: str
    paths: list[str]
    fingerprint: str
    feats: dict
    cache: dict = field(default_factory=dict)


class Evaluator:
    def __init__(self, cfg: dict, outputs_dir: str | None = None, results_dir: str | None = None,
                 device: str | None = None, force: bool = False, reference_limit: int | None = None):
        self.cfg = cfg
        setup_determinism(cfg["runtime"].get("deterministic", True))
        self.outputs_dir = resolve(outputs_dir or cfg["paths"]["outputs_dir"])
        self.results_dir = resolve(results_dir or cfg["paths"]["results_dir"])
        self.cache_dir = resolve(cfg["paths"]["cache_dir"])
        self.rows_dir = self.cache_dir / "rows" / stable_hash(str(self.results_dir), 8)
        self.rows_dir.mkdir(parents=True, exist_ok=True)
        self.device = pick_device(device or cfg["runtime"].get("device", "auto"))
        self.engine = FeatureEngine(cfg, self.cache_dir, self.device)
        self.force = force
        self.sources = load_sources(cfg)
        self.src_pos = {s["image_id"]: i for i, s in enumerate(self.sources)}
        self.reference = load_reference(cfg)
        if reference_limit:
            self.reference = self.reference[:reference_limit]
        self.captions = load_captions(cfg)
        self.classes = list(cfg["classes"])
        self.class_pos = {w: i for i, w in enumerate(self.classes)}
        self.class_idx, self.class_names = self._imagenet_indices(self.classes)
        self.mp = metric_params(cfg)
        self.mp_hash = stable_hash(self.mp)
        self.nb = int(cfg["bootstrap"]["n"])
        self.level = float(cfg["bootstrap"]["ci"])
        self.seed = int(cfg["bootstrap"]["seed"])
        self.metric_names = per_image_metric_names(cfg)
        self._src_feats = None
        self._refs: dict[str, RefBundle] = {}
        self._tokens: dict[str, int] = {}

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _imagenet_indices(wnids):
        from timm.data import ImageNetInfo
        info = ImageNetInfo()
        names = info.label_names()
        idx = [names.index(w) for w in wnids]
        return idx, [info.index_to_description(i).split(",")[0] for i in idx]

    def source_feats(self) -> dict:
        if self._src_feats is None:
            self._src_feats = self.engine.image_features([s["path"] for s in self.sources], desc="sources")
        return self._src_feats

    def ref_bundle(self, name: str, entries: list[dict]) -> RefBundle:
        if name not in self._refs:
            paths = [e["path"] for e in entries]
            fp = stable_hash([file_sig(p) for p in paths])
            f = self.engine.image_features(paths, kinds=("clip", "inception", "dino"), desc=f"reference:{name}")
            f = {k: M._t(v, self.device).float() for k, v in f.items()}   # kept on the device for every row
            rb = RefBundle(name, paths, fp, f)
            cf = self._consts_file(rb)
            if cf.exists():
                with open(cf, "rb") as fh:
                    rb.cache = pickle.load(fh)
            rb.cache.setdefault("_saved_keys", sorted(rb.cache))
            self._refs[name] = rb
        return self._refs[name]

    def _consts_file(self, rb: RefBundle) -> Path:
        h = stable_hash({"ref": rb.fingerprint, "mp": self.mp_hash, "gram_fp32": M.GRAM_FP32_ON_CUDA and
                         self.device.type == "cuda"})
        return self.cache_dir / "consts" / f"{rb.name}_{h}.pkl"

    def _save_consts(self, rb: RefBundle) -> None:
        keys = sorted(k for k in rb.cache if k != "_saved_keys")
        if keys == rb.cache.get("_saved_keys"):
            return
        rb.cache["_saved_keys"] = keys
        cf = self._consts_file(rb)
        cf.parent.mkdir(parents=True, exist_ok=True)
        tmp = cf.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(rb.cache, fh)
        tmp.replace(cf)

    def ref_fingerprint(self, entries: list[dict]) -> str:
        return stable_hash([file_sig(e["path"]) for e in entries])

    def n_tokens(self, captions: list[str]) -> np.ndarray:
        todo = [c for c in set(captions) if c not in self._tokens]
        if todo:
            for c, n in zip(todo, self.engine.caption_tokens(todo)):
                self._tokens[c] = int(n)
        return np.array([self._tokens[c] for c in captions], dtype=np.int64)

    # ------------------------------------------------------------------ sets
    def turn_labels(self, turns_arg: list[str]) -> list[str]:
        mt = int(self.cfg["max_turns"])
        if "all" in turns_arg:
            return [str(k) for k in range(1, mt + 1)] + ["final"]
        return [str(t) for t in turns_arg]

    def generated_sets(self, harnesses: list[str], models: list[str], turns: list[str]) -> list[EvalSet]:
        found = discover(self.outputs_dir, self.cfg["paths"].get("exclude_dirs", []))
        out = []
        for h, mods in found.items():
            if "all" not in harnesses and h not in harnesses:
                continue
            for m in mods:
                if "all" not in models and m not in models:
                    continue
                sets = scan_config(self.outputs_dir, h, m, self.sources, self.captions, turns,
                                   int(self.cfg["max_turns"]), self.cfg["selection"])
                out.extend(sets[t] for t in turns)
        return out

    def baseline_sets(self) -> list[tuple[EvalSet, str, list[dict]]]:
        """[(set, reference name, reference entries)]"""
        bc = self.cfg["baselines"]
        up = real_upper_set(self.sources, self.captions)
        rvr, ref_b = real_vs_real_sets(self.reference, int(bc["real_vs_real"]["n"]), int(bc["real_vs_real"]["seed"]))
        blank_path = ensure_blank_image(self.cache_dir, int(bc["blank"]["size"]), bc["blank"]["color"])
        bl = blank_set(self.sources, self.captions, blank_path, int(bc["blank"]["n"]))
        return [(up, "reference", self.reference), (rvr, "real_vs_real_B", ref_b), (bl, "reference", self.reference)]

    # ------------------------------------------------------------------ fingerprints / cache
    def _fingerprint(self, es: EvalSet, ref_entries: list[dict]) -> str:
        items = [(i.image_id, i.wnid, file_sig(i.path), i.source_path and file_sig(i.source_path),
                  hashlib.sha256(i.caption.encode()).hexdigest()[:12] if i.caption else None,
                  i.flags.get("render_error"), i.flags.get("job_error")) for i in es.items]
        return stable_hash({"mp": self.mp_hash, "kind": es.kind, "items": items, "counts": es.counts,
                            "ref": self.ref_fingerprint(ref_entries),
                            "gallery": stable_hash([file_sig(s["path"]) for s in self.sources])})

    def _row_file(self, es: EvalSet | str) -> Path:
        key = es if isinstance(es, str) else es.key
        return self.rows_dir / (re.sub(r"[^A-Za-z0-9._-]+", "_", key) + ".json")

    def evaluate_cached(self, es: EvalSet, ref_name: str, ref_entries: list[dict]) -> dict:
        f = self._row_file(es)
        fp = self._fingerprint(es, ref_entries)
        if not self.force and f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            if d.get("fingerprint") == fp:
                log.info("cached: %s", es.key)
                return d
        log.info("evaluating: %s (n=%d)", es.key, len(es.items))
        rb = self.ref_bundle(ref_name, ref_entries)
        row, per_class = self.evaluate_set(es, rb)
        self._save_consts(rb)
        d = {"fingerprint": fp, "key": es.key, "row": row, "per_class": per_class}
        f.write_text(json.dumps(d, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
        return d

    def all_cached_rows(self) -> list[dict]:
        out = []
        for f in sorted(self.rows_dir.glob("*.json")):
            try:
                out.append(json.loads(f.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                continue
        return out

    def prune(self, keep_keys: set[str]) -> None:
        for d in self.all_cached_rows():
            if d["key"] not in keep_keys:
                log.info("removing stale row %s (its outputs no longer exist)", d["key"])
                self._row_file(d["key"]).unlink(missing_ok=True)

    # ------------------------------------------------------------------ metric objects
    def dist_objects(self, g: dict, ref: RefBundle) -> dict:
        mc = self.cfg["metrics"]
        dev = self.device
        out = {}
        c = mc["cmmd"]
        out["cmmd"] = M.CMMD(g["clip"], ref.feats["clip"], float(c["sigma"]), float(c["scale"]), dev,
                             ref_const=ref.cache.get("cmmd"))
        ref.cache["cmmd"] = out["cmmd"].ref_const
        for name, feat in (("kid", "inception"), ("kd_dinov2", "dino")):
            k = mc[name]
            out[name] = M.SubsetPolyMMD(g[feat], ref.feats[feat], int(k["degree"]), k.get("gamma"),
                                        float(k["coef0"]), int(k["num_subsets"]), int(k["max_subset_size"]),
                                        int(k["seed"]), float(k["scale"]), dev, ref_cache=ref.cache,
                                        ref_cache_key=f"{name}|{k['degree']}|{k.get('gamma')}|{k['coef0']}",
                                        general_path_subsets=int(self.cfg["bootstrap"].get("kid_general_path_subsets", 10)))
        out["fid"] = M.FID(g["inception"], ref.feats["inception"], dev, ref_stats=ref.cache.get("fid"))
        ref.cache["fid"] = out["fid"].ref_stats
        return out

    def dist_point(self, name: str, obj) -> float:
        if name == "cmmd":
            return obj.point(self.cfg["metrics"]["cmmd"].get("estimator", "unbiased"))
        return obj.point()   # FID: exact eigenvalue form of clean-fid's frechet_distance (checked in tests)

    def dist_reps(self, name: str, obj, idx) -> np.ndarray:
        if name == "cmmd":
            return obj.replicates(idx, self.cfg["metrics"]["cmmd"].get("estimator", "unbiased"))
        return obj.replicates(idx)

    def per_image(self, es: EvalSet, g: dict) -> dict[str, np.ndarray]:
        items = es.items
        n = len(items)
        paired = es.kind in ("generated", "blank")
        labels = np.array([self.class_pos[i.wnid] for i in items])
        src = gallery = own = None
        if paired:
            sf = self.source_feats()
            pos = np.array([self.src_pos[i.image_id] for i in items])
            src = {k: sf[k][pos] for k in ("clip", "dino")}
            gallery, own = sf["dino"], pos
        has_text = np.array([i.caption is not None for i in items], dtype=bool)
        text = None
        if es.kind != "real_vs_real" and has_text.any():
            text = self.engine.text_features([i.caption for i in items if i.caption is not None])
        vals = M.per_image_values(g, src, gallery, own, self.class_idx, labels, text, has_text,
                                  float(self.cfg["metrics"]["clipscore"]["weight"]),
                                  tuple(self.cfg["metrics"]["retrieval"]["ks"]))
        if es.kind == "real_vs_real":  # only distribution metrics are meaningful here
            vals = {}
        return vals

    # ------------------------------------------------------------------ one row
    def evaluate_set(self, es: EvalSet, ref: RefBundle) -> tuple[dict, list[dict]]:
        items = es.items
        n = len(items)
        row = {"row_type": "generated" if es.kind == "generated" else "baseline", "kind": es.kind,
               "set": BASELINE_LABEL.get(es.kind, es.key), "harness": es.harness, "model_key": es.model_key,
               "turn": es.turn, "n_eval": n, "n_ref": len(ref.paths), **es.counts}
        notes = list(es.notes)
        if n == 0:
            row["notes"] = "no images to evaluate"
            return row, []
        g = self.engine.image_features([i.path for i in items], desc=es.key)
        thr = float(self.cfg["selection"]["blank_std_threshold"])
        row["n_blank"] = int((g["pix"][:, 1] < thr).sum())
        idx = M.bootstrap_idx(n, self.nb, self.seed)

        # distribution metrics
        if n >= 2:
            objs = self.dist_objects(g, ref)
            for name, obj in objs.items():
                row[name] = self.dist_point(name, obj)
                reps = self.dist_reps(name, obj, idx)
                if name == "fid":   # FID is biased in n and a resample has ~63% unique images: re-centre
                    reps = reps - (np.nanmean(reps) - row[name])
                row[f"{name}_lo"], row[f"{name}_hi"] = M.ci(reps, self.level)
            row["cmmd_official"] = objs["cmmd"].point_official()
            row["cmmd_unbiased"] = objs["cmmd"].point("unbiased")
            row["kid_subset_size"] = objs["kid"].m
        else:
            notes.append("n<2: distribution metrics undefined")
        fmin = int(self.cfg["metrics"]["fid"]["min_samples"])
        if n < fmin:
            row["fid_note"] = f"fewer than {fmin} samples, biased (n={n})"

        # per-image metrics
        vals = self.per_image(es, g)
        for name in self.metric_names:
            if name not in vals or np.isnan(vals[name]).all():
                row[name] = None   # N/A
                continue
            row[name] = float(M.mean_replicates(vals[name], None)[0])
            row[f"{name}_lo"], row[f"{name}_hi"] = M.ci(M.mean_replicates(vals[name], idx), self.level)
        caps = [i.caption for i in items if i.caption is not None]
        if caps and es.kind != "real_vs_real":
            ntok = self.n_tokens(caps)
            mt = int(self.cfg["metrics"]["clipscore"]["max_tokens"])
            row["n_caption_eval"] = len(caps)
            row["n_caption_truncated"] = int((ntok > mt).sum())
            if row["n_caption_truncated"]:
                notes.append(f"CLIPScore: {row['n_caption_truncated']}/{len(caps)} captions truncated to {mt} tokens")
        if n < int(self.cfg["reporting"]["min_samples"]):
            notes.insert(0, f"too few samples (n={n})")
        row["notes"] = "; ".join(notes)

        # per-class (per-image metrics only)
        per_class = []
        if vals:
            wn = np.array([i.wnid for i in items])
            for ci_, w in enumerate(self.classes):
                pos = np.where(wn == w)[0]
                pr = {"row_type": row["row_type"], "kind": es.kind, "set": row["set"], "harness": es.harness,
                      "model_key": es.model_key, "turn": es.turn, "wnid": w, "class_name": self.class_names[ci_],
                      "n": int(len(pos))}
                if len(pos):
                    cidx = M.bootstrap_idx(len(pos), self.nb, self.seed)
                    for name in self.metric_names:
                        if name not in vals or np.isnan(vals[name][pos]).all():
                            pr[name] = None
                            continue
                        v = vals[name][pos]
                        pr[name] = float(M.mean_replicates(v, None)[0])
                        pr[f"{name}_lo"], pr[f"{name}_hi"] = M.ci(M.mean_replicates(v, cidx), self.level)
                    pr["n_blank"] = int((g["pix"][pos, 1] < thr).sum())
                if len(pos) < 30:
                    pr["notes"] = f"too few samples (n={len(pos)})"
                per_class.append(pr)
        return row, per_class

    # ------------------------------------------------------------------ run
    def run(self, harnesses, models, turns_arg, baselines: bool = True, prune: bool = False) -> list[dict]:
        turns = self.turn_labels(turns_arg)
        results = []
        if baselines:
            for es, rname, rentries in self.baseline_sets():
                results.append(self.evaluate_cached(es, rname, rentries))
        gsets = self.generated_sets(harnesses, models, turns)
        if not gsets:
            log.warning("no generated images found under %s for harness=%s model=%s", self.outputs_dir,
                        harnesses, models)
        for es in gsets:
            results.append(self.evaluate_cached(es, "reference", self.reference))
        if prune:
            keep = {d["key"] for d in results}
            self.prune(keep | {k for k in BASELINE_ORDER})
        return results

    # ------------------------------------------------------------------ paired comparison
    def compare(self, spec_a: str, spec_b: str) -> dict:
        sa, sb = parse_spec(spec_a), parse_spec(spec_b)
        sets = {}
        for spec in (sa, sb):
            ss = scan_config(self.outputs_dir, spec[0], spec[1], self.sources, self.captions, [spec[2]],
                             int(self.cfg["max_turns"]), self.cfg["selection"])
            sets[spec] = ss[spec[2]]
        A, B = sets[sa], sets[sb]
        ia = {i.image_id: i for i in A.items}
        ib = {i.image_id: i for i in B.items}
        common = [s["image_id"] for s in self.sources if s["image_id"] in ia and s["image_id"] in ib]
        n = len(common)
        res = {"a": "/".join(sa), "b": "/".join(sb), "n_a": len(ia), "n_b": len(ib), "n_common": n, "metrics": [],
               "note": (f"too few samples (n={n} < {self.cfg['reporting']['min_samples']}): difference and interval only, no significance"
                        if n < int(self.cfg["reporting"]["min_samples"]) else "")}
        if n < 2:
            res["error"] = f"only {n} common image_ids"
            return res
        ref = self.ref_bundle("reference", self.reference)
        idx = M.bootstrap_idx(n, self.nb, self.seed)
        per = {}
        for tag, es0, imap in (("a", A, ia), ("b", B, ib)):
            es = EvalSet("generated", es0.harness, es0.model_key, es0.turn, items=[imap[i] for i in common])
            g = self.engine.image_features([i.path for i in es.items], desc=f"compare:{tag}")
            objs = self.dist_objects(g, ref)
            d = {}
            for name, obj in objs.items():
                d[name] = (self.dist_point(name, obj), self.dist_reps(name, obj, idx))
            vals = self.per_image(es, g)
            for name in self.metric_names:
                if name in vals and not np.isnan(vals[name]).all():
                    d[name] = (float(M.mean_replicates(vals[name], None)[0]), M.mean_replicates(vals[name], idx))
            per[tag] = d
        for name in DIST_METRICS + self.metric_names:
            if name not in per["a"] or name not in per["b"]:
                continue
            pa, ra = per["a"][name]
            pb, rb = per["b"][name]
            dr = ra - rb
            if name == "fid":   # re-centre on the point difference (see evaluate_set)
                dr = dr - (np.nanmean(dr) - (pa - pb))
            lo, hi = M.ci(dr, self.level)
            better = "lower" if name in DIST_METRICS else "higher"
            sig = not (lo <= 0 <= hi)
            if n < int(self.cfg["reporting"]["min_samples"]):
                sig = None          # too few images: no significance call
            winner = ""
            if sig:
                a_better = (pa - pb < 0) if better == "lower" else (pa - pb > 0)
                winner = res["a"] if a_better else res["b"]
            res["metrics"].append({"metric": name, "better": better, "a": pa, "b": pb, "diff": pa - pb,
                                   "diff_lo": lo, "diff_hi": hi, "significant": sig, "winner": winner})
        return res


def parse_spec(s: str) -> tuple[str, str, str]:
    """'harness/model[/turn]' (turn defaults to final). ':' also accepted as separator."""
    parts = re.split(r"[/:]", s.strip("/"))
    if len(parts) == 2:
        parts.append("final")
    if len(parts) != 3:
        raise ValueError(f"bad config spec {s!r}; expected harness/model_key[/turn]")
    return parts[0], parts[1], parts[2]


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    raise TypeError(type(o))
