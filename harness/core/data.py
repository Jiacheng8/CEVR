"""Source images, captions and the reference set (read-only inputs)."""
from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

from .config import resolve_path

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceImage:
    image_id: str
    wnid: str
    folder: str
    path: str
    caption: str | None = None


def _read_records(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):  # tolerate {"images": [...]} style wrappers
        for key in ("images", "sources", "reference", "items", "records"):
            if isinstance(data.get(key), list):
                return data[key]
        raise ValueError(f"{path}: expected a list of records")
    return data


def load_captions(path: Path) -> dict[str, str]:
    caps: dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("image_id") and rec.get("caption"):
                caps[str(rec["image_id"])] = str(rec["caption"]).strip()
            else:
                log.warning("captions line %d has no image_id/caption; ignored", i)
    return caps


@dataclass
class Dataset:
    sources: list[SourceImage]          # every source record, caption may be None
    missing_captions: list[str]         # source image_ids without a caption
    extra_captions: list[str]           # caption image_ids that are not in sources

    @property
    def captioned(self) -> list[SourceImage]:
        return [s for s in self.sources if s.caption]

    def by_id(self) -> dict[str, SourceImage]:
        return {s.image_id: s for s in self.sources}


def load_dataset(cfg: dict, quiet: bool = False) -> Dataset:
    dcfg = cfg["data"]
    recs = _read_records(resolve_path(dcfg["sources"]))
    caps = load_captions(resolve_path(dcfg["captions"]))
    sources = [SourceImage(image_id=str(r["image_id"]), wnid=str(r.get("wnid", "")),
                           folder=str(r.get("folder", "")), path=str(r["path"]),
                           caption=caps.get(str(r["image_id"]))) for r in recs]
    ids = [s.image_id for s in sources]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate image_id in sources")
    missing = [s.image_id for s in sources if not s.caption]
    extra = sorted(set(caps) - set(ids))
    ds = Dataset(sources=sources, missing_captions=missing, extra_captions=extra)
    if not quiet:
        log.info("sources: %d images, captions: %d, matched: %d", len(sources), len(caps), len(sources) - len(missing))
        if missing:
            shown = ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else "")
            log.warning("%d source images have no caption and will be skipped: %s", len(missing), shown)
        if extra:
            log.warning("%d captions have no matching source image: %s", len(extra), ", ".join(extra[:20]))
    return ds


def stratified_order(sources: list[SourceImage], seed: int) -> list[SourceImage]:
    """Shuffle within each class (fixed seed), then interleave classes round robin.

    The first k*n_classes images are therefore exactly k per class.
    """
    by_class: dict[str, list[SourceImage]] = {}
    for s in sorted(sources, key=lambda s: s.image_id):
        by_class.setdefault(s.wnid, []).append(s)
    rng = random.Random(seed)
    classes = sorted(by_class)
    for c in classes:
        rng.shuffle(by_class[c])
    out: list[SourceImage] = []
    depth = max((len(v) for v in by_class.values()), default=0)
    for i in range(depth):
        for c in classes:
            if i < len(by_class[c]):
                out.append(by_class[c][i])
    return out


def select_images(ds: Dataset, seed: int, n: int | None = None, per_class: int | None = None,
                  image_ids: list[str] | None = None) -> list[SourceImage]:
    """Pick the images to run. The order is fixed by `seed` (see stratified_order).

    Images without a caption are skipped (they were listed by load_dataset).
    """
    ordered = [s for s in stratified_order(ds.sources, seed) if s.caption]
    if image_ids:
        wanted = set(image_ids)
        ordered = [s for s in ordered if s.image_id in wanted]
    if per_class is not None:
        counts: dict[str, int] = {}
        picked = []
        for s in ordered:
            if counts.get(s.wnid, 0) < per_class:
                picked.append(s)
                counts[s.wnid] = counts.get(s.wnid, 0) + 1
        ordered = picked
    if n is not None:
        ordered = ordered[:n]
    return ordered
