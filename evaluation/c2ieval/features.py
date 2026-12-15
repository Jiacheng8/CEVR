"""Feature extraction with a per-image cache.

Kinds (all computed from the SAME 224x224 uint8 image of preprocess.load_preprocessed):
  pix        [mean, std] of the 224 image (0..255)              -> blank detection
  clip       CLIP ViT-L/14@336 image embedding (raw projection; L2-normalized at use)
  dino       DINOv2 ViT-L/14 CLS token (pooler_output, raw; L2-normalized for cosine/retrieval)
  inception  clean-fid Inception-v3 pool3 (2048), "clean" mode
  cls        timm classifier logits (1000)
Text:
  clip_txt   CLIP text embedding of a caption (truncated to 77 tokens)

Cache: <cache_dir>/features.sqlite, one row per (extractor id, image key). The image key is
sha256(abs path | mtime_ns | size | preprocessing params); the extractor id holds the model
name / input size / code version. So the reference set is extracted once, and a new model or
a new turn only extracts its new images.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import FEATURES_VERSION
from .data import file_sig
from .preprocess import load_preprocessed, preprocess_params

log = logging.getLogger(__name__)

IMAGE_KINDS = ("pix", "clip", "dino", "inception", "cls")


# ----------------------------------------------------------------------------- device / determinism

def setup_determinism(enabled: bool = True) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if enabled:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def pick_device(spec: str = "auto") -> torch.device:
    if spec and spec != "auto":
        return torch.device(spec)
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if os.environ.get("CUDA_VISIBLE_DEVICES") is None:
        try:  # avoid creating a CUDA context on every GPU
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20, check=True).stdout
            free = [float(x) for x in out.strip().splitlines()]
            return torch.device(f"cuda:{int(np.argmax(free))}")
        except Exception:  # noqa: BLE001
            pass
    free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    return torch.device(f"cuda:{int(np.argmax(free))}")


# ----------------------------------------------------------------------------- store

class FeatureStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), timeout=600)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("CREATE TABLE IF NOT EXISTS feats (extractor TEXT, key TEXT, path TEXT, dtype TEXT, "
                          "shape TEXT, data BLOB, PRIMARY KEY (extractor, key))")
        self.conn.commit()

    def has(self, extractor: str, keys: list[str]) -> set[str]:
        found: set[str] = set()
        for s in range(0, len(keys), 900):
            chunk = keys[s:s + 900]
            q = f"SELECT key FROM feats WHERE extractor=? AND key IN ({','.join('?' * len(chunk))})"
            found.update(r[0] for r in self.conn.execute(q, [extractor, *chunk]))
        return found

    def get(self, extractor: str, keys: list[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for s in range(0, len(keys), 900):
            chunk = keys[s:s + 900]
            q = (f"SELECT key, dtype, shape, data FROM feats WHERE extractor=? AND key IN "
                 f"({','.join('?' * len(chunk))})")
            for k, dt, sh, data in self.conn.execute(q, [extractor, *chunk]):
                out[k] = np.frombuffer(data, dtype=dt).reshape(json.loads(sh))
        return out

    def get_matrix(self, extractor: str, keys: list[str]) -> np.ndarray:
        """Rows for `keys` (in order, duplicates allowed) as one (len(keys), ...) array."""
        raw: dict[str, tuple[str, str, bytes]] = {}
        uk = list(dict.fromkeys(keys))
        for s in range(0, len(uk), 900):
            chunk = uk[s:s + 900]
            q = (f"SELECT key, dtype, shape, data FROM feats WHERE extractor=? AND key IN "
                 f"({','.join('?' * len(chunk))})")
            for k, dt, sh, data in self.conn.execute(q, [extractor, *chunk]):
                raw[k] = (dt, sh, data)
        missing = [k for k in uk if k not in raw]
        if missing:
            raise KeyError(f"{len(missing)} features missing for {extractor}")
        dt, sh = raw[keys[0]][0], json.loads(raw[keys[0]][1])
        buf = b"".join(raw[k][2] for k in keys)      # one copy; np.stack of many small arrays is very slow here
        return np.frombuffer(buf, dtype=dt).reshape(len(keys), *sh)   # read-only view, no second copy

    def put(self, extractor: str, rows: list[tuple[str, str, np.ndarray]]) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO feats VALUES (?, ?, ?, ?, ?, ?)",
            [(extractor, k, p, str(a.dtype), json.dumps(list(a.shape)), np.ascontiguousarray(a).tobytes())
             for k, p, a in rows])
        self.conn.commit()


# ----------------------------------------------------------------------------- dataset

class _Images(torch.utils.data.Dataset):
    def __init__(self, paths, pp, need_299: bool):
        self.paths, self.pp, self.need_299 = list(paths), pp, need_299
        self._resize = None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        arr = load_preprocessed(self.paths[i], self.pp)
        if self.need_299:
            if self._resize is None:
                from cleanfid.resize import build_resizer
                self._resize = build_resizer("clean")
            r299 = self._resize(arr).transpose(2, 0, 1).astype(np.float32)   # exactly clean-fid's ResizeDataset
        else:
            r299 = np.zeros((1,), np.float32)
        return i, arr, r299


# ----------------------------------------------------------------------------- engine

class FeatureEngine:
    def __init__(self, cfg: dict, cache_dir: Path, device: torch.device | None = None):
        self.cfg = cfg
        self.pp = preprocess_params(cfg)
        self.store = FeatureStore(cache_dir / "features.sqlite")
        self.device = device or pick_device(cfg["runtime"].get("device", "auto"))
        self.batch_size = int(cfg["runtime"].get("batch_size", 32))
        self.num_workers = int(cfg["runtime"].get("num_workers", 8))
        m = cfg["models"]
        self.ids = {
            "pix": f"pix|v{FEATURES_VERSION}",
            "clip": f"clip_img|{m['clip']['name']}|{m['clip']['input_size']}|v{FEATURES_VERSION}",
            "dino": f"dino|{m['dino']['name']}|{m['dino']['input_size']}|v{FEATURES_VERSION}",
            "inception": f"inception|cleanfid-{m['inception'].get('mode', 'clean')}|v{FEATURES_VERSION}",
            "cls": f"cls|{m['classifier']['name']}|{m['classifier']['input_size']}|v{FEATURES_VERSION}",
            "clip_txt": f"clip_txt|{m['clip']['name']}|{cfg['metrics']['clipscore']['max_tokens']}|v{FEATURES_VERSION}",
        }
        self._models: dict = {}
        self.n_extracted = {k: 0 for k in self.ids}

    # -- keys
    def image_key(self, path: str) -> str:
        return hashlib.sha256((file_sig(path) + "|" + json.dumps(self.pp, sort_keys=True)).encode()).hexdigest()

    # -- models (loaded lazily: a fully cached run never loads a network)
    def _clip(self):
        if "clip" not in self._models:
            from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast
            name = self.cfg["models"]["clip"]["name"]
            proc = CLIPImageProcessor.from_pretrained(name)
            model = CLIPModel.from_pretrained(name, dtype=torch.float32).to(self.device).eval()
            mean = torch.tensor(proc.image_mean, device=self.device).view(1, 3, 1, 1)
            std = torch.tensor(proc.image_std, device=self.device).view(1, 3, 1, 1)
            self._models["clip"] = (model, mean, std, CLIPTokenizerFast.from_pretrained(name))
        return self._models["clip"]

    def _dino(self):
        if "dino" not in self._models:
            from transformers import AutoImageProcessor, AutoModel
            name = self.cfg["models"]["dino"]["name"]
            proc = AutoImageProcessor.from_pretrained(name)
            model = AutoModel.from_pretrained(name, dtype=torch.float32).to(self.device).eval()
            mean = torch.tensor(proc.image_mean, device=self.device).view(1, 3, 1, 1)
            std = torch.tensor(proc.image_std, device=self.device).view(1, 3, 1, 1)
            self._models["dino"] = (model, mean, std)
        return self._models["dino"]

    def _inception(self):
        if "inception" not in self._models:
            from cleanfid.features import build_feature_extractor
            self._models["inception"] = build_feature_extractor(self.cfg["models"]["inception"].get("mode", "clean"),
                                                                self.device, use_dataparallel=False)
        return self._models["inception"]

    def _cls(self):
        if "cls" not in self._models:
            import timm
            model = timm.create_model(self.cfg["models"]["classifier"]["name"], pretrained=True).to(self.device).eval()
            pc = model.pretrained_cfg
            mean = torch.tensor(pc["mean"], device=self.device).view(1, 3, 1, 1)
            std = torch.tensor(pc["std"], device=self.device).view(1, 3, 1, 1)
            self._models["cls"] = (model, mean, std)
        return self._models["cls"]

    # -- per-kind forward passes on a (B, 224, 224, 3) uint8 batch
    @staticmethod
    def _resize(x: torch.Tensor, size: int) -> torch.Tensor:
        if x.shape[-1] == size:
            return x
        return F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False,
                             antialias=size < x.shape[-1])

    @torch.no_grad()
    def _forward(self, kind: str, u8: torch.Tensor, r299: torch.Tensor) -> np.ndarray:
        if kind == "pix":
            f = u8.double().flatten(1)
            return torch.stack([f.mean(1), f.std(1, unbiased=False)], 1).float().numpy()
        x = u8.to(self.device).permute(0, 3, 1, 2).float() / 255.0
        if kind == "clip":
            model, mean, std, _ = self._clip()
            x = (self._resize(x, int(self.cfg["models"]["clip"]["input_size"])) - mean) / std
            f = model.get_image_features(pixel_values=x)
            if not torch.is_tensor(f):
                f = getattr(f, "image_embeds", None) if getattr(f, "image_embeds", None) is not None else f.pooler_output
        elif kind == "dino":
            model, mean, std = self._dino()
            x = (self._resize(x, int(self.cfg["models"]["dino"]["input_size"])) - mean) / std
            f = model(pixel_values=x).pooler_output
        elif kind == "inception":
            f = self._inception()(r299.to(self.device))
        elif kind == "cls":
            model, mean, std = self._cls()
            x = (self._resize(x, int(self.cfg["models"]["classifier"]["input_size"])) - mean) / std
            f = model(x)
        else:
            raise ValueError(kind)
        return f.float().cpu().numpy()

    def image_features(self, paths: list[str], kinds=IMAGE_KINDS, desc: str = "") -> dict[str, np.ndarray]:
        keys = [self.image_key(p) for p in paths]
        uniq = dict(zip(keys, paths))
        ukeys = list(uniq)
        missing = {k: set(ukeys) - self.store.has(self.ids[k], ukeys) for k in kinds}
        todo = [k for k in ukeys if any(k in missing[kd] for kd in kinds)]
        if todo:
            todo_kinds = [kd for kd in kinds if missing[kd]]
            log.info("extracting %s for %d new images%s", ",".join(todo_kinds), len(todo), f" ({desc})" if desc else "")
            ds = _Images([uniq[k] for k in todo], self.pp, need_299="inception" in todo_kinds)
            dl = torch.utils.data.DataLoader(ds, batch_size=self.batch_size, num_workers=self.num_workers,
                                             shuffle=False)
            try:
                from tqdm import tqdm
                it = tqdm(dl, desc=desc or "features", leave=False)
            except ImportError:
                it = dl
            for idx, u8, r299 in it:
                bkeys = [todo[i] for i in idx.tolist()]
                for kd in todo_kinds:
                    sel = [j for j, k in enumerate(bkeys) if k in missing[kd]]
                    if not sel:
                        continue
                    st = torch.tensor(sel)
                    feats = self._forward(kd, u8[st], r299[st] if kd == "inception" else r299)
                    self.store.put(self.ids[kd], [(bkeys[j], uniq[bkeys[j]], feats[n]) for n, j in enumerate(sel)])
                    self.n_extracted[kd] += len(sel)
        return {kd: (self.store.get_matrix(self.ids[kd], keys) if keys else np.zeros((0, 1), np.float32))
                for kd in kinds}

    # -- text
    def caption_tokens(self, texts: list[str]) -> np.ndarray:
        tok = self._tokenizer()
        return np.array([len(tok(t, truncation=False)["input_ids"]) for t in texts], dtype=np.int64)

    def _tokenizer(self):
        if "tok" not in self._models:
            from transformers import CLIPTokenizerFast
            self._models["tok"] = CLIPTokenizerFast.from_pretrained(self.cfg["models"]["clip"]["name"])
        return self._models["tok"]

    @torch.no_grad()
    def text_features(self, texts: list[str]) -> np.ndarray:
        max_tokens = int(self.cfg["metrics"]["clipscore"]["max_tokens"])
        keys = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
        uniq = dict(zip(keys, texts))
        ukeys = list(uniq)
        miss = [k for k in ukeys if k not in self.store.has(self.ids["clip_txt"], ukeys)]
        if miss:
            log.info("extracting CLIP text features for %d captions", len(miss))
            model, _, _, tok = self._clip()
            for s in range(0, len(miss), self.batch_size):
                ks = miss[s:s + self.batch_size]
                enc = tok([uniq[k] for k in ks], truncation=True, max_length=max_tokens, padding="max_length",
                          return_tensors="pt").to(self.device)
                f = model.get_text_features(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                if not torch.is_tensor(f):
                    f = getattr(f, "text_embeds", None) if getattr(f, "text_embeds", None) is not None else f.pooler_output
                f = f.float().cpu().numpy()
                self.store.put(self.ids["clip_txt"], [(k, "", f[n]) for n, k in enumerate(ks)])
                self.n_extracted["clip_txt"] += len(ks)
        return self.store.get_matrix(self.ids["clip_txt"], keys) if keys else np.zeros((0, 1), np.float32)
