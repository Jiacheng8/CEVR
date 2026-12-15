#!/usr/bin/env python
"""Battery of distribution-gap metrics on the scene10 test set (n=100 per method, final outputs).

Every metric compares a generated set (100 images) with the scene10 reference set (12,790 real
photos). All rows use the same 100 caption ids, so the bootstrap is paired: one resample of
caption indices is applied to every method.

Feature spaces
  cached (evaluation pipeline, scene10 cache): clip (CLIP L/14-336), dino (DINOv2-L), inception
  new learned: dinov3 (DINOv3 ViT-L/16), siglip2 (SigLIP2 so400m/16-256), mae (MAE ViT-L/16),
               aimv2 (AIMv2-H/14), clipg (LAION CLIP ViT-G/14), webssl (Web-SSL DINO 1B)
  hand-crafted (no learning): spectrum (48 log-power bins), color (17 Lab/HSV stats),
               nss (36 BRISQUE natural-scene statistics), swd (Laplacian-pyramid patches)

Metrics
  learned spaces: MMD-RBF on L2-normalized features (sigma 10, x1000; = CMMD for clip),
                  KD (cubic polynomial MMD, clean-fid subsets; = KID for inception, KD for dino),
                  FD (Frechet distance; biased at n=100), precision / recall / density / coverage
                  and mean realism score (k=5)
  hand-crafted:   KD and FD on features standardized with the reference mean/std
  swd:            sliced Wasserstein distance of 7x7 Laplacian-pyramid patches (Karras et al. 2018),
                  per level and averaged, x1000

Usage (offline: no API calls; build the s10_* folders first with scripts/build_s10.py)
  python scripts/metric_battery.py --probe                          # load every new extractor once
  python scripts/metric_battery.py --model sol-6.2 opus-5.5         # per drawer: battery_<model>.{json,md}
  python scripts/metric_battery.py --table-only                     # rebuild main_table.{md,csv} + rows .tex
Outputs in harness/outputs/report/metric_battery/. The main table (9 metrics) is built from every
battery_<model>.json present, so drawers can be added one at a time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation"))
from c2ieval import metrics as M  # noqa: E402
from c2ieval.config import load_config, resolve  # noqa: E402
from c2ieval.data import load_reference  # noqa: E402
from c2ieval.features import FeatureEngine  # noqa: E402
from c2ieval.preprocess import load_preprocessed, preprocess_params  # noqa: E402

log = logging.getLogger("battery")
CFG_PATH = ROOT / "evaluation/config.yaml"
OUT = ROOT / "harness/outputs"
REPORT = OUT / "report/metric_battery"
CACHE = Path(os.environ.get("C2I_BATTERY_CACHE", ROOT / "cache/metric_battery"))   # per-set feature cache
SETS = {"Canvas 2D": "s10_canvas2d_fin", "Raw Blender": "s10_plain_fin", "Ours": "s10_ours_fin",
        "Real photographs": "s10_real_src"}
BASELINES = ["Canvas 2D", "Raw Blender"]
REAL_MODEL_DIR = "astra-6.2"   # fallback: s10_real_src/<model>/ if present, else this (the photos are the same for every drawer)
MODEL_ORDER = ["astra-6.2", "sol-6.2", "opus-5.5", "fable-5.2"]   # row order of the main table
N_BOOT, SEED, K_NN = 1000, 0, 5
SWD_LEVELS = 5                # 224, 112, 56, 28, 14
SWD_GEN_PER_IMG, SWD_REF_PER_IMG, SWD_DIRS, SWD_Q = 128, 16, 512, 2048


# ============================================================================= new extractors

class Extractors:
    """Learned extractors that are not in the evaluation pipeline. Input: (B,3,224,224) float 0..1."""

    def __init__(self, device):
        self.dev = device
        self.m = {}

    def _timm(self, key, name):
        import timm
        if key not in self.m:
            model = timm.create_model(name, pretrained=True, num_classes=0).to(self.dev).eval()
            pc = model.pretrained_cfg
            size = pc["input_size"][-1]
            mean = torch.tensor(pc["mean"], device=self.dev).view(1, 3, 1, 1)
            std = torch.tensor(pc["std"], device=self.dev).view(1, 3, 1, 1)
            self.m[key] = (model, mean, std, size)
        return self.m[key]

    def _hf_vision(self, key, name, kind):
        if key not in self.m:
            from transformers import AutoImageProcessor, AutoModel, CLIPModel
            model = (CLIPModel if kind == "clip" else AutoModel).from_pretrained(name, dtype=torch.float32)
            model = model.to(self.dev).eval()
            try:
                proc = AutoImageProcessor.from_pretrained(name)
                size = proc.size.get("shortest_edge") or proc.size.get("height")
                im_mean, im_std = proc.image_mean, proc.image_std
            except OSError:   # LAION CLIP-G ships no preprocessor config: OpenAI CLIP normalization
                size = model.config.vision_config.image_size
                im_mean, im_std = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
            mean = torch.tensor(im_mean, device=self.dev).view(1, 3, 1, 1)
            std = torch.tensor(im_std, device=self.dev).view(1, 3, 1, 1)
            self.m[key] = (model, mean, std, int(size))
        return self.m[key]

    @staticmethod
    def _rs(x, size):
        if x.shape[-1] == size:
            return x
        return F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False, antialias=size < x.shape[-1])

    @torch.no_grad()
    def __call__(self, key: str, x: torch.Tensor) -> torch.Tensor:
        if key in ("dinov3", "mae", "aimv2"):
            name = {"dinov3": "vit_large_patch16_dinov3.lvd1689m", "mae": "vit_large_patch16_224.mae",
                    "aimv2": "aimv2_huge_patch14_224.apple_pt"}[key]
            model, mean, std, size = self._timm(key, name)
            return model((self._rs(x, size) - mean) / std)
        if key == "siglip2":
            model, mean, std, size = self._hf_vision(key, "google/siglip2-so400m-patch16-256", "siglip")
            f = model.get_image_features(pixel_values=(self._rs(x, size) - mean) / std)
            return f if torch.is_tensor(f) else f.pooler_output
        if key == "clipg":
            model, mean, std, size = self._hf_vision(key, "laion/CLIP-ViT-G-14-laion2B-s12B-b42K", "clip")
            f = model.get_image_features(pixel_values=(self._rs(x, size) - mean) / std)
            return f if torch.is_tensor(f) else f.pooler_output
        if key == "webssl":
            model, mean, std, size = self._hf_vision(key, "facebook/webssl-dino1b-full2b-224", "dino")
            return model(pixel_values=(self._rs(x, size) - mean) / std).pooler_output
        raise KeyError(key)


NEW_LEARNED = ["dinov3", "siglip2", "mae", "aimv2", "clipg", "webssl"]


# ============================================================================= hand-crafted features

def _gray(x):  # (B,3,H,W) 0..1 -> (B,1,H,W)
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)


def spectrum_feats(x, nbins=48):
    g = _gray(x)[:, 0]
    B, H, W = g.shape
    g = g - g.mean((1, 2), keepdim=True)
    win = torch.hann_window(H, device=x.device)[:, None] * torch.hann_window(W, device=x.device)[None, :]
    P = torch.fft.fftshift(torch.fft.fft2(g * win), dim=(-2, -1)).abs() ** 2
    yy, xx = torch.meshgrid(torch.arange(H, device=x.device) - H // 2, torch.arange(W, device=x.device) - W // 2,
                            indexing="ij")
    r = torch.sqrt(yy.float() ** 2 + xx.float() ** 2)
    edges = torch.logspace(math.log10(2), math.log10(H // 2), nbins + 1, device=x.device)
    b = torch.bucketize(r.flatten(), edges) - 1
    ok = (b >= 0) & (b < nbins)
    out = torch.zeros(B, nbins, device=x.device)
    cnt = torch.zeros(nbins, device=x.device).scatter_add_(0, b[ok], torch.ones_like(b[ok], dtype=torch.float))
    out.scatter_add_(1, b[ok].unsqueeze(0).expand(B, -1), P.flatten(1)[:, ok])
    return torch.log10(out / cnt.clamp_min(1) + 1e-8)


def _srgb_to_lab(x):
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    Mx = torch.tensor([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]], device=x.device)
    xyz = torch.einsum("ij,bjhw->bihw", Mx, lin)
    wp = torch.tensor([0.95047, 1.0, 1.08883], device=x.device).view(1, 3, 1, 1)
    t = xyz / wp
    f = torch.where(t > (6 / 29) ** 3, t.clamp_min(1e-12) ** (1 / 3), t / (3 * (6 / 29) ** 2) + 4 / 29)
    L = 116 * f[:, 1] - 16
    a = 500 * (f[:, 0] - f[:, 1])
    b = 200 * (f[:, 1] - f[:, 2])
    return L, a, b


def color_feats(x):
    L, a, b = _srgb_to_lab(x)
    C = torch.sqrt(a ** 2 + b ** 2)
    mx, mn = x.max(1).values, x.min(1).values
    S = torch.where(mx > 0, (mx - mn) / mx.clamp_min(1e-6), torch.zeros_like(mx))
    fl = lambda t: t.flatten(1)  # noqa: E731
    q = torch.quantile(fl(L), torch.tensor([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], device=x.device), dim=1).T
    return torch.cat([torch.stack([fl(L).mean(1), fl(L).std(1), fl(a).mean(1), fl(a).std(1), fl(b).mean(1),
                                   fl(b).std(1), fl(C).mean(1), fl(C).std(1), fl(S).mean(1), fl(S).std(1)], 1), q], 1)


_ALPHA = torch.arange(0.2, 10.0, 0.001, dtype=torch.float64)
_RHO = (torch.lgamma(1 / _ALPHA) + torch.lgamma(3 / _ALPHA) - 2 * torch.lgamma(2 / _ALPHA)).exp()


def _lookup_alpha(r):
    rho = _RHO.to(r.device, torch.float32)
    return _ALPHA.to(r.device, torch.float32)[(rho[None, :] - r[:, None]).abs().argmin(1)]


def _gauss_kernel(device, size=7, sigma=7 / 6):
    ax = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    k = torch.exp(-ax ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    return (k[:, None] * k[None, :]).view(1, 1, size, size)


def _ggd(v):  # v: (B,N) -> alpha, sigma^2
    s2 = (v ** 2).mean(1)
    e = v.abs().mean(1)
    return _lookup_alpha(s2 / e.clamp_min(1e-12) ** 2), s2


def _aggd(v):  # BRISQUE asymmetric GGD fit -> alpha, eta, sl2, sr2
    neg, pos = (v < 0).float(), (v > 0).float()
    sl = torch.sqrt((v ** 2 * neg).sum(1) / neg.sum(1).clamp_min(1))
    sr = torch.sqrt((v ** 2 * pos).sum(1) / pos.sum(1).clamp_min(1))
    gam = sl / sr.clamp_min(1e-12)
    rhat = v.abs().mean(1) ** 2 / (v ** 2).mean(1).clamp_min(1e-12)
    Rhat = rhat * (gam ** 3 + 1) * (gam + 1) / (gam ** 2 + 1) ** 2
    alpha = _lookup_alpha(1 / Rhat.clamp_min(1e-12))
    lg = lambda t: torch.lgamma(t).exp()  # noqa: E731
    eta = (sr - sl) * lg(2 / alpha) / torch.sqrt(lg(1 / alpha) * lg(3 / alpha))
    return alpha, eta, sl ** 2, sr ** 2


def nss_feats(x):
    I = _gray(x) * 255.0
    k = _gauss_kernel(x.device)
    feats = []
    for scale in range(2):
        if scale:
            I = F.interpolate(I, scale_factor=0.5, mode="bicubic", align_corners=False, antialias=True)
        mu = F.conv2d(I, k, padding=3)
        sd = torch.sqrt((F.conv2d(I * I, k, padding=3) - mu * mu).abs())
        m = ((I - mu) / (sd + 1))[:, 0]
        a, s2 = _ggd(m.flatten(1))
        feats += [a, s2]
        for sh in ((0, 1), (1, 0), (1, 1), (1, -1)):
            p = m * torch.roll(m, shifts=sh, dims=(1, 2))
            p = p[:, 1:-1, 1:-1].flatten(1)
            feats += list(_aggd(p))
    return torch.stack(feats, 1)


# ============================================================================= SWD (Karras et al. 2018)

_G5 = torch.tensor([1, 4, 6, 4, 1], dtype=torch.float32) / 16


def _blur(x):
    k = (_G5[:, None] * _G5[None, :]).to(x.device).view(1, 1, 5, 5).repeat(3, 1, 1, 1)
    return F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), k, groups=3)


def laplacian_pyramid(x, levels):
    out, g = [], x
    for _ in range(levels - 1):
        down = _blur(g)[:, :, ::2, ::2]
        up = torch.zeros_like(g)
        up[:, :, ::2, ::2] = down * 4
        out.append(g - _blur(up))
        g = down
    out.append(g)
    return out


def swd_descriptors(x, per_img, gen: torch.Generator):
    descs = []
    for lev in laplacian_pyramid(x, SWD_LEVELS):
        B, C, H, W = lev.shape
        ys = torch.randint(0, H - 6, (B, per_img), generator=gen).to(x.device)
        xs = torch.randint(0, W - 6, (B, per_img), generator=gen).to(x.device)
        oy, ox = torch.meshgrid(torch.arange(7, device=x.device), torch.arange(7, device=x.device), indexing="ij")
        Y = ys[:, :, None, None] + oy
        X = xs[:, :, None, None] + ox
        bi = torch.arange(B, device=x.device)[:, None, None, None].expand_as(Y)
        p = lev.permute(0, 2, 3, 1)[bi, Y, X]           # (B, per, 7, 7, C)
        descs.append(p.permute(0, 1, 4, 2, 3).reshape(B, per_img, C * 49).half().cpu())
    return descs


def _swd_norm(d):  # per-set, per-channel normalization (as the ProGAN reference code)
    d = d.view(d.shape[0], 3, 49)
    mean = d.mean((0, 2), keepdim=True)
    std = d.std((0, 2), keepdim=True)
    return ((d - mean) / std.clamp_min(1e-8)).view(d.shape[0], -1)


# ============================================================================= extraction with cache

def list_hash(paths):
    return hashlib.sha256("\n".join(paths).encode()).hexdigest()[:16]


class _DS(torch.utils.data.Dataset):
    def __init__(self, paths, pp):
        self.paths, self.pp = paths, pp

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return i, torch.from_numpy(load_preprocessed(self.paths[i], self.pp))


def extract_new(paths: list[str], pp: dict, device, tag: str, swd_per_img: int) -> dict:
    """Per-image new features for `paths` (cached as one .pt file per path list)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{tag}_{list_hash(paths)}_v1.pt"
    if f.exists():   # our own cache file (numpy arrays inside), so weights_only must be off
        return torch.load(f, weights_only=False)
    ex = Extractors(device)
    feats = {k: [] for k in NEW_LEARNED + ["spectrum", "color", "nss"]}
    swd = [[] for _ in range(SWD_LEVELS)]
    gen = torch.Generator().manual_seed(1234)
    dl = torch.utils.data.DataLoader(_DS(paths, pp), batch_size=32, num_workers=8, shuffle=False)
    t0 = time.time()
    # One learned extractor at a time (freed after its pass), so peak GPU memory is the largest single model
    # rather than all six together; per-image features are identical to extracting them in one pass.
    for k in NEW_LEARNED:
        for idx, u8 in dl:
            x = u8.to(device).permute(0, 3, 1, 2).float() / 255.0
            with torch.no_grad():
                feats[k].append(ex(k, x).float().cpu())
        ex.m.pop(k, None)
        torch.cuda.empty_cache()
        log.info("%s: %s done, %.0fs", tag, k, time.time() - t0)
    for bi, (idx, u8) in enumerate(dl):
        x = u8.to(device).permute(0, 3, 1, 2).float() / 255.0
        with torch.no_grad():
            feats["spectrum"].append(spectrum_feats(x).cpu())
            feats["color"].append(color_feats(x).cpu())
            feats["nss"].append(nss_feats(x).cpu())
            for lv, d in enumerate(swd_descriptors(x, swd_per_img, gen)):
                swd[lv].append(d)
        if bi % 20 == 0:
            log.info("%s: %d/%d images, %.0fs", tag, (bi + 1) * 32, len(paths), time.time() - t0)
    out = {k: torch.cat(v).numpy() for k, v in feats.items()}
    out["swd"] = [torch.cat(v) for v in swd]        # (n_img, per_img, 147) half
    torch.save(out, f)
    return out


# ============================================================================= metrics

def standardize(g, r):
    mu, sd = r.mean(0, keepdims=True), r.std(0, keepdims=True) + 1e-8
    return (g - mu) / sd, (r - mu) / sd


class KNNMetrics:
    """precision / recall / density / coverage (Naeem et al. 2020) and realism score (Kynkaanniemi et al. 2019)."""

    def __init__(self, ref: np.ndarray, device, k=K_NN):
        self.dev, self.k = device, k
        self.R = torch.as_tensor(ref, dtype=torch.float32, device=device)
        rad = []
        for s in range(0, len(self.R), 1024):
            d = torch.cdist(self.R[s:s + 1024], self.R)
            rad.append(d.topk(k + 1, largest=False).values[:, -1])
        self.rad = torch.cat(rad)                                  # kNN radius of each real sample
        self.keep = self.rad <= self.rad.median()                  # pruned set for the realism score

    def per_sample(self, gen: np.ndarray):
        G = torch.as_tensor(gen, dtype=torch.float32, device=self.dev)
        D = torch.cdist(G, self.R)                                 # (n, N)
        inside = D <= self.rad[None, :]
        prec = inside.any(1).float()
        dens = inside.float().sum(1) / self.k
        real = (self.rad[self.keep][None, :] / D[:, self.keep].clamp_min(1e-12)).max(1).values
        return {"precision": prec.cpu().numpy(), "density": dens.cpu().numpy(), "realism": real.cpu().numpy(), "D": D}

    def set_level(self, D: torch.Tensor, Gfeat: torch.Tensor, sel: torch.Tensor):
        """recall and coverage for the unique generated samples `sel`."""
        Ds, Gs = D[sel], Gfeat[sel]
        k = min(self.k, len(sel) - 1)
        grad = torch.cdist(Gs, Gs).topk(k + 1, largest=False).values[:, -1]
        recall = (Ds <= grad[:, None]).any(0).float().mean()
        coverage = (Ds <= self.rad[None, :]).any(0).float().mean()
        return float(recall), float(coverage)


def paired_summary(reps: dict, higher_better: bool):
    """reps: method -> (point, replicates). Returns rows of diffs Ours - baseline."""
    out = {}
    for b in BASELINES:
        d = reps["Ours"][1] - reps[b][1]
        lo, hi = M.ci(d, 0.95)
        good = (lo > 0) if higher_better else (hi < 0)
        bad = (hi < 0) if higher_better else (lo > 0)
        fin = d[np.isfinite(d)]
        p = float(min(1.0, 2 * min((fin <= 0).mean(), (fin >= 0).mean()))) if fin.size else float("nan")
        out[b] = {"diff": reps["Ours"][0] - reps[b][0], "lo": lo, "hi": hi,
                  "verdict": "better" if good else ("worse" if bad else "n.s."), "p": p}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", default=["astra-6.2"], help="drawer model keys (s10_*_fin/<model>/)")
    ap.add_argument("--table-only", action="store_true", help="only rebuild main_table.* from battery_<model>.json")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.table_only:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
        write_main_table()
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(args.device)
    cfg = load_config(CFG_PATH)
    pp = preprocess_params(cfg)

    if args.probe:
        x = torch.rand(2, 3, 224, 224, device=dev)
        ex = Extractors(dev)
        for k in NEW_LEARNED:
            t = time.time()
            print(k, tuple(ex(k, x).shape), f"{time.time() - t:.1f}s", flush=True)
        print("spectrum", spectrum_feats(x).shape, "color", color_feats(x).shape, "nss", nss_feats(x).shape)
        print("swd", [d.shape for d in swd_descriptors(x, 4, torch.Generator().manual_seed(0))])
        return

    ref_paths = [e["path"] for e in load_reference(cfg)]
    for model in args.model:
        run_model(model, cfg, pp, dev, ref_paths)
    write_main_table()


def run_model(model: str, cfg: dict, pp: dict, dev, ref_paths: list[str]):
    """Every metric for one drawer: its three harnesses + the (drawer-independent) real photographs."""
    real = model if (OUT / SETS["Real photographs"] / model).is_dir() else REAL_MODEL_DIR
    folder = lambda m: OUT / SETS[m] / (real if m == "Real photographs" else model)  # noqa: E731
    have = [{p.name for p in folder(m).iterdir() if (p / "final.png").exists()} if folder(m).is_dir() else set()
            for m in SETS]
    ids = sorted(set.intersection(*have))
    if not ids:
        log.error("%s: nothing to evaluate (run scripts/build_s10.py --model %s --real first)", model, model)
        return
    if len(ids) < 100:
        log.warning("%s: only %d caption ids have an image in every set (%s)", model, len(ids),
                    ", ".join(f"{m} {len(h)}" for m, h in zip(SETS, have)))
    gen_paths = {m: [str(folder(m) / i / "final.png") for i in ids] for m in SETS}
    log.info("=== %s: %d ids per set", model, len(ids))
    log.info("reference %d images, %d ids per method", len(ref_paths), len(ids))

    # cached pipeline features (CLIP / DINOv2 / Inception)
    eng = FeatureEngine(cfg, resolve(cfg["paths"]["cache_dir"]), dev)
    kinds = ("clip", "dino", "inception")
    ref_old = eng.image_features(ref_paths, kinds=kinds, desc="reference")
    gen_old = {m: eng.image_features(ps, kinds=kinds, desc=m) for m, ps in gen_paths.items()}

    # new features
    ref_new = extract_new(ref_paths, pp, dev, "ref", SWD_REF_PER_IMG)
    gen_new = {m: extract_new(ps, pp, dev, SETS[m], SWD_GEN_PER_IMG) for m, ps in gen_paths.items()}

    idx = M.bootstrap_idx(len(ids), N_BOOT, SEED)
    rows = []

    def add(space, metric, higher_better, reps, note=""):
        row = {"space": space, "metric": metric, "higher_better": higher_better, "note": note}
        for m in SETS:
            pt, rp = reps[m]
            lo, hi = M.ci(rp, 0.95)
            row[m] = {"point": pt, "lo": lo, "hi": hi}
        row["cmp"] = paired_summary(reps, higher_better)
        rows.append(row)
        c = row["cmp"]
        log.info("%-10s %-12s ours %.4g | vs C2D %s | vs Raw %s", space, metric, reps["Ours"][0],
                 c["Canvas 2D"]["verdict"], c["Raw Blender"]["verdict"])

    def feats_of(space):
        if space in kinds:
            return ref_old[space], {m: gen_old[m][space] for m in SETS}
        return ref_new[space], {m: gen_new[m][space] for m in SETS}

    kcfg = cfg["metrics"]["kd_dinov2"]
    learned = ["clip", "dino", "inception"] + NEW_LEARNED
    for space in learned:
        R, G = feats_of(space)
        # MMD-RBF on L2-normalized features (CMMD definition)
        reps, const = {}, None
        for m in SETS:
            o = M.CMMD(G[m], R, 10.0, 1000.0, dev, ref_const=const)
            const = o.ref_const
            reps[m] = (o.point("unbiased"), o.replicates(idx, "unbiased"))
        add(space, "MMD-RBF", False, reps, "CMMD estimator, x1000")
        # KD (cubic polynomial, clean-fid subsets)
        reps, cache = {}, {}
        scale = 1000.0 if space == "inception" else 1.0
        for m in SETS:
            o = M.SubsetPolyMMD(G[m], R, 3, None, 1.0, 100, 1000, 0, scale, dev, ref_cache=cache,
                                ref_cache_key=f"kd|{space}")
            reps[m] = (o.point(), o.replicates(idx))
        add(space, "KD", False, reps, "x1000" if scale == 1000 else "")
        # FD
        reps, st = {}, None
        for m in SETS:
            o = M.FID(G[m], R, dev, ref_stats=st)
            st = o.ref_stats
            reps[m] = (o.point(), o.replicates(idx))
        add(space, "FD", False, reps, "biased at n=100")
        # kNN metrics
        knn = KNNMetrics(R, dev)
        per = {m: knn.per_sample(G[m]) for m in SETS}
        for name in ("precision", "density", "realism"):
            reps = {m: (float(per[m][name].mean()), M.mean_replicates(per[m][name], idx)) for m in SETS}
            add(space, name, True, reps)
        for j, name in enumerate(("recall", "coverage")):
            reps = {}
            for m in SETS:
                Gt = torch.as_tensor(G[m], dtype=torch.float32, device=dev)
                full = knn.set_level(per[m]["D"], Gt, torch.arange(len(ids), device=dev))[j]
                rp = np.array([knn.set_level(per[m]["D"], Gt, torch.unique(r.to(dev)))[j] for r in idx])
                reps[m] = (full, rp)
            add(space, name, True, reps, "bootstrap on unique resampled images")

    for space in ("spectrum", "color", "nss"):
        R0, G0 = feats_of(space)
        reps_kd, reps_fd, cache, st = {}, {}, {}, None
        for m in SETS:
            g, r = standardize(G0[m], R0)
            o = M.SubsetPolyMMD(g, r, 3, None, 1.0, 100, 1000, 0, 1.0, dev, ref_cache=cache, ref_cache_key=space)
            reps_kd[m] = (o.point(), o.replicates(idx))
            o = M.FID(g, r, dev, ref_stats=st)
            st = o.ref_stats
            reps_fd[m] = (o.point(), o.replicates(idx))
        add(space, "KD", False, reps_kd, "standardized by reference")
        add(space, "FD", False, reps_fd, "standardized by reference")

    # SWD
    torch.manual_seed(SEED)
    dirs = [F.normalize(torch.randn(147, SWD_DIRS, device=dev), dim=0) for _ in range(SWD_LEVELS)]
    qs = (torch.arange(SWD_Q, device=dev, dtype=torch.float32) + 0.5) / SWD_Q

    def quantiles(proj):  # (N, D) -> (Q, D)
        s = proj.sort(0).values
        pos = (qs * (s.shape[0] - 1)).round().long()
        return s[pos]

    refq = []
    for lv in range(SWD_LEVELS):
        d = ref_new["swd"][lv].reshape(-1, 147).float().to(dev)
        refq.append(quantiles(_swd_norm(d) @ dirs[lv]))
    swd_reps = {lv: {} for lv in range(SWD_LEVELS)}
    for m in SETS:
        D = [gen_new[m]["swd"][lv].float().to(dev) for lv in range(SWD_LEVELS)]   # (100, 128, 147)
        for lv in range(SWD_LEVELS):
            def val(sel, lv=lv):
                d = D[lv][sel].reshape(-1, 147)
                return float((quantiles(_swd_norm(d) @ dirs[lv]) - refq[lv]).abs().mean() * 1000)
            pt = val(torch.arange(len(ids), device=dev))
            rp = np.array([val(r.to(dev)) for r in idx])
            swd_reps[lv][m] = (pt, rp)
    res = [224 >> lv for lv in range(SWD_LEVELS)]
    for lv in range(SWD_LEVELS):
        add("swd", f"SWD@{res[lv]}", False, swd_reps[lv], "x1000")
    avg = {m: (float(np.mean([swd_reps[lv][m][0] for lv in range(SWD_LEVELS)])),
               np.mean([swd_reps[lv][m][1] for lv in range(SWD_LEVELS)], axis=0)) for m in SETS}
    add("swd", "SWD avg", False, avg, "x1000, mean over levels")

    # Holm correction over all (metric, baseline) tests
    tests = [(i, b, r["cmp"][b]["p"]) for i, r in enumerate(rows) for b in BASELINES]
    order = sorted(range(len(tests)), key=lambda t: tests[t][2])
    m_tests, running = len(tests), 0.0
    for rank, t in enumerate(order):
        i, b, p = tests[t]
        running = max(running, min(1.0, (m_tests - rank) * p))
        rows[i]["cmp"][b]["p_holm"] = running

    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / f"battery_{model}.json").write_text(json.dumps({"model": model, "n": len(ids), "rows": rows},
                                                             indent=1, default=float))
    write_report(rows, model, len(ids))


def fmt(v):
    if not np.isfinite(v):
        return "nan"
    a = abs(v)
    return f"{v:.3g}" if a >= 100 else (f"{v:.3f}" if a >= 0.01 else f"{v:.2e}")


def write_report(rows, model, n):
    L = [f"# Distribution-gap metric battery (scene10, {model}, n={n} per method)", "",
         f"Reference: 12,790 scene10 photos. Paired bootstrap over captions ({N_BOOT} resamples, seed {SEED}). "
         "`better` / `worse` = 95% CI of Ours - baseline excludes 0; `p_holm` = Holm-adjusted bootstrap p over "
         f"all {2 * len(rows)} tests. ↓ lower is better, ↑ higher is better.", "",
         "| space | metric | | Real | Canvas 2D | Raw Blender | Ours | vs Canvas 2D | vs Raw Blender |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        arrow = "↑" if r["higher_better"] else "↓"
        cells = []
        for b in BASELINES:
            c = r["cmp"][b]
            cells.append(f"{c['verdict']} {fmt(c['diff'])} [{fmt(c['lo'])}, {fmt(c['hi'])}] p_holm={c['p_holm']:.3f}")
        L.append(f"| {r['space']} | {r['metric']} | {arrow} | {fmt(r['Real photographs']['point'])} | "
                 f"{fmt(r['Canvas 2D']['point'])} | {fmt(r['Raw Blender']['point'])} | **{fmt(r['Ours']['point'])}** | "
                 f"{cells[0]} | {cells[1]} |")
    (REPORT / f"battery_{model}.md").write_text("\n".join(L) + "\n")
    log.info("wrote %s", REPORT / f"battery_{model}.md")


# ============================================================================= main table (9 metrics)

# (column, space, metric, scale, format)
MAIN = [("CMMD", "clip", "MMD-RBF", 1, "{:.3f}"), ("KD", "dino", "KD", 1, "{:.3f}"),
        ("KID", "inception", "KD", 1, "{:.2f}"), ("Color KD", "color", "KD", 1, "{:.3f}"),
        ("FD DINOv2", "dino", "FD", 1, "{:.0f}"), ("FD CLIP", "clip", "FD", 1, "{:.1f}"),
        ("Realism", "dino", "realism", 1, "{:.3f}"), ("Recall", "dino", "recall", 1, "{:.3f}"),
        ("Coverage x100", "dino", "coverage", 100, "{:.2f}")]
METHODS = ["Canvas 2D", "Raw Blender", "Ours"]


def write_main_table():
    """main_table.{md,csv,tex} from every battery_<model>.json present (drawers in MODEL_ORDER, then the rest)."""
    files = {json.loads(p.read_text())["model"]: p for p in REPORT.glob("battery_*.json")}
    models = [m for m in MODEL_ORDER if m in files] + sorted(set(files) - set(MODEL_ORDER))
    if not models:
        return
    md = ["# Main table (scene10, n=100 per method)", "",
          "Bold = best of the three harnesses of a drawer; † = Ours significantly better than both baselines "
          "(paired bootstrap, 95%). ↓ lower is better, ↑ higher is better.", "",
          "| Drawer | Harness | " + " | ".join(f"{c} {'↑' if c.split()[0] in ('Realism', 'Recall', 'Coverage') else '↓'}"
                                           for c, *_ in MAIN) + " |",
          "|---|---|" + "---|" * len(MAIN)]
    csv = ["drawer,harness,n," + ",".join(c for c, *_ in MAIN)]
    tex = []
    real_done = False
    for model in models:
        d = json.loads(files[model].read_text())
        rows = {(r["space"], r["metric"]): r for r in d["rows"]}
        cells = {m: [] for m in METHODS}
        tcells = {m: [] for m in METHODS}
        real = []
        for col, space, metric, scale, f in MAIN:
            r = rows[(space, metric)]
            vals = {m: r[m]["point"] * scale for m in METHODS}
            best = (max if r["higher_better"] else min)(vals.values())
            dag = all(r["cmp"][b]["verdict"] == "better" for b in ("Canvas 2D", "Raw Blender"))
            for m in METHODS:
                s = f.format(vals[m])
                sig = dag and m == "Ours"
                cells[m].append((f"**{s}**" if vals[m] == best else s) + ("†" if sig else ""))
                tcells[m].append((f"\\textbf{{{s}}}" if vals[m] == best else s) + ("$^\\dagger$" if sig else ""))
            real.append(f.format(r["Real photographs"]["point"] * scale))
        if not real_done:
            md.append("| Real photographs | | " + " | ".join(real) + " |")
            tex.append("\\multicolumn{2}{l}{\\textcolor{gray}{Real photographs}} & "
                       + " & ".join(f"\\textcolor{{gray}}{{{v.replace('-', '$-$')}}}" for v in real) + " \\\\")
            csv.append(f"real,Real photographs,{d['n']}," + ",".join(real))
            real_done = True
        for k, m in enumerate(METHODS):
            md.append(f"| {model if k == 0 else ''} | {m} | " + " | ".join(cells[m]) + " |")
            tex.append((f"\\multirow{{3}}{{*}}{{{model}}}" if k == 0 else "") + f" & {m} & "
                       + " & ".join(tcells[m]) + " \\\\")
            csv.append(f"{model},{m},{d['n']}," + ",".join(
                str(rows[(s, mt)][m]["point"] * sc) for _, s, mt, sc, _ in MAIN))
        tex.append("\\midrule")
    (REPORT / "main_table.md").write_text("\n".join(md) + "\n")
    (REPORT / "main_table.csv").write_text("\n".join(csv) + "\n")
    (REPORT / "main_table_rows.tex").write_text("\n".join(tex[:-1]) + "\n")
    log.info("wrote %s (%s)", REPORT / "main_table.md", ", ".join(models))


if __name__ == "__main__":
    main()
