"""Develop: photographic post-processing of the raw canvas from the plan's capture conditions.

params_for(capture, dcfg) builds the parameters: `pvd.develop.base`, then for each capture
category (sharpness, resolution, noise, exposure, saturation, light, jpeg) the overrides of
the chosen value from `pvd.develop.map` (config.yaml). develop(raw, params) applies them:

  1. lens blur            gaussian, blur_sigma px                       (optics)
     colour fringing      lateral chromatic aberration, ca_px at the corners (optional, default 0)
  2. sensor resolution    downscale by `downscale` (box filter)         (low-resolution cameras)
  3. exposure / gamma / white balance, in linear light; highlight glow `bloom` above `bloom_threshold`
     (optional, default 0)
  4. flash                centre brightened, edges darkened (flash > 0)
  5. saturation
  6. vignette; in-camera sharpening (unsharp mask `sharpen`, `sharpen_radius`; optional, default 0)
  7. sensor noise         luminance + chroma gaussian, noise_sigma grey levels, fixed seed
  8. JPEG                 at the sensor resolution, quality jpeg_quality
  9. upscale back to the canvas size (bicubic)
numpy / scipy / PIL only; deterministic (fixed seed); non-destructive (the raw image is kept).
"""
from __future__ import annotations

import copy
import io
import math

import numpy as np
from PIL import Image
from scipy import ndimage

F = np.float32
ORDER = ("sharpness", "resolution", "noise", "exposure", "saturation", "light", "jpeg")


def params_for(capture: dict | None, dcfg: dict) -> dict:
    p = copy.deepcopy(dcfg["base"])
    for cat in ORDER:
        v = (capture or {}).get(cat)
        p.update((dcfg["map"].get(cat) or {}).get(v) or {})
    return p


def _lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(F)


def _srgb(x):
    x = np.clip(x, 0, None)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(F)


def develop(raw: np.ndarray, p: dict, seed: int) -> np.ndarray:
    """raw: HxWx3 uint8 -> developed HxWx3 uint8 (same size)."""
    H, W = raw.shape[:2]
    x = raw.astype(F) / 255
    if p["blur_sigma"] > 0:
        x = np.stack([ndimage.gaussian_filter(x[..., c], float(p["blur_sigma"])) for c in range(3)], -1)
    ca = float(p.get("ca_px", 0.0))
    if ca > 0:   # lateral chromatic aberration: red magnified, blue shrunk about the centre (ca px at the corners)
        half_diag = math.hypot(W / 2, H / 2)
        for c, sgn in ((0, 1.0), (2, -1.0)):
            k = 1.0 + sgn * ca / half_diag
            cy, cx = (H - 1) / 2, (W - 1) / 2
            x[..., c] = ndimage.affine_transform(x[..., c], [1 / k, 1 / k], offset=[cy - cy / k, cx - cx / k],
                                                 order=1, mode="nearest")
    ds = float(p["downscale"])
    w2, h2 = max(16, int(round(W * ds))), max(16, int(round(H * ds)))
    if (w2, h2) != (W, H):
        x = np.stack([np.asarray(Image.fromarray(x[..., c]).resize((w2, h2), Image.Resampling.BOX)) for c in range(3)], -1).astype(F)
    h, w = x.shape[:2]
    lin = _lin(x) * F(2.0 ** float(p["exposure_ev"]))
    t = float(p["white_balance"])
    g = np.array([1 + 0.12 * t, 1.0, 1 - 0.12 * t], F)
    g /= F(0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2])
    lin = lin * g
    bl = float(p.get("bloom", 0.0))
    if bl > 0:   # glow around highlights (lens and sensor halation)
        th = float(p.get("bloom_threshold", 0.8))
        bright = np.clip(lin - th, 0, None)
        glow = np.stack([ndimage.gaussian_filter(bright[..., c], 0.02 * max(h, w)) for c in range(3)], -1)
        lin = lin + F(bl) * glow
    yy, xx = np.mgrid[0:h, 0:w].astype(F)
    r = np.hypot((xx - (w - 1) / 2) / (w / 2), (yy - (h - 1) / 2) / (h / 2)) / F(math.sqrt(2))   # 0 centre .. 1 corner
    fl = float(p["flash"])
    if fl > 0:   # on-camera flash: bright centre, fast falloff toward the edges
        lin = lin * (1 + F(0.35 * fl) * np.exp(-(r / 0.35) ** 2))[..., None] * (1 - F(0.45 * fl) * r ** 1.5)[..., None]
    x = np.clip(_srgb(lin), 0, 1) ** F(float(p["gamma"]))
    Y = (0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2])[..., None]
    x = np.clip(Y + (x - Y) * F(float(p["saturation"])), 0, 1)
    v = float(p["vignette"])
    if v > 0:
        x = x * (1 - F(v) * np.clip(r, 0, 1) ** 2.5)[..., None]
    sh = float(p.get("sharpen", 0.0))
    if sh > 0:   # in-camera sharpening: unsharp mask (gives the faint halos of camera JPEGs)
        rad = float(p.get("sharpen_radius", 1.0))
        x = np.clip(x + F(sh) * (x - np.stack([ndimage.gaussian_filter(x[..., c], rad) for c in range(3)], -1)), 0, 1)
    ns = float(p["noise_sigma"])
    if ns > 0:
        rng = np.random.default_rng(seed)
        n = F(0.85) * rng.standard_normal((h, w, 1)).astype(F) + F(0.45) * rng.standard_normal((h, w, 3)).astype(F)
        x = np.clip(x + n * F(ns / 255.0), 0, 1)
    u8 = (x * 255 + 0.5).astype(np.uint8)
    q = int(round(float(p["jpeg_quality"])))
    if q < 100:
        buf = io.BytesIO()
        Image.fromarray(u8).save(buf, format="JPEG", quality=q, subsampling=2)
        u8 = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")).copy()
    if u8.shape[:2] != (H, W):
        u8 = np.asarray(Image.fromarray(u8).resize((W, H), Image.Resampling.BICUBIC)).copy()
    return u8


def develop_png(raw_png: bytes, capture: dict | None, dcfg: dict) -> tuple[bytes, dict]:
    raw = np.asarray(Image.open(io.BytesIO(raw_png)).convert("RGB"))
    p = params_for(capture, dcfg)
    out = develop(raw, p, int(dcfg.get("seed", 0)))
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="PNG")
    return buf.getvalue(), p
