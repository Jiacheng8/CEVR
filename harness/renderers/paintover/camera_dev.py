"""Camera-like development of a linear render (numpy only; used by blender_runner.py inside the sandbox).

meter(lin, key)                      centre-weighted log-average luminance -> exposure (EV) mapping it to `key`
                                     (like a camera in program mode)
safety_net(ev, deadband)             only the part of a metering correction beyond +-deadband EV
aerial_haze(lin, depth, index, km)   Koschmieder aerial perspective: distant pixels fade towards the colour of the
                                     visible sky just above the horizon, transmittance exp(-3.912 d / visibility)
Deterministic; no neural networks.
"""
from __future__ import annotations

import math

import numpy as np

BACKGROUND_DEPTH = 1e5


def luminance(lin: np.ndarray) -> np.ndarray:
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def meter(lin: np.ndarray, key: float = 0.18) -> tuple[float, float]:
    """Returns (EV that maps the metered luminance to `key`, metered luminance)."""
    H, W = lin.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - (W - 1) / 2) / (W / 2)) ** 2 + ((yy - (H - 1) / 2) / (H / 2)) ** 2
    w = 0.4 + 0.6 * np.exp(-r2 / (2 * 0.45 ** 2))
    y = np.clip(luminance(lin), 1e-4, 1e4)
    m = float(np.exp((w * np.log(y)).sum() / w.sum()))
    return float(np.clip(math.log2(key / m), -10.0, 10.0)), m


def safety_net(ev: float, deadband: float) -> float:
    """Correct only gross misexposure: renders within +-deadband EV of the meter keep their exposure."""
    return math.copysign(max(0.0, abs(ev) - deadband), ev)


def aerial_haze(lin: np.ndarray, depth: np.ndarray, index: np.ndarray, km: float,
                min_transmittance: float = 0.08) -> tuple[np.ndarray, str]:
    """lin HxWx(3|4) linear RGB(A), depth HxW metres (background BACKGROUND_DEPTH), index HxW (0 = background).
    Returns (new lin, note); the input is returned unchanged when no sky is visible."""
    sky = (index == 0) & (depth >= BACKGROUND_DEPTH * 0.999)
    if sky.mean() < 0.003:
        return lin, "no sky visible, aerial haze skipped"
    H, W = sky.shape
    rows = np.where(sky, np.arange(H)[:, None], -1).max(axis=0)          # lowest sky pixel in each column
    cols = np.nonzero(rows >= 0)[0]
    hcol = np.median(lin[rows[cols], cols, :3], axis=0)
    t = np.exp(-3.912 * (depth / 1000.0) / max(km, 1e-3))
    t = np.where(sky, 1.0, np.maximum(t, min_transmittance)).astype(np.float32)[..., None]
    out = lin.copy()
    out[..., :3] = lin[..., :3] * t + hcol[None, None, :] * (1 - t)
    far = float((t[..., 0] < 0.9).mean())
    return out, f"aerial haze (visibility {km:g} km) on {100 * far:.0f}% of the frame"
