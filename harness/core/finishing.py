"""Final-image finishing for the route2d3d harness: standard camera steps, deterministic, no neural networks
and no dataset statistics.

camera_jpeg: auto-levels (the image's own 0.5 / 99.5 % luminance percentiles stretched to the full range, gain
capped at 1.6, one gain for all channels), saturation x0.9, JPEG quality 60 (4:2:0), as a camera writes a photo.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

F = np.float32
LUMA = np.array([0.299, 0.587, 0.114], F)


def autolevels(u8: np.ndarray, lo: float = 0.5, hi: float = 99.5, max_gain: float = 1.6) -> np.ndarray:
    x = u8.astype(F) / 255
    y = x @ LUMA
    a, b = np.percentile(y, lo), np.percentile(y, hi)
    gain = min(max_gain, 1.0 / max(b - a, 1e-3))
    return (np.clip((x - a) * gain, 0, 1) * 255 + 0.5).astype(np.uint8)


def saturation(u8: np.ndarray, s: float = 0.9) -> np.ndarray:
    x = u8.astype(F) / 255
    y = (x @ LUMA)[..., None]
    return (np.clip(y + (x - y) * F(s), 0, 1) * 255 + 0.5).astype(np.uint8)


def jpeg(u8: np.ndarray, q: int = 60) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, format="JPEG", quality=int(q), subsampling=2)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")).copy()


def finish(u8: np.ndarray, levels: bool = True, compress: bool = True) -> np.ndarray:
    """camera_jpeg with switches (finishing ablation): levels = auto-levels + saturation x0.9, compress = JPEG q60 4:2:0.
    The defaults (both on) are camera_jpeg exactly."""
    x = saturation(autolevels(u8), 0.9) if levels else u8
    return jpeg(x, 60) if compress else x


def camera_jpeg(u8: np.ndarray) -> np.ndarray:
    return finish(u8)


FINISHERS = {"camera_jpeg": camera_jpeg}
