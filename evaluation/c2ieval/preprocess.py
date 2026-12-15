"""The single preprocessing function used for generated AND real images.

    any mode -> RGB (alpha composited on a background colour first)
    -> center-crop to a square (side = min(w, h); a no-op for the 512x512 renders)
    -> PIL bicubic resize to size x size

Pillow's `Image.resize` is antialiased when downscaling: the bicubic filter's support is
stretched by the scale factor (Pillow >= 2.7), so 512 -> 224 and e.g. 500x375 -> 224 are
both "bicubic + antialias". `reducing_gap` is left at None (exact, no box pre-reduction).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

_RESAMPLE = {"bicubic": Image.Resampling.BICUBIC, "bilinear": Image.Resampling.BILINEAR,
             "lanczos": Image.Resampling.LANCZOS}


def preprocess_params(cfg: dict) -> dict:
    p = cfg["preprocess"]
    return {"size": int(p["size"]), "center_crop": bool(p.get("center_crop", True)),
            "resample": p.get("resample", "bicubic"),
            "alpha_background": [int(v) for v in p.get("alpha_background", [255, 255, 255])],
            "antialias": "pil-resize"}


def to_rgb(img: Image.Image, background=(255, 255, 255)) -> Image.Image:
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)
    if has_alpha:
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, tuple(background) + (255,))
        img = Image.alpha_composite(bg, rgba)
    return img.convert("RGB") if img.mode != "RGB" else img


def preprocess_image(img: Image.Image, params: dict) -> Image.Image:
    img = to_rgb(img, params.get("alpha_background", (255, 255, 255)))
    w, h = img.size
    if params.get("center_crop", True) and w != h:
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        img = img.crop((left, top, left + s, top + s))
    size = int(params["size"])
    if img.size != (size, size):
        img = img.resize((size, size), resample=_RESAMPLE[params.get("resample", "bicubic")])
    return img


def load_preprocessed(path: str, params: dict) -> np.ndarray:
    """-> (size, size, 3) uint8 array."""
    with Image.open(path) as im:
        im.load()
        out = preprocess_image(im, params)
    arr = np.array(out, dtype=np.uint8)  # writable copy
    assert arr.shape == (params["size"], params["size"], 3), (path, arr.shape)
    return arr
