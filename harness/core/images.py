"""Small PIL helpers shared by renderers and the run loop."""
from __future__ import annotations

import io

from PIL import Image


def flatten_png(png: bytes, size: tuple[int, int], background: str = "#ffffff") -> bytes:
    """Composite onto an opaque background, force RGB and the canvas size."""
    im = Image.open(io.BytesIO(png))
    im.load()
    if im.mode != "RGBA":
        im = im.convert("RGBA")
    bg = Image.new("RGBA", im.size, background)
    bg.alpha_composite(im)
    out = bg.convert("RGB")
    if out.size != size:
        # Letterbox (keep aspect) onto the background; renderers normally already match.
        out.thumbnail(size, Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", size, background)
        canvas.paste(out, ((size[0] - out.width) // 2, (size[1] - out.height) // 2))
        out = canvas
    return to_png(out)


def blank_png(size: tuple[int, int], background: str = "#ffffff") -> bytes:
    return to_png(Image.new("RGB", size, background))


def to_png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def resize_png(png: bytes, max_side: int) -> bytes:
    im = Image.open(io.BytesIO(png))
    if max(im.size) <= max_side:
        return png
    im = im.convert("RGB")
    im.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
    return to_png(im)
