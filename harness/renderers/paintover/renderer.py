"""Paint-over renderer: a Blender Cycles 3D render as the base, then Canvas2D paint-over on top.

Code blocks of one reply run in order:
  ```python      a complete Blender scene script (rebuilds the scene from scratch). It runs in Blender 4.5
                 inside a bubblewrap sandbox: no network, no /home, no /data (dataset, keys and outputs are
                 invisible), read-only system and Blender directories, a fresh private work directory, a
                 read-only pre-warmed GPU kernel cache, scrubbed environment, wall-clock limit. The harness
                 fixes the render settings (Cycles path tracing, canvas size, samples, no denoiser, AgX view
                 transform). A successful render becomes the new base and clears the paint-over done so far.
  ```javascript  Canvas2D paint-over, exactly the baseline sandbox and replay (renderers/canvas/render.js)
                 plus read-only helpers about the 3D render (renderers/paintover/render_paint.js).
Variant blender_only (no javascript in code_languages): JS blocks are rejected.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from core.config import resolve_path
from core.images import flatten_png
from renderers.base import BlockResult, StepResult, register_renderer
from renderers.canvas2d import Canvas2DRenderer, Canvas2DSession, CanvasRenderError

# photokit.capture() values; without a call the photo is developed as a sharp, clean, high-quality one
DEFAULT_CAPTURE = {"sharpness": "sharp", "resolution": "high", "noise": "low", "saturation": "normal", "jpeg": "high"}
CAPTURE_WORDS = {"sharpness": {"sharp": "sharp lens", "soft": "soft lens", "blurry": "blurry"},
                 "resolution": {"high": "high resolution", "medium": "medium resolution", "low": "low resolution"},
                 "noise": {"none": "no sensor noise", "low": "low noise", "medium": "medium noise", "high": "high noise"},
                 "saturation": {"muted": "muted colour", "normal": "normal colour", "vivid": "vivid colour"},
                 "jpeg": {"high": "high-quality JPEG", "medium": "medium JPEG", "low": "heavy JPEG compression"}}


class BlenderError(RuntimeError):
    pass


@register_renderer("paintover")
class PaintoverRenderer(Canvas2DRenderer):
    def __init__(self, renderer_cfg, canvas_cfg, seed, allow_paint=True):
        super().__init__(renderer_cfg, canvas_cfg, seed)
        c = self.cfg
        self.allow_paint = allow_paint
        self.blender_bin = Path(c.get("blender_bin", "blender"))
        self.runner = resolve_path(c.get("blender_runner", "renderers/paintover/blender_runner.py"))
        self.photokit = self.runner.parent / "photokit.py"        # helpers preloaded into every scene script
        self.camera_dev = self.runner.parent / "camera_dev.py"    # metering and aerial haze (numpy)
        self.kit_scenes = self.runner.parent / "photokit_scenes.py"  # street, room, terrain, forest, studio, car, dog, ...
        self.kit_parts = self.runner.parent / "photokit_parts.py"    # textured building blocks (walls, roofs, ...)
        self.camera_cfg = dict(c.get("camera") or {})            # metering / haze / wear / look (blender_runner.py)
        self.kernel_cache = Path(c.get("kernel_cache", "cache/blender"))
        self.work_root = Path(c.get("work_root", "/dev/shm"))
        self.gpu = str(c.get("gpu", "0"))
        self.samples = int(c.get("samples", 256))
        self.max_bounces = int(c.get("max_bounces", 8))
        self.blender_timeout_s = float(c.get("blender_timeout_s", 600))
        self.max_object_report = int(c.get("max_object_report", 25))
        self._bsem = asyncio.Semaphore(int(c.get("max_parallel_blender", 2)))
        self.kit: dict = {}                      # harness option kit (e.g. {creatures: real}) -> photokit_scenes
        self.zoom = False                         # harness option zoom_creatures: enlarged subject view in the feedback
        self.plain = False                        # harness option plain: raw Blender API baseline (no helpers, no camera development)
        self.variants = 1                         # harness option variants: renders per python block, ranked by the judge
        self.judge_adapter = None
        self.judge_sem: asyncio.Semaphore | None = None
        self.retry_cfg: dict = {}
        self.subject_first = False                # harness option subject_first: canvas2d subject, then Blender around it
        self.paint_mask = False                   # harness option paint_mask: stand_ins -> paint-over kept only on stand-ins
        self.develop_cfg: dict | None = None      # develop.py parameters when renderers.paintover.develop is on
        self.finishing: dict = {}

    @classmethod
    def from_config(cls, cfg, harness_cfg, seed):
        langs = {l.lower() for l in harness_cfg.get("code_languages", [])}
        r = cls(cfg["renderers"].get(harness_cfg["renderer"], {}), cfg["canvas"], seed,
                allow_paint=bool(langs & {"javascript", "js"}))
        r.paint_mask = harness_cfg.get("paint_mask") == "stand_ins"
        r.subject_first = bool(harness_cfg.get("subject_first"))
        r.kit = dict(harness_cfg.get("kit") or {})
        r.zoom = bool(harness_cfg.get("zoom_creatures"))
        r.variants = int(harness_cfg.get("variants", 1))
        r.plain = bool(harness_cfg.get("plain"))
        if r.variants > 1:
            from core.judge import make_judge_adapter
            r.judge_adapter = make_judge_adapter(cfg, harness_cfg["judge"]["model"])
            r.judge_sem = asyncio.Semaphore(4)
            r.retry_cfg = dict(cfg["run"].get("retry", {}))
        if r.cfg.get("develop") and cfg.get("develop"):
            r.develop_cfg = cfg["develop"]
            r.finishing = dict(r.cfg.get("finishing") or {})
        if r.plain:                               # the baseline gets the plain render: no camera development
            r.develop_cfg, r.finishing = None, {}
        return r

    def finishing_params(self, capture: dict | None) -> dict:
        """No capture() call: the 'snapshot' look; an explicit capture(): the develop.py map plus mild camera extras."""
        from .develop import params_for
        base = dict(self.develop_cfg["base"])
        if capture is None:
            return {**base, **(self.finishing.get("snapshot") or {})}
        dcfg = {**self.develop_cfg, "base": {**base, **(self.finishing.get("camera_extras") or {})}}
        return params_for(capture, dcfg)

    def readable_dirs(self) -> list[Path]:
        return [self.script.parent, resolve_path("renderers/canvas")]

    def new_session(self) -> "PaintoverSession":
        return PaintoverSession(self)

    # ------------------------------------------------------------------ Blender in bubblewrap
    def bwrap_command(self, work: Path) -> list[str]:
        bdir = self.blender_bin.parent
        cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
               "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/work",
               "--setenv", "CUDA_VISIBLE_DEVICES", self.gpu,
               # private writable copy of the pre-warmed kernel cache (OptiX ignores a read-only cache database)
               "--setenv", "CUDA_CACHE_PATH", "/work/.cache/nv", "--setenv", "XDG_CACHE_HOME", "/work/.cache/xdg",
               "--setenv", "OPTIX_CACHE_PATH", "/work/.cache/optix",
               "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
               "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
               "--ro-bind", "/etc", "/etc", "--ro-bind", "/sys", "/sys", "--proc", "/proc", "--dev", "/dev"]
        for d in sorted(Path("/dev").glob("nvidia*")):
            cmd += ["--dev-bind", str(d), str(d)]
        cmd += ["--tmpfs", "/tmp", "--ro-bind", str(bdir), "/opt/blender"]
        cmd += ["--ro-bind", str(self.runner), "/opt/runner.py", "--ro-bind", str(self.photokit), "/opt/photokit.py",
                "--ro-bind", str(self.camera_dev), "/opt/camera_dev.py",
                "--ro-bind", str(self.kit_scenes), "/opt/photokit_scenes.py",
                "--ro-bind", str(self.kit_parts), "/opt/photokit_parts.py",
                "--bind", str(work), "/work", "--chdir", "/work",
                "/opt/blender/blender", "-b", "--factory-startup", "--python", "/opt/runner.py", "--", "/work/job.json"]
        return cmd

    async def run_blender(self, script: str, subject: tuple[bytes, float] | None = None, variant: int | None = None) -> dict:
        """Run one scene script. Returns {ok, error, logs, objects, png, index, depth, render_s, wall_s}."""
        self.work_root.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="c2i_blender_", dir=str(self.work_root)))
        t0 = time.perf_counter()
        try:
            for sub in ("nv", "xdg", "optix"):
                (work / ".cache" / sub).mkdir(parents=True)
            db = self.kernel_cache / "optix" / "optix7cache.db"
            if db.is_file():          # copied per render: writes are discarded with the work directory
                shutil.copyfile(db, work / ".cache" / "optix" / "optix7cache.db")
            (work / "scene.py").write_text(script, encoding="utf-8")
            job = {"script": "/work/scene.py", "out": "/work", "width": self.width, "height": self.height,
                   "samples": self.samples, "seed": self.seed, "max_bounces": self.max_bounces, "camera": self.camera_cfg}
            if self.plain:
                job["plain"] = True
                job["camera"] = {**self.camera_cfg, "auto_exposure": False, "haze": False, "auto_wear": False,
                                 "default_look": ""}
            if self.kit:
                job["kit"] = self.kit
            if variant is not None:
                job["variant"] = int(variant)
            if self.zoom:
                job["zoom"] = True
            if subject is not None:
                (work / "subject.png").write_bytes(subject[0])
                job["subject"] = {"path": "/work/subject.png", "aspect": float(subject[1])}
            (work / "job.json").write_text(json.dumps(job))
            async with self._bsem:
                proc = await asyncio.create_subprocess_exec(
                    *self.bwrap_command(work), stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT, env={"PATH": "/usr/bin:/bin"}, start_new_session=True)
                try:
                    out, _ = await asyncio.wait_for(proc.communicate(), timeout=self.blender_timeout_s)
                except asyncio.TimeoutError:
                    try:
                        os.killpg(proc.pid, 9)
                    except ProcessLookupError:
                        pass
                    await proc.wait()
                    return {"ok": False, "error": f"TimeoutError: the Blender script and render exceeded "
                                                  f"{self.blender_timeout_s:.0f} s and were stopped (simplify the "
                                                  f"scene: fewer subdivisions, particles or volumes).",
                            "logs": "", "wall_s": time.perf_counter() - t0}
            rj = work / "result.json"
            if not rj.exists():
                tail = out.decode(errors="replace")[-1500:]
                return {"ok": False, "error": f"Blender crashed (exit {proc.returncode}). Last output:\n{tail}",
                        "logs": "", "wall_s": time.perf_counter() - t0}
            res = json.loads(rj.read_text())
            res["wall_s"] = time.perf_counter() - t0
            if res.get("ok"):
                res["png"] = (work / "beauty.png").read_bytes()
                res["index"] = np.load(work / "index.npy")
                res["depth"] = np.load(work / "depth.npy")
                if (work / "zoom.png").exists():
                    res["zoom_png"] = (work / "zoom.png").read_bytes()
                if (work / "standins.npz").exists():
                    with np.load(work / "standins.npz") as z:
                        res["standin_tris"] = {k: z[k] for k in z.files}
            return res
        finally:
            shutil.rmtree(work, ignore_errors=True)


def stand_in_alpha(tris: dict, depth: np.ndarray, grow_px: int = 6, soft_px: float = 1.2) -> np.ndarray:
    """Where paint-over is kept (0..1): the stand-ins' projected silhouettes grown by grow_px, minus pixels of 3D
    objects in front of them, with a slightly soft edge."""
    from PIL import ImageDraw, ImageFilter
    H, W = depth.shape
    keep = np.zeros((H, W), bool)
    for k in [k for k in tris if k.startswith("t")]:
        im = Image.new("L", (W, H), 0)
        dr = ImageDraw.Draw(im)
        for t in tris[k]:
            dr.polygon([(float(x), float(y)) for x, y in t], fill=255)
        if grow_px > 0:
            im = im.filter(ImageFilter.MaxFilter(2 * grow_px + 1))
        m = np.asarray(im) > 0
        zmin = float(tris.get("z" + k[1:], 0.0))
        keep |= m & ~(depth < zmin * 0.97 - 0.03)          # objects in front of the stand-in stay in front
    a = Image.fromarray((keep * 255).astype(np.uint8))
    if soft_px > 0:
        a = a.filter(ImageFilter.GaussianBlur(soft_px))
    return np.asarray(a, np.float32) / 255.0


def _perspective_coeffs(dst, src):
    """PIL PERSPECTIVE coefficients mapping output points dst[i] to input points src[i] (4 pairs)."""
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    return np.linalg.solve(np.asarray(A, np.float64), np.asarray(b, np.float64)).tolist()


def composite_subject(png: bytes, sprite_png: bytes, cards: list[dict], depth: np.ndarray) -> bytes:
    """Lay the subject painting onto each subject card's screen quad (perspective-correct); 3D objects in front of
    the card stay in front; tint x brightness match the scene's light."""
    out = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), np.float32)
    spr = Image.open(io.BytesIO(sprite_png)).convert("RGBA")
    sw, sh = spr.size
    H, W = depth.shape
    for c in cards:
        try:
            co = _perspective_coeffs(c["quad"], [(0, 0), (sw, 0), (sw, sh), (0, sh)])
        except np.linalg.LinAlgError:
            continue
        a = np.asarray(spr.transform((W, H), Image.PERSPECTIVE, co, Image.BILINEAR), np.float32) / 255.0
        alpha = a[..., 3:4].copy()
        alpha[depth < min(c["z"]) * 0.97 - 0.03] = 0.0
        rgb = np.clip(a[..., :3] * np.asarray(c.get("tint", [1, 1, 1]), np.float32) * float(c.get("brightness", 1.0)), 0, 1)
        out = out * (1 - alpha) + rgb * 255.0 * alpha
    buf = io.BytesIO()
    Image.fromarray((out + 0.5).clip(0, 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


_ASCII_EXTRA = {"\uff0e": ".", "\uff0d": "-", "\u2212": "-"}


def _ascii_digits(code: str) -> tuple[str, int]:
    """Drawing models occasionally emit full-width or other-script digits inside numbers (e.g. "-.\uff11\uff17" or
    "1.\u09e7\u09ec"), which Python rejects. Map every non-ASCII decimal digit (and full-width . and -) to ASCII."""
    import unicodedata
    out, n = [], 0
    for ch in code:
        if not ch.isascii():
            d = unicodedata.decimal(ch, None)
            if d is not None:
                out.append(str(d)); n += 1
                continue
            if ch in _ASCII_EXTRA:
                out.append(_ASCII_EXTRA[ch]); n += 1
                continue
        out.append(ch)
    return "".join(out), n


def summarize_objects(objects: list[dict], index: np.ndarray, depth: np.ndarray) -> list[dict]:
    """Screen-space summary of every visible 3D object (bbox, centre, coverage, median depth)."""
    H, W = index.shape
    out = []
    for o in objects:
        m = index == int(o["index"])
        n = int(m.sum())
        if not n:
            continue
        ys, xs = np.nonzero(m)
        out.append({"index": int(o["index"]), "name": str(o["name"]), "x0": int(xs.min()), "y0": int(ys.min()),
                    "x1": int(xs.max()), "y1": int(ys.max()), "cx": round(float(xs.mean()), 1),
                    "cy": round(float(ys.mean()), 1), "coverage": round(n / (W * H), 4),
                    "depth": round(float(np.median(depth[m])), 3)})
    return out


class PaintoverSession(Canvas2DSession):
    accepts_block_languages = True

    def __init__(self, r: PaintoverRenderer):
        super().__init__(r)
        self.r: PaintoverRenderer = r
        self.scene_script: str | None = None
        self.scene_turn: int | None = None
        self.scene3d: dict | None = None        # request payload for render_paint.js
        self.objects: list[dict] = []
        self.stand_ins: list[dict] = []           # stand_in() objects: hidden from the camera, painted with Canvas2D
        self.subject_png: bytes | None = None     # subject_first: the cropped subject painting (RGBA), fixed at the first python block
        self.subject_aspect = 1.0
        self.subject_source: list[str] = []
        self.zoom_png: bytes | None = None          # zoom_creatures: the latest enlarged render of the animal / person
        self.zoom_info: dict | None = None
        self.caption = ""                         # set by core/job.py (set_caption) for the variant judge
        self.best: dict | None = None             # variants: {r, code, view, turn} of the best render so far
        self.judge_msg: str | None = None
        self.judge_cost = 0.0
        self.keep_alpha: np.ndarray | None = None  # paint_mask: where paint-over is kept (None = no 3D render yet)
        self.blender_png: bytes | None = None
        self.n_renders = 0
        self.blender_wall_s = 0.0
        self.capture: dict | None = None        # the current scene's photokit.capture(); None = not called
        self._raw_png: bytes | None = None      # composite before development

    async def _node(self, segments: list[str], turn: int) -> dict:
        notes = []
        for attempt in range(self.r.render_retries + 1):
            try:
                return await self.r.render(self.history, segments, filename_prefix=f"turn{turn}",
                                           extra={"scene3d": self.scene3d,
                                                  "subject_stage": bool(self.r.subject_first and self.scene3d is None)})
            except CanvasRenderError as e:
                if attempt == self.r.render_retries:
                    raise
                notes.append(str(e))
        raise CanvasRenderError("; ".join(notes))

    async def step(self, code_blocks: list[str], turn: int, langs: list[str] | None = None) -> StepResult:
        t0 = time.perf_counter()
        langs = list(langs or ["javascript"] * len(code_blocks))
        results: list[BlockResult] = []
        notes: list[str] = []
        extra: dict = {"blender": []}
        artifacts: dict = {}
        failed = False
        pending: list[tuple[int, str]] = []

        async def flush_js():
            nonlocal failed
            if not pending:
                return
            res = await self._node([c for _, c in pending], turn)
            for (i, code), b in zip(pending, res["results"]):
                br = BlockResult(index=i, status=b["status"], error=b.get("error"), logs=b.get("logs") or "",
                                 elapsed_ms=b.get("elapsed_ms", 0.0))
                results.append(br)
                if br.status == "ok":
                    self.history.append(code)
                    self.history_turns.append(turn)
                else:
                    failed = True
            if res.get("history_errors"):
                notes.append(f"WARNING: paint-over replay raised errors: {res['history_errors']}")
            pending.clear()

        for i, (code, lang) in enumerate(zip(code_blocks, langs)):
            if failed:
                results.append(BlockResult(index=i, status="skipped"))
                continue
            if lang in ("python", "py"):
                await flush_js()
                if failed:
                    results.append(BlockResult(index=i, status="skipped"))
                    continue
                code, fixed = _ascii_digits(code)
                if fixed:
                    notes.append(f"normalised {fixed} non-ASCII digit(s) in the python block")
                subject = None
                if self.r.subject_first:
                    if self.subject_png is None and self.history:
                        self._set_subject((await self._node([], turn))["png"])
                    if self.subject_png is None:
                        failed = True
                        results.append(BlockResult(index=i, status="error", error=(
                            "Paint the subject with a ```javascript block first: the 3D scene is built around that "
                            "painting (subject_card).")))
                        continue
                    subject = (self.subject_png, self.subject_aspect)
                tb = time.perf_counter()
                if self.r.variants > 1 and "VARIANTS" in code and subject is None:
                    r, code = await self._run_variants(code, turn, extra)
                else:
                    r = await self.r.run_blender(code, subject)
                if r.get("ok") and subject is not None:
                    cards = r.get("subject_cards") or []
                    r["png"] = composite_subject(r["png"], self.subject_png, cards, r["depth"])
                    r["card_note"] = ("subject_card() was not called (or the card is behind the camera): the subject is "
                                      "missing from the photo." if not cards else
                                      "Subject card(s) on screen: " + "; ".join(
                                          f"{c['name']} x {min(p[0] for p in c['quad']):.0f}-{max(p[0] for p in c['quad']):.0f}, "
                                          f"y {min(p[1] for p in c['quad']):.0f}-{max(p[1] for p in c['quad']):.0f}"
                                          for c in cards) + ".")
                self.blender_wall_s += r.get("wall_s", 0.0)
                log = {"block": i, "ok": bool(r.get("ok")), "wall_s": round(r.get("wall_s", 0.0), 2),
                       "render_s": r.get("render_s"), "script_s": r.get("script_s"), "device": r.get("device"),
                       "timings": r.get("timings"), "camera": r.get("camera")}
                if r.get("ok"):
                    self.n_renders += 1
                    self.scene_script, self.scene_turn = code, turn
                    self.objects = summarize_objects(r["objects"], r["index"], r["depth"])
                    self.stand_ins = list(r.get("stand_ins") or [])
                    self.zoom_png, self.zoom_info = r.get("zoom_png"), (r.get("zoom") or None)
                    if self.zoom_png:
                        artifacts["zoom.png"] = self.zoom_png
                    if self.r.paint_mask:
                        self.keep_alpha = stand_in_alpha(r.get("standin_tris") or {}, r["depth"])
                    rgba = np.asarray(Image.open(io.BytesIO(r["png"])).convert("RGBA"), dtype=np.uint8)
                    self.scene3d = {"rgba_base64": base64.b64encode(rgba.tobytes()).decode(),
                                    "index_base64": base64.b64encode(r["index"].astype("<u2").tobytes()).decode(),
                                    "depth_base64": base64.b64encode(r["depth"].astype("<f4").tobytes()).decode(),
                                    "objects": self.objects, "stand_ins": self.stand_ins}
                    self.blender_png = r["png"]
                    cap = (r.get("camera") or {}).get("capture")
                    self.capture = {**DEFAULT_CAPTURE, **cap} if cap else None
                    artifacts["blender.png"] = r["png"]
                    artifacts["scene.py"] = code.encode()
                    cleared = len(self.history)
                    self.history, self.history_turns = [], []
                    msg = f"3D scene rendered ({r.get('render_s', 0):.1f} s render)."
                    if r.get("card_note"):
                        msg += " " + r["card_note"]
                    cam_notes = (r.get("camera") or {}).get("notes") or []
                    if cam_notes:
                        msg += " " + "; ".join(cam_notes) + "."
                    if cleared and self.r.subject_first:
                        msg += " The subject painting is now fixed (javascript no longer runs)."
                        cleared = 0
                    if cleared:
                        msg += f" The {cleared} earlier paint-over block(s) were cleared (they belonged to the previous render)."
                    results.append(BlockResult(index=i, status="ok", logs=((r.get("logs") or "").strip() + "\n" + msg).strip(),
                                               elapsed_ms=(time.perf_counter() - tb) * 1000))
                    log["objects"] = [o["name"] for o in self.objects]
                    log["paint_cleared"] = cleared
                else:
                    failed = True
                    results.append(BlockResult(index=i, status="error", error=r.get("error") or "Blender failed",
                                               logs=(r.get("logs") or "").strip(),
                                               elapsed_ms=(time.perf_counter() - tb) * 1000))
                    log["error"] = (r.get("error") or "")[:500]
                extra["blender"].append(log)
            elif lang in ("javascript", "js"):
                if not self.r.allow_paint:
                    failed = True
                    results.append(BlockResult(index=i, status="error",
                                               error="This harness has no paint-over stage: only ```python (Blender) blocks run."))
                    continue
                if self.r.subject_first and self.subject_png is not None:
                    failed = True
                    results.append(BlockResult(index=i, status="error", error=(
                        "The subject painting is fixed once the 3D scene exists: only ```python blocks run now "
                        "(move, scale or tint it with subject_card; match the light and camera to it).")))
                    continue
                pending.append((i, code))
            else:
                failed = True
                results.append(BlockResult(index=i, status="error", error=f"unsupported code block language {lang!r}"))
        if not failed:
            await flush_js()
        res = await self._node([], turn)            # composite: 3D base + accepted paint-over history
        subject_view = bool(self.r.subject_first and self.scene3d is None)
        self._png = flatten_png(res["png"], (self.r.width, self.r.height), "#8c8c8c" if subject_view else self.r.background)
        if subject_view:
            artifacts["subject_rgba.png"] = res["png"]
        mask_msg = None
        if self.r.paint_mask and self.keep_alpha is not None and self.blender_png and self.history:
            comp = np.asarray(Image.open(io.BytesIO(self._png)).convert("RGB"), np.float32)
            base = np.asarray(Image.open(io.BytesIO(self.blender_png)).convert("RGB"), np.float32)
            a = self.keep_alpha[..., None]
            lost = float(((np.abs(comp - base).max(2) > 12) & (self.keep_alpha < 0.5)).mean())
            buf = io.BytesIO()
            Image.fromarray((base * (1 - a) + comp * a + 0.5).astype(np.uint8)).save(buf, format="PNG")
            self._png = buf.getvalue()
            extra["paint_mask"] = {"discarded_frac": round(lost, 4)}
            if lost > 0.002:
                mask_msg = (f"Paint-over outside the stand-ins was discarded ({100 * lost:.1f}% of the frame was reset "
                             f"to the 3D render): paint only the subject; change the surroundings in the python scene.")
                notes.append(mask_msg)
        if self.r.develop_cfg is not None and not subject_view:          # camera finishing (pvd/develop.py), shown to the model
            from .develop import develop
            self._raw_png = self._png
            params = self.r.finishing_params(self.capture)
            raw = np.asarray(Image.open(io.BytesIO(self._raw_png)).convert("RGB"))
            buf = io.BytesIO()
            Image.fromarray(develop(raw, params, int(self.r.develop_cfg.get("seed", 0)))).save(buf, format="PNG")
            self._png = buf.getvalue()
            artifacts["raw.png"] = self._raw_png
            extra["develop"] = {"capture": dict(self.capture) if self.capture else "snapshot (default)", "params": params}
        results.sort(key=lambda b: b.index)
        if not extra["blender"]:
            extra.pop("blender")
        feedback = self.objects_report() if self.scene3d and not self.r.plain else None
        if feedback and self.judge_msg:
            feedback = self.judge_msg + "\n" + feedback
            self.judge_msg = None
        if subject_view:
            feedback = ("Subject painting (transparent background shown in gray). When it is complete, build the 3D scene "
                        "around it with a ```python block and subject_card(); from then on the painting is fixed.")
        if feedback and mask_msg:
            feedback = mask_msg + "\n" + feedback
        if feedback and self.r.develop_cfg is not None and not subject_view:
            how = (", ".join(CAPTURE_WORDS[k][self.capture[k]] for k in DEFAULT_CAPTURE) if self.capture else
                   "a typical consumer camera snapshot (slightly soft, sensor noise, JPEG)")
            feedback = f"Developed as: {how} (change with capture(...)).\n" + feedback
        feedback_png = None
        if self.r.zoom and self.zoom_png and self.scene3d is not None and self.zoom_info and "box" in self.zoom_info:
            feedback_png = self._zoom_view()
            z = self.zoom_info
            note = (f"You see two panels: left = the photo; right = {z['name']} enlarged {z['factor']:.1f}x "
                    f"(rendered at a higher resolution, region x {z['box'][0]}-{z['box'][2]}, y {z['box'][1]}-{z['box'][3]}) "
                    f"to check its anatomy, face, eyes and fur. Only the left panel is the photo.")
            feedback = note + ("\n" + feedback if feedback else "")
        return StepResult(png=self._png, blocks=results, render_time_s=time.perf_counter() - t0, notes=notes,
                          feedback_text=feedback, extra_log=extra, artifacts=artifacts, feedback_png=feedback_png)

    def set_caption(self, caption: str) -> None:
        self.caption = caption or ""

    def _view_of(self, r: dict) -> bytes:
        """Developed photo (left) + developed enlarged subject (right) of one Blender result, as the judge sees it."""
        cap = (r.get("camera") or {}).get("capture")
        params = self.r.finishing_params({**DEFAULT_CAPTURE, **cap} if cap else None)
        def dev(png):
            im = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
            if self.r.develop_cfg is not None:
                from .develop import develop
                im = develop(im, params, int(self.r.develop_cfg.get("seed", 0)))
            return Image.fromarray(im)
        left = dev(r["png"])
        if not r.get("zoom_png"):
            buf = io.BytesIO(); left.save(buf, format="PNG"); return buf.getvalue()
        z = dev(r["zoom_png"]).resize(left.size, Image.Resampling.LANCZOS)
        out = Image.new("RGB", (left.width * 2 + 8, left.height), "white")
        out.paste(left, (0, 0)); out.paste(z, (left.width + 8, 0))
        buf = io.BytesIO(); out.save(buf, format="PNG")
        return buf.getvalue()

    async def _run_variants(self, code: str, turn: int, extra: dict):
        """Render every VARIANTS entry, let the judge rank them together with the best render so far, keep the winner."""
        from core.judge import rank_candidates
        rs = await asyncio.gather(*[self.r.run_blender(code, None, k) for k in range(self.r.variants)])
        ok = [(k, r) for k, r in enumerate(rs) if r.get("ok")]
        if not ok:
            return rs[0], code
        letters = "ABCDEFG"
        cands = [(letters[i], self._view_of(r)) for i, (k, r) in enumerate(ok)]
        if self.best is not None:
            cands.append(("BEST", self.best["view"]))
        v, cost, log = await rank_candidates(self.r.judge_adapter, self.r.judge_sem, self.r.retry_cfg, self.caption,
                                             code, cands, turn)
        self.judge_cost += cost
        extra["judge"] = {**log, "cost_usd": round(cost, 6), "variants_ok": [k for k, _ in ok]}
        win = (v or {}).get("ranking", [None])[0] if v else None
        names = {letters[i]: k for i, (k, _) in enumerate(ok)}
        if win == "BEST" and self.best is not None:
            r, code_used = self.best["r"], self.best["code"]
            head = (f"Independent photo editor compared your variants with the best photo so far (turn {self.best['turn']}): "
                    f"ranking {' > '.join(v['ranking'])}. None beat it, so it stays the current photo (its script is "
                    f"VARIANTS[{self.best['variant']}] of turn {self.best['turn']}); build your next variants on it.")
        else:
            letter = win if win in names else letters[0]
            k = names[letter]
            r = dict(ok)[k]
            code_used = f"VARIANT = {k}  # chosen by the judge\n" + code
            self.best = {"r": r, "code": code_used, "view": dict(cands)[letter], "turn": turn, "variant": k}
            head = (f"Independent photo editor ranked your variants" + (" and the best photo so far" if len(cands) > len(ok) else "")
                    + (f": {' > '.join(v['ranking'])}" if v else " (no verdict)") + f". VARIANTS[{k}] (candidate {letter}) is now the "
                    f"current photo; build your next variants around it.")
        if v and v.get("problems"):
            head += f" Realism of the winner: {v.get('realism', 0):.0f}/10. Fix these next:\n" + "\n".join(
                f"{i + 1}. {p['issue']} -> {p['fix']}" for i, p in enumerate(v["problems"]))
        self.judge_msg = head
        return r, code_used

    def _zoom_view(self) -> bytes:
        left = Image.open(io.BytesIO(self._png)).convert("RGB")
        z = Image.open(io.BytesIO(self.zoom_png)).convert("RGB")
        if self.r.develop_cfg is not None:
            from .develop import develop
            z = Image.fromarray(develop(np.asarray(z), self.r.finishing_params(self.capture),
                                        int(self.r.develop_cfg.get("seed", 0))))
        z = z.resize(left.size, Image.Resampling.LANCZOS)
        out = Image.new("RGB", (left.width * 2 + 8, left.height), "white")
        out.paste(left, (0, 0))
        out.paste(z, (left.width + 8, 0))
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return buf.getvalue()

    def objects_report(self) -> str:
        rep = self._visible_report()
        if self.stand_ins:
            lines = ["Stand-ins (hidden from the camera; their shadows are in the render; paint the subject over them; "
                     "standIns in the paint-over has the full outlines):"]
            for o in self.stand_ins:
                lines.append(f"- {o['name']}: x {o['x0']}-{o['x1']}, y {o['y0']}-{o['y1']} | {o['depth']:.2f} m")
            rep += "\n" + "\n".join(lines)
        return rep

    def _visible_report(self) -> str:
        objs = sorted(self.objects, key=lambda o: -o["coverage"])[: self.r.max_object_report]
        if not objs:
            return "3D render: no object is visible (only the world background)."
        lines = [f"3D objects visible in the render (name: screen box x0-x1, y0-y1 | coverage | depth), "
                 f"for paintInside / paintOutside / objectMask:"]
        for o in objs:
            lines.append(f"- {o['name']}: x {o['x0']}-{o['x1']}, y {o['y0']}-{o['y1']} | {100 * o['coverage']:.1f}% "
                         f"| {o['depth']:.2f} m")
        if len(self.objects) > len(objs):
            lines.append(f"(+{len(self.objects) - len(objs)} smaller objects)")
        return "\n".join(lines)

    def format_report(self, result: StepResult) -> str:
        lines = []
        n = len(result.blocks)
        for b in result.blocks:
            tag = f"Code block {b.index + 1}/{n}"
            if b.status == "ok":
                lines.append(f"{tag}: executed successfully ({b.elapsed_ms:.0f} ms).")
            elif b.status == "error":
                lines.append(f"{tag}: ERROR - this block had no effect.\n{b.error}")
            elif b.status == "skipped":
                lines.append(f"{tag}: skipped because an earlier block in this reply failed.")
            if b.logs:
                lines.append(f"output of block {b.index + 1}:\n{b.logs}")
        return "\n".join(lines)

    def export_state(self) -> dict:
        return {"blender_renders": self.n_renders, "scene_turn": self.scene_turn, "capture": self.capture,
                "accepted_paint_blocks": len(self.history), "accepted_paint_block_turns": self.history_turns,
                "blender_wall_s": round(self.blender_wall_s, 2)}

    def _set_subject(self, png: bytes) -> None:
        im = Image.open(io.BytesIO(png)).convert("RGBA")
        a = np.asarray(im)[..., 3]
        ys, xs = np.nonzero(a > 8)
        if not len(xs):
            return
        x0, y0 = max(0, xs.min() - 2), max(0, ys.min() - 2)
        x1, y1 = min(im.width, xs.max() + 3), min(im.height, ys.max() + 3)
        crop = im.crop((int(x0), int(y0), int(x1), int(y1)))
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        self.subject_png = buf.getvalue()
        self.subject_aspect = crop.width / crop.height
        self.subject_source = list(self.history)

    def final_source(self):
        parts = []
        if self.subject_source:
            parts.append("// ===== subject painting (javascript) =====\n" + "\n\n".join(self.subject_source))
        if self.scene_script:
            parts.append("# ===== Blender scene (python) =====\n" + self.scene_script)
        if self.history:
            parts.append("// ===== paint-over (javascript) =====\n" + "\n\n".join(self.history))
        return ("final_source.txt", "\n\n".join(parts)) if parts else None

    def final_artifacts(self) -> dict:
        out = {}
        if self.blender_png:
            out["blender.png"] = self.blender_png
        if self.scene_script:
            out["scene.py"] = self.scene_script.encode()
        if self._raw_png is not None:
            out["raw.png"] = self._raw_png
        if self.subject_png is not None:
            out["subject.png"] = self.subject_png
        return out
