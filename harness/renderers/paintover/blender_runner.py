"""Runs INSIDE Blender (inside the bwrap sandbox): execute one model scene script, render, develop, export passes.

    blender -b --factory-startup --python blender_runner.py -- /work/job.json

job.json: {"script": path, "out": dir, "width", "height", "samples", "seed", "max_bounces", "device": "OPTIX",
           "camera": {"auto_exposure": true, "key": 0.18, "meter_deadband_ev": 2.0, "default_look": "...", ...}}
Writes into `out`:
  beauty.png        the developed render (AgX view transform), RGB 8 bit
  depth.npy         float32 HxW, Z depth in metres (background: 1e5)
  index.npy         uint16 HxW, object pass index (0 = background), top row first
  result.json       {"ok", "error", "logs", "objects": [{"index", "name", "type"}], "script_s", "render_s", "device",
                     "camera": {...}, "timings": {...}}
The scene script runs with the photokit helpers (photokit.py, next to this file) preloaded in its globals.
The render settings are the harness's, not the model's (resolution, samples, no denoiser, AgX view transform);
the compositor is disabled (passes are read from a multilayer EXR).

The harness then treats the render like a camera would (all deterministic, no neural networks):
  surface wear   subtle colour / roughness / relief variation on materials not made with photokit.mat()
                 (off with material["clean"] = True or scene["auto_wear"] = False)
  aerial haze    outdoor skies (photokit.sky() sets scene["haze_km"]): distant pixels fade towards the
                 horizon sky colour, transmittance exp(-3.912 d / visibility) (Koschmieder)
  light meter    centre-weighted log-average luminance vs `key`, reported to the model; a render more than
                 meter_deadband_ev off is corrected by the excess (a safety net), otherwise the script's own
                 scene.view_settings.exposure stands (off with scene["auto_exposure"] = False)
  tone curve     AgX with `default_look` unless the script chose a look
"""
import contextlib
import io
import json
import math
import os
import sys
import time
import traceback

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mathutils  # noqa: E402
import photokit  # noqa: E402
import photokit_scenes  # noqa: E402
import photokit_parts  # noqa: E402
from camera_dev import BACKGROUND_DEPTH, aerial_haze, meter, safety_net  # noqa: E402

RENDERABLE = {"MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD", "VOLUME"}


def model_traceback(exc: BaseException, max_chars=3000) -> str:
    """Traceback restricted to the model's own script (no harness frames)."""
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == "scene.py"]
    lines = ["Traceback (most recent call last):"] + [
        f'  File "scene.py", line {f.lineno}, in {f.name}\n    {f.line}' for f in frames]
    lines += [l.rstrip() for l in traceback.format_exception_only(type(exc), exc)]
    s = "\n".join(lines)
    return s if len(s) <= max_chars else s[:max_chars] + "...[truncated]"


def setup_device(sc, prefer="OPTIX"):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in (prefer, "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                sc.cycles.device = "GPU"
                return kind
        except Exception:  # noqa: BLE001
            pass
    sc.cycles.device = "CPU"
    return "CPU"


T0 = time.time()


def _hull(pts):
    pts = sorted(set(pts))
    if len(pts) < 3:
        return pts
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]


def orient_cards(sc):
    """Turn subject_card() objects towards the camera (pose upright: about z; facing: fully; flat: top away)."""
    cam = sc.camera.matrix_world.translation
    for o in sc.objects:
        pose = o.get("subject_card")
        if not pose:
            continue
        d = cam - o.location
        if pose == "flat":
            o.rotation_euler = (0, 0, math.atan2(d.x, -d.y))              # local +y (image top) away from the camera
        elif pose == "upright":
            o.rotation_euler = (0, 0, math.atan2(d.x, -d.y))              # local -y (the card's front) to the camera
        else:
            yaw = math.atan2(d.x, -d.y)
            pitch = math.atan2(d.z, math.hypot(d.x, d.y))                  # tilt back so the front faces the camera
            o.rotation_euler = (-pitch, 0, yaw)
    bpy.context.view_layer.update()


def card_report(sc, W, H):
    """Screen quad (image corners TL, TR, BR, BL) and camera depth of every subject card."""
    from bpy_extras.object_utils import world_to_camera_view
    out = []
    for o in sc.objects:
        if not o.get("subject_card"):
            continue
        mw = o.matrix_world
        v = [mw @ o.data.vertices[i].co for i in (3, 2, 1, 0)]           # uv (0,1) (1,1) (1,0) (0,0)
        p = [world_to_camera_view(sc, sc.camera, x) for x in v]
        if min(q.z for q in p) <= 0:
            continue
        out.append({"name": o.name, "quad": [[q.x * W, (1 - q.y) * H] for q in p], "z": [q.z for q in p],
                    "tint": list(o.get("card_tint", [1, 1, 1])), "brightness": float(o.get("card_brightness", 1.0))})
    return out


def stand_in_report(sc, W, H):
    """Screen box, outline (convex hull) and distance of every stand_in() object (hidden from the camera)."""
    from bpy_extras.object_utils import world_to_camera_view
    dg = bpy.context.evaluated_depsgraph_get()
    out, tris = [], {}
    for o in sc.objects:
        if o.type != "MESH" or not o.get("stand_in"):
            continue
        oe = o.evaluated_get(dg)
        me = oe.to_mesh()
        pts, zs = [], []
        mw = oe.matrix_world
        proj = []
        for v in me.vertices:
            p = world_to_camera_view(sc, sc.camera, mw @ v.co)
            proj.append((p.x * W, (1 - p.y) * H, p.z))
            if p.z > 0:
                pts.append((round(p.x * W, 1), round((1 - p.y) * H, 1)))
                zs.append(p.z)
        me.calc_loop_triangles()
        P = np.asarray(proj, np.float32).reshape(-1, 3)
        tri = np.asarray([lt.vertices[:] for lt in me.loop_triangles], np.int64).reshape(-1, 3)
        oe.to_mesh_clear()
        if len(tri):
            T = P[tri]                                            # (n, 3, 3): screen x, y, camera depth
            T = T[(T[..., 2] > 0).all(1)]
            if len(T) and zs:
                tris[f"t{len(out)}"] = T[..., :2]
                tris[f"z{len(out)}"] = np.float32(min(zs))
        if not pts:
            continue
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        if max(xs) < 0 or min(xs) >= W or max(ys) < 0 or min(ys) >= H:
            continue
        hull = _hull(pts)
        if len(hull) > 32:
            hull = [hull[int(i * len(hull) / 32)] for i in range(32)]
        out.append({"name": o.name, "x0": int(max(0, min(xs))), "y0": int(max(0, min(ys))), "x1": int(min(W - 1, max(xs))),
                    "y1": int(min(H - 1, max(ys))), "outline": [[int(round(x)), int(round(y))] for x, y in hull],
                    "depth": round(float(np.median(zs)), 3)})
    return out, tris


def main():
    job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
    out = job["out"]
    cam_cfg = {"auto_exposure": True, "key": 0.18, "meter_deadband_ev": 2.0, "default_look": "AgX - Medium High Contrast",
               "auto_wear": True, "haze": True, **(job.get("camera") or {})}
    res = {"ok": False, "error": None, "logs": "", "objects": [], "timings": {}, "camera": {}}

    def mark(name):
        res["timings"][name] = round(time.time() - T0, 3)

    def finish():
        with open(os.path.join(out, "result.json"), "w") as f:
            json.dump(res, f)

    # 1. the model's scene script, in a fresh empty scene, with the photokit helpers preloaded
    mark("start")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        bpy.context.preferences.edit.use_global_undo = False
        bpy.context.preferences.edit.undo_steps = 0
    except Exception:  # noqa: BLE001
        pass
    mark("factory_reset")
    photokit.SUBJECT = job.get("subject")
    photokit_scenes.CREATURE_STYLE = str((job.get("kit") or {}).get("creatures", "v4"))
    src = open(job["script"], encoding="utf-8").read()
    g = {"__name__": "__main__", "__file__": "scene.py"}
    if not job.get("plain"):                            # plain = the raw Blender API only (baseline): no helpers preloaded
        g.update({k: getattr(photokit, k) for k in photokit.__all__})
        if (job.get("kit") or {}).get("scene_kit", True):   # ablation kit {scene_kit: false}: base photokit only
            g.update({k: getattr(photokit_scenes, k) for k in photokit_scenes.__all__})
            g.update({k: getattr(photokit_parts, k) for k in photokit_parts.__all__})
    g["VARIANT"] = int(job.get("variant", 0))          # harness option variants: which VARIANTS entry this render uses
    buf = io.StringIO()
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(src, "scene.py", "exec"), g)
    except BaseException as e:  # noqa: BLE001  (SystemExit included)
        res["logs"] = buf.getvalue()[-3000:]
        res["error"] = model_traceback(e)
        finish()
        return
    res["logs"] = buf.getvalue()[-3000:]
    res["script_s"] = round(time.time() - t0, 3)
    mark("script_done")

    sc = bpy.context.scene
    if sc.camera is None:
        cams = [o for o in sc.objects if o.type == "CAMERA"]
        if not cams:
            res["error"] = "No camera: create a camera object and set bpy.context.scene.camera (or call camera(...))."
            finish()
            return
        sc.camera = cams[0]

    orient_cards(sc)

    # 2. harness render settings (fixed for every image)
    sc.render.engine = "CYCLES"
    sc.render.resolution_x, sc.render.resolution_y = int(job["width"]), int(job["height"])
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"
    sc.cycles.samples = int(job["samples"])
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.use_denoising = False          # OIDN / OptiX denoisers are neural networks: not used
    sc.cycles.seed = int(job.get("seed", 0))
    sc.cycles.max_bounces = int(job.get("max_bounces", 8))
    sc.render.use_motion_blur = False        # a still photograph; also keeps to the pre-warmed GPU kernels
    sc.cycles.sample_clamp_indirect = 10.0   # firefly control without a denoiser (no neural network)
    sc.cycles.blur_glossy = 0.5
    look = sc.view_settings.look
    sc.view_settings.view_transform = "AgX"  # the model may still choose look / exposure / gamma
    try:
        sc.view_settings.look = look
    except TypeError:
        pass
    if sc.view_settings.look in ("None", "NONE", "") and cam_cfg.get("default_look"):
        sc.view_settings.look = cam_cfg["default_look"]
    sc.frame_current = 1
    res["device"] = setup_device(sc, job.get("device", "OPTIX"))

    ec = float(sc.view_settings.exposure)
    auto_exposure = bool(cam_cfg["auto_exposure"]) and bool(sc.get("auto_exposure", True))
    haze_km = float(sc.get("haze_km", 0.0) or 0.0) if cam_cfg.get("haze") else 0.0
    notes = []
    if cam_cfg.get("auto_wear") and sc.get("auto_wear", True):
        n = photokit.auto_wear()
        if n:
            notes.append(f"surface wear added to {n} plain material(s)")

    objs = [o for o in sc.objects if o.type in RENDERABLE]
    for i, o in enumerate(objs, start=1):
        o.pass_index = i
    res["objects"] = [{"index": i, "name": o.name, "type": o.type} for i, o in enumerate(objs, start=1)]

    try:
        res["subject_cards"] = card_report(sc, int(job["width"]), int(job["height"]))
        res["stand_ins"], tris = stand_in_report(sc, int(job["width"]), int(job["height"]))
        if tris:
            np.savez(os.path.join(out, "standins.npz"), **tris)
    except Exception as e:  # noqa: BLE001
        res["stand_ins"] = []
        notes.append(f"stand-in report failed: {e}")

    vl = sc.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_object_index = True
    sc.use_nodes = False                    # no compositor: the model may not post-process, and passes are read directly
    sc.render.use_compositing = False

    # 3. render; passes (and the linear beauty) as a multilayer EXR read back with OpenImageIO
    t1 = time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            bpy.ops.render.render(write_still=False)
    except BaseException as e:  # noqa: BLE001
        res["error"] = f"Render failed: {type(e).__name__}: {e}"
        finish()
        return
    res["render_s"] = round(time.time() - t1, 3)
    mark("render_done")
    rr = bpy.data.images["Render Result"]
    exr = os.path.join(out, "passes.exr")
    sc.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    sc.render.image_settings.color_depth = "32"
    sc.render.image_settings.exr_codec = "NONE"
    rr.save_render(filepath=exr, scene=sc)
    mark("exr_saved")

    import OpenImageIO as oiio
    inp = oiio.ImageInput.open(exr)
    names = list(inp.spec().channelnames)
    px = inp.read_image(format="float")
    inp.close()
    os.remove(exr)
    mark("exr_read")
    zc = next(i for i, n in enumerate(names) if n.endswith("Depth.Z"))
    ic = next(i for i, n in enumerate(names) if ".IndexOB." in n)
    cc = [next(i for i, n in enumerate(names) if n.endswith(f"Combined.{ch}")) for ch in "RGBA"]
    depth = px[..., zc]
    depth = np.where(np.isfinite(depth) & (depth < BACKGROUND_DEPTH), depth, BACKGROUND_DEPTH).astype(np.float32)
    index = np.rint(px[..., ic]).astype(np.uint16)
    lin = np.nan_to_num(px[..., cc].astype(np.float32), nan=0.0, posinf=1e4)
    np.save(os.path.join(out, "depth.npy"), depth)
    np.save(os.path.join(out, "index.npy"), index)

    # 4. develop: aerial haze, metering, tone curve
    changed = False
    if haze_km > 0:
        lin2, note = aerial_haze(lin, depth, index, haze_km)
        changed = lin2 is not lin
        lin = lin2
        notes.append(note)
    ev_auto = 0.0
    ev_meter, m = meter(lin, float(cam_cfg["key"]))        # + = the render (at exposure 0) is darker than average
    if auto_exposure:
        ev_auto = safety_net(ev_meter - ec, float(cam_cfg["meter_deadband_ev"]))
    sc.view_settings.exposure = ec + ev_auto
    brightness = -(ev_meter - ec - ev_auto)                  # + = brighter than a normally exposed photo
    res["camera"].update({"metered_luminance": round(m, 5), "ev_meter": round(ev_meter, 2), "auto_exposure": auto_exposure,
                          "ev_auto": round(ev_auto, 2), "exposure": round(ec, 2), "brightness_ev": round(brightness, 2),
                          "look": sc.view_settings.look, "haze_km": haze_km})
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"
    png = os.path.join(out, "beauty.png")
    if changed:
        H, W = lin.shape[:2]
        img = bpy.data.images.new("developed", W, H, alpha=True, float_buffer=True)
        img.colorspace_settings.name = "Linear Rec.709"
        img.pixels.foreach_set(np.ascontiguousarray(lin[::-1]).ravel())     # Blender rows are bottom-up
        img.save_render(filepath=png, scene=sc)
    else:
        rr.save_render(filepath=png, scene=sc)
    mark("png_saved")
    meter_note = f"light meter: {brightness:+.1f} EV vs a normally exposed photo"
    if ev_auto:
        meter_note += f" (the render was {abs(ev_auto) + float(cam_cfg['meter_deadband_ev']):.1f} EV too " \
                      f"{'dark' if ev_auto > 0 else 'bright'}; the camera corrected it by {ev_auto:+.1f} EV)"
    if not job.get("plain"):
        notes.insert(0, meter_note)
    res["camera"]["notes"] = notes
    if sc.get("capture"):
        res["camera"]["capture"] = json.loads(sc["capture"])
    if job.get("zoom"):
        try:
            res["zoom"] = zoom_render(sc, rr, out, int(job["width"]), int(job["height"]))
        except Exception as e:  # noqa: BLE001
            res["zoom"] = {"error": str(e)[:300]}
    res["ok"] = True
    finish()


def zoom_render(sc, rr, out, W, H):
    """Second render of the living subject's region at a higher resolution (for the model's feedback only)."""
    from bpy_extras.object_utils import world_to_camera_view
    names = [o.get("creature") for o in sc.objects if o.get("creature")]
    if not names:
        return None
    pre = str(names[0])
    pts = []
    for o in sc.objects:
        if o.type not in RENDERABLE or not (o.name == pre or o.name.startswith(pre + "_")):
            continue
        for c in o.bound_box:
            p = world_to_camera_view(sc, sc.camera, o.matrix_world @ mathutils.Vector(c))
            if p.z > 0:
                pts.append((p.x, p.y))
    if not pts:
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = max(0.0, min(xs)), min(1.0, max(xs)), max(0.0, min(ys)), min(1.0, max(ys))
    if x1 <= x0 or y1 <= y0:
        return None
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max((x1 - x0) * W, (y1 - y0) * H) * 1.15            # square crop in pixels, 15 % margin
    side = min(side, float(min(W, H)))
    f = max(1.0, min(4.0, min(W, H) / side))
    hw, hh = side / 2 / W, side / 2 / H
    cx, cy = min(max(cx, hw), 1 - hw), min(max(cy, hh), 1 - hh)
    r = sc.render
    old = (r.resolution_x, r.resolution_y, r.use_border, r.use_crop_to_border)
    r.resolution_x, r.resolution_y = int(round(W * f)), int(round(H * f))
    r.use_border, r.use_crop_to_border = True, True
    r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = cx - hw, cx + hw, cy - hh, cy + hh
    with contextlib.redirect_stdout(io.StringIO()):
        bpy.ops.render.render(write_still=False)
    r.image_settings.file_format = "PNG"
    rr.save_render(filepath=os.path.join(out, "zoom.png"), scene=sc)
    r.resolution_x, r.resolution_y, r.use_border, r.use_crop_to_border = old
    return {"name": pre, "factor": round(f, 2), "box": [round((cx - hw) * W), round((1 - cy - hh) * H),
                                                         round((cx + hw) * W), round((1 - cy + hh) * H)]}


main()
