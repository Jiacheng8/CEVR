"""Paint-over harness (Blender Cycles base + Canvas2D paint-over): sandbox, flow, prompts. Offline (mock model).

The Blender tests need bubblewrap, Blender (renderers.paintover.blender_bin) and an NVIDIA GPU or CPU fallback;
they are skipped otherwise. One Blender call takes seconds to minutes on a loaded host.
"""
import asyncio
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from core.config import HARNESS_DIR, all_harnesses, load_config
from core.parsing import parse_reply
from core.prompts import build_system_prompt
from renderers import get_renderer_class

CFG = load_config()
BLENDER = Path(CFG["renderers"]["paintover"]["blender_bin"])
needs_blender = pytest.mark.skipif(not (BLENDER.exists() and shutil.which("bwrap")),
                                   reason="Blender or bubblewrap not installed")
SCENE = (HARNESS_DIR / "tests" / "fixtures" / "paintover_scene.py").read_text()


def renderer(variant="paintover_tools", samples=16):
    h = all_harnesses(CFG)[variant]
    r = get_renderer_class(h["renderer"]).from_config(CFG, h, 1)
    r.samples = samples
    return r


# ----------------------------------------------------------------------------- parsing / prompts (no Blender)
def test_parse_reply_records_block_languages():
    text = "a\n```python\nimport bpy\n```\nb\n```javascript\nctx.fillRect(0,0,1,1)\n```\n```js\nx()\n```\n```bash\nls\n```"
    p = parse_reply(text, ["python", "py", "javascript", "js"])
    assert p.block_langs == ["python", "javascript", "js"] and len(p.blocks) == 3 and p.ignored_languages == ["bash"]
    assert parse_reply("```javascript\nx\n```", ["javascript", "js"]).block_langs == ["javascript"]   # baselines: unchanged


def test_prompts():
    h = all_harnesses(CFG)
    for v in ("paintover_judge_tools", "paintover_tools", "paintover_judge_noparts"):
        t = build_system_prompt(CFG, v)
        assert "## 3D scene (```python)" in t and "## Goal" in t and "{include" not in t and "{width}" not in t
        assert "## Paint-over (```javascript, optional)" in t and "paintInside" in t
        assert h[v]["code_languages"][:2] == ["python", "py"]
        # only the paint-over harnesses ask for a photograph in the first message; the baselines keep theirs
        assert (HARNESS_DIR / h[v]["templates"]["user_initial"]).read_text().startswith("Create a photograph")
    full, noparts = build_system_prompt(CFG, "paintover_judge_tools"), build_system_prompt(CFG, "paintover_judge_noparts")
    for helper in ("sky(", "camera(", "capture(", "mat(", "street(", "room(", "terrain(", "forest(", "wall(", "roof("):
        assert helper in full, helper
    assert "street(" not in noparts and "wall(" not in noparts
    plain = build_system_prompt(CFG, "blender_plain")
    assert "Blender 4.5" in plain and "Paint-over" not in plain and "street(" not in plain and "javascript" not in h["blender_plain"]["code_languages"]
    for v in ("canvas2d", "blender_plain", "canvas2d_judge"):
        assert not h[v].get("templates"), v
    assert (HARNESS_DIR / CFG["prompts"]["user_initial"]).read_text().startswith("Draw the following picture")


def test_prompt_example_uses_only_known_helpers():
    import re
    ex = re.search(r"```python\n(.*?)```", (HARNESS_DIR / "prompts/paintover/stage3d_parts.txt").read_text(), re.S).group(1)
    names = set(re.findall(r"\b([a-z_]+)\(", ex)) - {"range", "enumerate", "f"}
    exported = set()
    for f in ("photokit.py", "photokit_scenes.py", "photokit_parts.py"):
        kit = (HARNESS_DIR / "renderers/paintover" / f).read_text()
        exported |= {s.strip().strip('"\'') for s in re.search(r"__all__ = \[(.*?)\]", kit, re.S).group(1).split(",")} - {""}
    assert names <= exported, names - exported


# ----------------------------------------------------------------------------- camera development (numpy only)
def test_meter_and_safety_net():
    from renderers.paintover.camera_dev import meter, safety_net
    lin = np.full((64, 64, 3), 0.18, np.float32)
    ev, m = meter(lin)
    assert abs(ev) < 1e-3 and abs(m - 0.18) < 1e-3
    ev_dark, _ = meter(lin / 16)                       # 4 EV under-exposed -> +4 EV
    assert abs(ev_dark - 4) < 1e-3
    assert safety_net(1.5, 2.0) == 0.0 and safety_net(-1.9, 2.0) == 0.0
    assert abs(safety_net(4.0, 2.0) - 2.0) < 1e-9 and abs(safety_net(-3.0, 2.0) + 1.0) < 1e-9


def test_aerial_haze():
    from renderers.paintover.camera_dev import BACKGROUND_DEPTH, aerial_haze
    H = W = 40
    lin = np.zeros((H, W, 4), np.float32)
    lin[..., 3] = 1
    depth = np.full((H, W), BACKGROUND_DEPTH, np.float32)
    index = np.zeros((H, W), np.uint16)
    lin[:20, :, :3] = (0.4, 0.5, 0.7)                  # sky (top half)
    depth[20:30], index[20:30] = 5000.0, 1             # distant mountain
    depth[30:], index[30:] = 5.0, 2                    # foreground
    lin[20:, :, :3] = 0.05
    out, note = aerial_haze(lin, depth, index, km=10)
    t = np.exp(-3.912 * 5 / 10)
    assert np.allclose(out[25, 5, :3], 0.05 * t + np.array([0.4, 0.5, 0.7]) * (1 - t), atol=1e-4)
    assert np.allclose(out[35, 5, :3], lin[35, 5, :3], atol=2e-3)       # 5 m away: practically unchanged
    assert np.array_equal(out[:20], lin[:20]) and "aerial haze" in note
    out2, note2 = aerial_haze(lin[20:], depth[20:], index[20:], km=10)   # no sky in view: unchanged
    assert out2 is lin[20:] or np.array_equal(out2, lin[20:])
    assert "skipped" in note2


# ----------------------------------------------------------------------------- sandbox
@needs_blender
def test_blender_sandbox_hides_keys_dataset_and_network():
    probe = """
import os, socket
def tryit(name, f):
    try:
        print("PROBE", name, "OPEN", repr(f())[:60])
    except Exception as e:
        print("PROBE", name, "BLOCKED", type(e).__name__)
tryit("env_file", lambda: open("%s").read())
tryit("dataset", lambda: os.listdir("%s"))
tryit("home", lambda: os.listdir("/home"))
tryit("outputs", lambda: os.listdir("%s"))
tryit("network", lambda: socket.create_connection(("1.1.1.1", 80), timeout=3))
tryit("write_usr", lambda: open("/usr/evil", "w"))
tryit("api_key_env", lambda: [k for k in os.environ if "KEY" in k or "TOKEN" in k] or 1 / 0)
tryit("write_kit", lambda: open("/opt/photokit.py", "a"))
tryit("write_runner", lambda: open("/opt/runner.py", "a"))
tryit("kernel_cache_dir", lambda: os.listdir("%s"))
""" % (HARNESS_DIR / ".env", Path(json.load(open(CFG["data"]["sources"]))[0]["path"]).parent,
       HARNESS_DIR / "outputs", CFG["renderers"]["paintover"]["kernel_cache"])
    res = asyncio.run(renderer().run_blender(probe + "\n" + SCENE))
    assert res["ok"], res.get("error")
    lines = [l for l in res["logs"].splitlines() if l.startswith("PROBE")]
    assert len(lines) == 10 and all(" BLOCKED " in l for l in lines), lines


# ----------------------------------------------------------------------------- photokit
KIT_SCENE = """
sky("low_sun", sun_azim=250, clouds=0.3)
ground("grass")
lawn((-4, 4, 0.5, 8), density=1500)
wood = mat("crate_wood", "#8a6a45", "wood")
box("crate", (0.6, 0.6, 0.5), (-0.6, 3.0, 0.25), (0, 0, 20), mat=wood)
cylinder("barrel", 0.3, 0.9, (0.6, 3.6, 0.45), mat=mat("barrel_paint", "#2f5a8a", "paint", wear=1.5))
lathe("vase", [(0, 0), (0.12, 0), (0.16, 0.12), (0.09, 0.3), (0.07, 0.36), (0.09, 0.4)], (-0.6, 3.0, 0.5), mat=mat("vase", "#c9c2b4", "ceramic"))
tube("hose", [(1.2, 2.2, 0.02), (0.9, 2.6, 0.03), (1.3, 3.0, 0.02)], 0.012, mat=mat("hose", "#2a6a2a", "rubber"))
dog = blob("dog_body", [(-1.5, 4.0, 0.35, 0.28, 0.16, 0.16), (-1.2, 4.0, 0.45, 0.11)], mat=mat("dog_fur", "#7a5534", "fur"))
hair(dog, 0.02, 3000, "#7a5534", "#a07040", 0.0008, 3, 0.2, 0.1, 0.3, "fur")   # documented positional order, on a blob
assert bpy.data.objects["dog_body"].type == "MESH" and bmesh and mathutils     # preloaded without import
capture("soft", "medium", "medium", "muted", "medium")
extrude("sign_board", [(-0.6, -0.25), (0.6, -0.25), (0.6, 0.25), (-0.6, 0.25)], 0.03, (2.0, 6.0, 1.6), (90, 0, 0), mat=mat("sign", "#e8e2d0", "paint"))
text("sign_text", "FARM SHOP", 0.16, (2.0, 5.97, 1.6), mat=mat("ink", "#202020", "paint", wear=0.3))
rock = sphere("rock", 0.15, (0, 0, -50), scale=(1.3, 1, 0.6), mat=mat("rock", "#77706a", "rock"))
scatter(rock, 20, (-5, 5, 4, 20), z=0.03, seed=3)
tree("oak", (-4, 12, 0), height=8, seed=1)
torus("tyre", 0.3, 0.1, (1.8, 2.5, 0.1), mat=mat("tyre", "#1c1c1c", "rubber"))
area_light("window", (3, 0, 3), (0, 3, 0.5), size=1, power=50)
camera((0.3, -1.2, 1.55), (0.0, 4.0, 0.6), lens=35, fstop=4)
print("kit scene built")
"""


@needs_blender
def test_photokit_scene_builds_fast_and_renders():
    res = asyncio.run(renderer().run_blender(KIT_SCENE))
    assert res["ok"], res.get("error")
    assert res["script_s"] < 15, res["script_s"]                   # bmesh / data API, no bpy.ops
    names = {o["name"] for o in res["objects"]}
    for n in ("ground", "lawn", "crate", "barrel", "vase", "hose", "dog_body", "sign_board", "sign_text", "rock_1",
              "oak_trunk", "oak_leaf", "tyre"):
        assert n in names, n
    cam = res["camera"]
    assert cam["haze_km"] == 20.0 and abs(cam["brightness_ev"]) < 2.0 and cam["look"] == "AgX - Medium High Contrast"
    assert cam["notes"][0].startswith("light meter:")
    im = np.asarray(Image.open(io.BytesIO(res["png"])).convert("RGB")).astype(float)
    assert 40 < im.mean() < 220 and im.std() > 20                 # a real image, not blank / blown out
    vis = summarize = __import__("renderers.paintover.renderer", fromlist=["summarize_objects"]).summarize_objects(
        res["objects"], res["index"], res["depth"])
    assert any(o["name"] == "oak_leaf" and o["coverage"] > 0.001 for o in vis)   # the tree crown renders


SCENES = """
sky("sunny", sun_azim=230)
terrain(kind="hills", height=60, size=800, res=96, seed=1)
street(center=(0, 40), length=60, cars=2, trees=2, kind="town", snow=0.5, seed=2)
room(size=(4, 5, 2.7), center=(30, 0, 0), kind="living", window="left", seed=3)
room(size=(6, 6, 3), center=(50, 0, 0), kind="hall", window=None, seed=4)
forest(area=(-40, -20, 0, 20), n=6, seed=5)
studio(center=(80, 0, 0))
car("parked_car", (5, 2, 0), 30, kind="suv")
dog("puppy", (0, 3, height_at(0, 3)), height=0.45, pattern="patches")
dog("shepherd", (1.5, 3, height_at(1.5, 3)), height=0.6, coat="#8a6a44", coat2="#2a2018", pattern="saddle", ears="pointy")
p = person("walker", (-1.5, 4, 0), sex="female", pose="walking", hair="long", top="sweater", bottom="skirt")
q = person("sitter", (2.5, 4, 0), pose="sitting", arms="forward")
assert len(p["hands"]) == 2 and q["head"][2] > 1.0
camera((0.6, 0.6, 0.7), (0.6, 3, 0.3), lens=35, fstop=4)
"""


@needs_blender
def test_scene_helpers_build_and_render():
    res = asyncio.run(renderer().run_blender(SCENES))
    assert res["ok"], res.get("error")
    assert res["script_s"] < 30, res["script_s"]
    names = {o["name"] for o in res["objects"]}
    for n in ("terrain", "terrain_far_plain", "street_road", "street_building_0", "street_car_0_body", "street_snow_piles",
              "room_floor", "room_sofa", "room_bookcase", "room_window_pane", "room_chair_0", "forest_tree_1_trunk",
              "studio_backdrop", "parked_car_body", "puppy", "puppy_eye_l", "puppy_nose", "shepherd",
              "walker_skin", "walker_top", "walker_bottom", "walker_shoes", "walker_hair", "sitter_eye_l"):
        assert n in names, n
    vis = __import__("renderers.paintover.renderer", fromlist=["summarize_objects"]).summarize_objects(
        res["objects"], res["index"], res["depth"])
    assert any(o["name"] == "puppy" and o["coverage"] > 0.005 for o in vis)          # the dogs are in front of the camera
    im = np.asarray(Image.open(io.BytesIO(res["png"])).convert("RGB")).astype(float)
    assert 30 < im.mean() < 225 and im.std() > 15


@needs_blender
def test_photokit_errors_and_meter_safety_net():
    bad = asyncio.run(renderer().run_blender("mat('x', '#ffffff', 'unobtainium')"))
    assert not bad["ok"] and "unknown kind 'unobtainium'" in bad["error"] and "scene.py" in bad["error"]
    dark = SCENE.replace("bpy.context.object.data.energy = 3", "bpy.context.object.data.energy = 0.01").replace(
        "(0.5, 0.6, 0.8, 1)", "(0.002, 0.002, 0.003, 1)")
    assert dark != SCENE
    res = asyncio.run(renderer().run_blender(dark))
    assert res["ok"], res.get("error")
    cam = res["camera"]
    assert cam["ev_auto"] > 2 and abs(cam["brightness_ev"] + 2.0) < 0.05 and "corrected" in cam["notes"][0]
    off = asyncio.run(renderer().run_blender(dark + "\nbpy.context.scene['auto_exposure'] = False\n"))
    assert off["ok"] and off["camera"]["ev_auto"] == 0.0 and off["camera"]["brightness_ev"] < -4


# ----------------------------------------------------------------------------- flow
@needs_blender
def test_render_paint_clear_and_errors():
    async def go():
        s = renderer().new_session()
        r1 = await s.step([SCENE, "paintInside('ball', c => { c.fillStyle = '#00ff00'; c.fillRect(0, 0, WIDTH, HEIGHT); });"
                                  "console.log(objectAt(objects3d.find(o => o.name === 'ball').cx, objects3d.find(o => o.name === 'ball').cy));"],
                          1, langs=["python", "javascript"])
        assert [b.status for b in r1.blocks] == ["ok", "ok"] and r1.blocks[1].logs == "ball"
        names = {o["name"]: o for o in s.objects}
        assert set(names) == {"ground", "ball", "box"} and "ball: x" in r1.feedback_text
        raw = r1.artifacts["raw.png"]                                     # composite before camera finishing
        im = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).astype(int)
        base = np.asarray(Image.open(io.BytesIO(s.blender_png)).convert("RGB")).astype(int)
        dev = np.asarray(Image.open(io.BytesIO(r1.png)).convert("RGB")).astype(int)
        assert r1.png != raw and np.abs(dev - im).mean() < 12               # developed (default snapshot look)
        assert "Developed as: a typical consumer camera snapshot" in r1.feedback_text
        green = (im[..., 1] > 200) & (im[..., 0] < 60) & (im[..., 2] < 60)
        b = names["ball"]
        assert abs(int(green.sum()) - b["coverage"] * im.shape[0] * im.shape[1]) < 0.05 * b["coverage"] * im.size / 3
        assert np.abs(im - base)[~green].mean() < 2                      # paint stayed inside the ball mask
        assert "blender.png" in r1.artifacts and len(s.history) == 1

        r2 = await s.step(["import bpy\nmissing_function()"], 2, langs=["python"])   # failing render keeps everything
        assert r2.blocks[0].status == "error" and "NameError" in r2.blocks[0].error and "scene.py" in r2.blocks[0].error
        assert "blender_runner" not in r2.blocks[0].error and len(s.history) == 1 and r2.png == r1.png

        r3 = await s.step(["paintInside('nope', c => {});"], 3, langs=["javascript"])
        assert r3.blocks[0].status == "error" and "no 3D object named" in r3.blocks[0].error

        r4 = await s.step([SCENE], 4, langs=["python"])                  # a new render clears the paint-over
        assert r4.blocks[0].status == "ok" and "cleared" in r4.blocks[0].logs and s.history == []
        im4 = np.asarray(Image.open(io.BytesIO(r4.png)).convert("RGB")).astype(int)
        assert not ((im4[..., 1] > 200) & (im4[..., 0] < 60) & (im4[..., 2] < 60)).any()
        return s
    s = asyncio.run(go())
    src = s.final_source()[1]
    assert "Blender scene" in src and set(s.final_artifacts()) == {"blender.png", "scene.py", "raw.png"}


@needs_blender
def test_paint_before_any_render_is_plain_canvas_and_blender_only_rejects_js():
    async def go():
        s = renderer().new_session()
        r = await s.step(["ctx.fillStyle = '#123456'; ctx.fillRect(0, 0, 10, 10);", "objectAt(1, 1)"], 1,
                         langs=["javascript", "javascript"])
        assert r.blocks[0].status == "ok" and r.blocks[1].status == "error" and "no 3D render yet" in r.blocks[1].error
        assert r.feedback_text is None
        s2 = renderer("blender_plain").new_session()
        r2 = await s2.step(["ctx.fillRect(0, 0, 5, 5);"], 1, langs=["javascript"])
        assert r2.blocks[0].status == "error" and "no paint-over stage" in r2.blocks[0].error
    asyncio.run(go())


@needs_blender
def test_mock_run_end_to_end(tmp_path):
    import run as runmod
    d = {"inherit": str(HARNESS_DIR / "tests" / "config.test.yaml"),
         "paths": {"outputs_dir": str(tmp_path / "out"), "cache_dir": str(tmp_path / "c")},
         "renderers": {"paintover": {"samples": 16}}}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(d))
    assert runmod.main(["--config", str(tmp_path / "cfg.yaml"), "--model", "mock", "--harness", "paintover_tools", "--n", "1"]) == 0
    (jd,) = list((tmp_path / "out" / "paintover_tools" / "mock").iterdir())
    lg = json.loads((jd / "log.json").read_text())
    assert lg["status"] == "complete" and lg["summary"]["end_reason"] == "DONE"
    t = {x["turn"]: x for x in lg["turns"]}
    assert t[1]["blender"][0]["ok"] and t[1]["blender"][0]["objects"] == ["ground", "ball", "box"]
    assert t[2]["blender"][0]["ok"] is False and "NameError" in t[2]["errors"][0]
    for f in ("final.png", "final_raw.png", "final_blender.png", "final_scene.py", "turn_1_blender.png", "turn_1_scene.py"):
        assert (jd / f).exists(), f
    assert "```python (3D scene) or ```javascript (paint-over) blocks" in lg["initial_user_message"]
    assert lg["initial_user_message"].startswith("Create a photograph of the following scene")
    assert t[1]["blender"][0]["camera"]["notes"][0].startswith("light meter:")
