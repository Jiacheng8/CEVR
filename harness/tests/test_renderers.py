"""Acceptance 1-3: renderers render handwritten code; sandbox/validator security; replay determinism."""
import asyncio
import io
import json
import subprocess

import numpy as np
import pytest
from PIL import Image

from core.config import load_config
from renderers.base import get_renderer_class

CFG = load_config()


def canvas_renderer(timeout_ms=None):
    rcfg = dict(CFG["renderers"]["canvas2d"])
    if timeout_ms:
        rcfg["timeout_ms"] = timeout_ms
    return get_renderer_class("canvas2d")(rcfg, CFG["canvas"], seed=123)


def px(png, xy):
    return Image.open(io.BytesIO(png)).convert("RGB").getpixel(xy)


def run(coro):
    return asyncio.run(coro)


# ----------------------------------------------------------------------------- 1. rendering
SCENE_JS = """
const sky = ctx.createLinearGradient(0, 0, 0, HEIGHT);
sky.addColorStop(0, '#1d3b6e'); sky.addColorStop(1, '#f5b971');
ctx.fillStyle = sky; ctx.fillRect(0, 0, WIDTH, HEIGHT * 0.7);
ctx.fillStyle = '#2f5d34'; ctx.beginPath(); ctx.moveTo(0, HEIGHT * 0.7);
for (let x = 0; x <= WIDTH; x += 16) ctx.lineTo(x, HEIGHT * 0.65 + Math.sin(x / 40) * 12 + Math.random() * 6);
ctx.lineTo(WIDTH, HEIGHT); ctx.lineTo(0, HEIGHT); ctx.closePath(); ctx.fill();
const sun = ctx.createRadialGradient(380, 140, 5, 380, 140, 60);
sun.addColorStop(0, '#fff6d5'); sun.addColorStop(1, 'rgba(255,200,120,0)');
ctx.fillStyle = sun; ctx.beginPath(); ctx.arc(380, 140, 60, 0, Math.PI * 2); ctx.fill();
const p = new Path2D('M 100 400 L 140 300 L 180 400 Z'); ctx.fillStyle = '#123'; ctx.fill(p);
ctx.save(); ctx.translate(256, 256); ctx.rotate(0.3); ctx.filter = 'blur(1px)'; ctx.fillStyle = 'red';
ctx.fillRect(-10, -10, 20, 20); ctx.restore();
state.tree = (x, y) => { ctx.fillStyle = '#0a3'; ctx.beginPath(); ctx.arc(x, y, 12, 0, 7); ctx.fill(); };
console.log('measure', Math.round(ctx.measureText('hello').width) > 0);
"""


def test_canvas_renders_handwritten_code():
    s = canvas_renderer().new_session()
    r = run(s.step([SCENE_JS], 1))
    assert [b.status for b in r.blocks] == ["ok"], r.blocks
    im = Image.open(io.BytesIO(r.png))
    assert im.size == (512, 512) and im.mode == "RGB"
    assert px(r.png, (5, 5)) != (255, 255, 255)           # sky painted
    assert "measure true" in r.blocks[0].logs                # console output returned
    # persistent canvas + persistent state across turns
    r2 = run(s.step(["state.tree(50, 50); ctx.fillStyle='#ff00ff'; ctx.fillRect(500,500,12,12);"], 2))
    assert r2.blocks[0].status == "ok"
    assert px(r2.png, (505, 505)) == (255, 0, 255)
    assert px(r2.png, (5, 5)) == px(r.png, (5, 5))           # turn-1 drawing still there


def test_canvas_error_is_rolled_back_and_reported():
    s = canvas_renderer().new_session()
    r = run(s.step(["ctx.fillStyle='blue'; ctx.fillRect(0,0,512,512); undefinedFn();", "ctx.fillRect(0,0,1,1)"], 1))
    assert [b.status for b in r.blocks] == ["error", "skipped"]
    assert "ReferenceError: undefinedFn is not defined" in r.blocks[0].error
    assert "turn1_block1.js:1" in r.blocks[0].error          # position inside the model's code
    assert px(r.png, (100, 100)) == (255, 255, 255)          # partial drawing rolled back
    assert s.history == []


def test_blocks_have_independent_scopes():
    """Two blocks may both declare `const g`; anything shared goes through `state`."""
    s = canvas_renderer().new_session()
    b1 = ("const g = ctx.createLinearGradient(0, 0, 0, HEIGHT); g.addColorStop(0, '#00f'); g.addColorStop(1, '#00f');"
          " ctx.fillStyle = g; ctx.fillRect(0, 0, WIDTH, 100);"
          " let n = 1; var v = 2; function helper() { return 3; } state.box = (x, c) => { ctx.fillStyle = c; ctx.fillRect(x, 300, 20, 20); };")
    b2 = ("const g = ctx.createLinearGradient(0, 0, WIDTH, 0); g.addColorStop(0, '#f00'); g.addColorStop(1, '#f00');"
          " ctx.fillStyle = g; ctx.fillRect(0, 200, WIDTH, 50); let n = 2; var v = 3; state.box(10, '#0f0');"
          " console.log(typeof helper, typeof globalThis.v)")
    r = run(s.step([b1, b2], 1))
    assert [b.status for b in r.blocks] == ["ok", "ok"], r.blocks
    assert r.blocks[1].logs == "undefined undefined"      # function/var do not leak between blocks either
    assert px(r.png, (5, 5)) == (0, 0, 255) and px(r.png, (5, 210)) == (255, 0, 0) and px(r.png, (15, 305)) == (0, 255, 0)
    # next turn: same names again, state helper still there (the replay re-creates it)
    r2 = run(s.step(["const g = 1; let n = 3; state.box(100, '#ff0'); console.log(g + n)"], 2))
    assert r2.blocks[0].status == "ok" and r2.blocks[0].logs == "4"
    assert px(r2.png, (105, 305)) == (255, 255, 0) and px(r2.png, (15, 305)) == (0, 255, 0)
    # undeclared reuse of another block's variable fails clearly
    r3 = run(s.step(["ctx.fillStyle = g;"], 3))
    assert r3.blocks[0].status == "error" and "ReferenceError: g is not defined" in r3.blocks[0].error


def test_error_positions_point_into_model_code():
    s = canvas_renderer().new_session()
    r = run(s.step(["const a = 1;\nconst b = a + 1;\nmissingFn(b);"], 1))
    assert "ReferenceError: missingFn is not defined" in r.blocks[0].error and "turn1_block1.js:3:1" in r.blocks[0].error
    r = run(s.step(["ctx.fillRect(0, 0,"], 2))
    assert r.blocks[0].error.startswith("turn2_block1.js:1\nctx.fillRect(0, 0,")
    assert "SyntaxError: Unexpected end of input" in r.blocks[0].error and "})();" not in r.blocks[0].error


def test_canvas_syntax_error_reported():
    s = canvas_renderer().new_session()
    r = run(s.step(["ctx.fillRect(0,0,10,10"], 1))
    assert r.blocks[0].status == "error" and "SyntaxError" in r.blocks[0].error


# ----------------------------------------------------------------------------- 2. security
ESCAPES = {
    "require": "require('fs')",
    "process": "process.exit(1)",
    "loadImage": "loadImage('/etc/passwd')",
    "Image": "new Image()",
    "fetch": "fetch('http://example.com')",
    "eval": "eval('1+1')",
    "Function": "new Function('return 1')()",
    "ctor_global": "this.constructor.constructor('return process')().exit(3)",
    "ctor_ctx": "ctx.constructor.constructor('return process')().exit(3)",
    "proto_ctx": "Object.getPrototypeOf(ctx).constructor.constructor('return process')()",
    "ctor_method": "ctx.fillRect.constructor('return process')()",
    "host_error": "try { ctx.createLinearGradient() } catch (e) { e.constructor.constructor('return process')().exit(3) }",
    "callback_arg": "ctx.setLineDash([1, 2]); ctx.getLineDash().map((x, i, arr) => arr.constructor.constructor('return process')().exit(3))",
    "callback_this": "ctx.setLineDash([1, 2]); ctx.getLineDash().map(function () { return this.constructor.constructor('return process')().exit(3) }, ctx.getLineDash())",
    "resize_canvas": "canvas.width = 100000",
    "globalThis_require": "globalThis.require('child_process')",
}


@pytest.mark.parametrize("name", sorted(ESCAPES))
def test_canvas_sandbox_blocks(name):
    s = canvas_renderer().new_session()
    r = run(s.step([ESCAPES[name], "console.log('still alive')"], 1))
    b = r.blocks[0]
    assert b.status == "error", f"{name} was not blocked: {b}"
    assert r.blocks[1].status == "skipped"


def test_canvas_dynamic_import_blocked(tmp_path):
    """import() returns a rejected promise inside the vm context (no module loader is provided)."""
    target = tmp_path / "pwned"
    s = canvas_renderer().new_session()
    code = (f"import('node:fs').then(m => {{ m.writeFileSync('{target}', 'x'); console.log('IMPORTED'); }})"
            ".catch(e => console.log('blocked: ' + e.message))")
    r = run(s.step([code], 1))
    assert "IMPORTED" not in r.blocks[0].logs and "blocked" in r.blocks[0].logs
    assert not target.exists()


def test_canvas_host_objects_have_no_prototype():
    s = canvas_renderer().new_session()
    r = run(s.step(["ctx.setLineDash([1, 2]); const d = ctx.getLineDash();"
                    "console.log(Object.getPrototypeOf(ctx) === null, ctx.constructor === undefined,"
                    " d.constructor === undefined, Object.getPrototypeOf(d) === null, d.length, d[1])"], 1))
    assert r.blocks[0].status == "ok" and r.blocks[0].logs == "true true true true 2 2"


def test_canvas_infinite_loop_times_out():
    s = canvas_renderer(timeout_ms=1500).new_session()
    r = run(s.step(["while (true) {}"], 1))
    assert r.blocks[0].status == "error" and "TimeoutError" in r.blocks[0].error
    # async infinite loop (microtasks) is also covered by the timeout
    r = run(s.step(["(async () => { while (true) { await null; } })()"], 2))
    assert r.blocks[0].status == "error" and "TimeoutError" in r.blocks[0].error


def test_canvas_no_secrets_in_renderer_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    from renderers.canvas2d import Canvas2DRenderer
    assert "OPENAI_API_KEY" not in Canvas2DRenderer._scrubbed_env()


def test_node_permission_model_blocks_fs_write():
    """Defense in depth: even host-realm code in the renderer process cannot write files."""
    r = canvas_renderer()
    cmd = r.node_command()[:-1] + ["-e", "require('fs').writeFileSync('/tmp/_c2i_test','x')"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode != 0 and "ERR_ACCESS_DENIED" in p.stderr


# ----------------------------------------------------------------------------- 3. replay determinism
def test_replay_is_pixel_identical():
    history = [SCENE_JS,
               "for (let i = 0; i < 400; i++) { ctx.fillStyle = `hsla(${Math.random()*360},70%,50%,0.5)`;"
               " ctx.beginPath(); ctx.arc(Math.random()*WIDTH, Math.random()*HEIGHT, 2+Math.random()*8, 0, 7); ctx.fill(); }"
               " ctx.fillText(new Date().toISOString() + ' ' + Date.now(), 10, 20);",
               "state.tree(300, 300); ctx.globalCompositeOperation = 'multiply'; ctx.fillStyle='#88f'; ctx.fillRect(0,0,256,256);"]
    r = canvas_renderer()
    a = run(r.render(history, ["ctx.fillRect(0, 0, 3, 3)"]))
    b = run(r.render(history, ["ctx.fillRect(0, 0, 3, 3)"]))
    assert not a["history_errors"] and not b["history_errors"]
    A = np.array(Image.open(io.BytesIO(a["png"])))
    B = np.array(Image.open(io.BytesIO(b["png"])))
    assert A.shape == (512, 512, 4) and np.array_equal(A, B)
    # Persistent session (turn by turn) == one-shot replay of the same history
    s = r.new_session()
    for k, code in enumerate(history, 1):
        run(s.step([code], k))
    c = run(r.render(history, []))
    C = np.array(Image.open(io.BytesIO(c["png"])).convert("RGB"))
    S = np.array(Image.open(io.BytesIO(s.current_png())))
    assert np.array_equal(C, S)


def test_math_random_is_seeded():
    r = canvas_renderer()
    a = run(r.render([], ["console.log(Math.random(), Math.random())"]))
    b = run(r.render([], ["console.log(Math.random(), Math.random())"]))
    assert a["results"][0]["logs"] == b["results"][0]["logs"]
