"""Offline mock provider: deterministic scripted replies, no network, no key.

Used by tests and for exercising the pipeline. Turn 1 draws a background, turn 2
contains a deliberate error (to exercise error feedback and rollback), turn 3 draws a
subject, turn 4 replies DONE. The harness is read from `metadata["harness"]`.
"""
from __future__ import annotations

import asyncio
from typing import Any

from .base import BaseAdapter, Message, ModelAPIError, ModelResponse, Usage, compute_cost
from .registry import register_adapter

_CANVAS = [
    "Plan: sky gradient, ground, then the subject.\n```javascript\n"
    "const g = ctx.createLinearGradient(0, 0, 0, HEIGHT);\n"
    "g.addColorStop(0, '#7fb3e6'); g.addColorStop(1, '#e8f1f8');\n"
    "ctx.fillStyle = g; ctx.fillRect(0, 0, WIDTH, HEIGHT);\n"
    "ctx.fillStyle = '#4f7d3a'; ctx.fillRect(0, HEIGHT * 0.65, WIDTH, HEIGHT * 0.35);\n"
    "state.rand = (a, b) => a + Math.random() * (b - a);\n```",
    "Add grass.\n```javascript\nfor (let i = 0; i < 300; i++) { ctx.fillStyle = 'rgba(30,80,20,0.5)';"
    " ctx.fillRect(state.rand(0, WIDTH), state.rand(HEIGHT * 0.65, HEIGHT), 2, 6); }\n"
    "ctx.drawFancyThing();\n```",
    "Fix: draw the subject.\n```javascript\nctx.save(); ctx.translate(WIDTH / 2, HEIGHT * 0.6);\n"
    "ctx.fillStyle = '#c0392b'; ctx.beginPath(); ctx.ellipse(0, 0, 90, 50, 0, 0, Math.PI * 2); ctx.fill();\n"
    "ctx.restore(); console.log('subject drawn');\n```",
    "DONE",
]


# Photo harness: uses the library where it exists (functions of disabled modules are absent).


# Scene harness: build, a deliberate error (unknown material), a targeted update, DONE.


# PVD: draws, then says DONE too early (exercises the DONE gate), draws again, then insists on DONE.


_BPY_SCENE = (
    "import bpy, math\n"
    "bpy.ops.mesh.primitive_plane_add(size=20); g = bpy.context.object; g.name = 'ground'\n"
    "m = bpy.data.materials.new('ground'); m.use_nodes = True\n"
    "m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.3, 0.35, 0.25, 1); g.data.materials.append(m)\n"
    "bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=(0, 0, 1)); b = bpy.context.object; b.name = 'ball'\n"
    "mb = bpy.data.materials.new('ball'); mb.use_nodes = True\n"
    "mb.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.8, 0.05, 0.05, 1); b.data.materials.append(mb)\n"
    "bpy.ops.mesh.primitive_cube_add(size=1, location=(2.2, 0.8, 0.5)); bpy.context.object.name = 'box'\n"
    "bpy.ops.object.light_add(type='SUN', rotation=(math.radians(40), 0, math.radians(30))); bpy.context.object.data.energy = 3\n"
    "w = bpy.data.worlds.new('w'); bpy.context.scene.world = w; w.use_nodes = True\n"
    "w.node_tree.nodes['Background'].inputs['Color'].default_value = (0.5, 0.6, 0.8, 1)\n"
    "bpy.ops.object.camera_add(location=(0, -7, 2.2), rotation=(math.radians(82), 0, 0)); bpy.context.scene.camera = bpy.context.object\n"
    "print('scene built')\n")
_PAINT = [   # 3D scene + paint-over inside the ball, then a failing python block (paint kept), then DONE
    "Build the scene, then paint the ball.\n```python\n" + _BPY_SCENE + "```\n"
    "```javascript\npaintInside('ball', c => { c.fillStyle = '#00ff00'; c.fillRect(0, 0, WIDTH, HEIGHT); });\n"
    "console.log(objects3d.map(o => o.name).join(','), objectAt(objects3d.find(o => o.name === 'ball').cx, "
    "objects3d.find(o => o.name === 'ball').cy));\n```",
    "```python\nimport bpy\nmissing_function()\n```",
    "DONE",
]
_BLENDER = [
    "```python\n" + _BPY_SCENE + "```",
    "DONE",
]


@register_adapter("mock")
class MockAdapter(BaseAdapter):
    default_api_key_env = None

    def build_request(self, system: str, messages: list[Message]) -> dict[str, Any]:
        return {"system": system, "messages": messages}

    def request_params_for_log(self) -> dict[str, Any]:
        return {"api": "mock", "model": self.model_name}

    requests: list = []          # (system, messages, metadata) of every call

    async def generate(self, system, messages, metadata=None) -> ModelResponse:  # type: ignore[override]
        MockAdapter.requests.append((system, messages, dict(metadata or {})))
        del MockAdapter.requests[:-200]
        harness = (metadata or {}).get("harness", "canvas2d")
        script = (_PAINT if harness.startswith("paintover") else _BLENDER if harness.startswith("blender")
                  else _CANVAS)
        turn = sum(m.role == "assistant" for m in messages)
        if (self.spec.extra_params or {}).get("fail_always"):
            raise ModelAPIError("mock failure", retryable=False, status=400)
        await asyncio.sleep(float((self.spec.extra_params or {}).get("delay_s", 0.01)))
        text = script[min(turn, len(script) - 1)]
        n_in = len(system) // 4 + sum(len(m.text()) // 4 + 300 * m.n_images() for m in messages)
        usage = Usage(input_tokens=n_in, cached_input_tokens=n_in // 2 if turn else 0,
                      output_tokens=len(text) // 4 + 50, reasoning_tokens=50)
        return ModelResponse(text=text, usage=usage, cost=compute_cost(usage, self.spec.prices),
                             latency_s=0.01, stop_reason="end_turn", response_id=f"mock-{turn}",
                             model_served=self.model_name)

    async def _request(self, body):  # pragma: no cover - generate is overridden
        raise NotImplementedError

    def classify_error(self, exc):
        return ModelAPIError(str(exc), retryable=False)
