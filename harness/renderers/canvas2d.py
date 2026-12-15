"""Python side of the Canvas2D renderer: spawns renderers/canvas/render.js per render.

Each render is a fresh Node process that replays the accepted history and then runs the
new code blocks (see render.js for the sandbox). Node runs with:
  --experimental-permission --allow-addons --allow-fs-read=<renderer dir> --allow-fs-read=<font dirs>
      -> no fs writes, no child processes, no workers, fs reads only where needed
  --disallow-code-generation-from-strings   -> eval/new Function dead in every realm
  --max-old-space-size=<MB>
and a scrubbed environment (PATH only; no API keys).
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from pathlib import Path

from core.config import resolve_path
from core.images import blank_png, flatten_png

from .base import BlockResult, Renderer, RendererSession, StepResult, register_renderer


class CanvasRenderError(RuntimeError):
    pass


@register_renderer("canvas2d")
class Canvas2DRenderer(Renderer):
    def __init__(self, renderer_cfg, canvas_cfg, seed):
        super().__init__(renderer_cfg, canvas_cfg, seed)
        self.script = resolve_path(self.cfg.get("script", "renderers/canvas/render.js"))
        self.timeout_ms = int(self.cfg.get("timeout_ms", 10000))
        self.max_log_chars = int(self.cfg.get("max_log_chars", 4000))
        self.process_slack_s = float(self.cfg.get("process_slack_s", 120))
        self.render_retries = int(self.cfg.get("render_retries", 1))
        self._sem = asyncio.Semaphore(int(self.cfg.get("max_parallel", 4)))

    def readable_dirs(self) -> list[Path]:
        return [self.script.parent]

    def node_command(self) -> list[str]:
        cmd = [self.cfg.get("node_bin", "node"), "--experimental-permission", "--allow-addons"]
        cmd += [f"--allow-fs-read={d}" for d in self.readable_dirs()]
        for d in self.cfg.get("font_dirs", []) or []:
            if Path(d).exists():
                cmd.append(f"--allow-fs-read={d}")
        cmd += ["--disallow-code-generation-from-strings", "--no-warnings",
                f"--max-old-space-size={int(self.cfg.get('node_max_old_space_mb', 1024))}", str(self.script)]
        return cmd

    @staticmethod
    def _scrubbed_env() -> dict[str, str]:
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        for k in ("LANG", "LC_ALL", "FONTCONFIG_PATH", "FONTCONFIG_FILE"):
            if k in os.environ:
                env[k] = os.environ[k]
        return env

    async def render(self, history: list[str], segments: list[str], filename_prefix: str = "turn",
                     extra: dict | None = None) -> dict:
        req = {"width": self.width, "height": self.height, "background": self.background, "seed": self.seed,
               "timeout_ms": self.timeout_ms, "max_log_chars": self.max_log_chars, "history": history,
               "segments": segments, "filename_prefix": filename_prefix}
        if extra:  # used by subclasses (photo harness); the baseline request is unchanged
            req.update(extra)
        # Hard wall-clock backstop for a hung process: every segment already has its own vm
        # timeout; the slack covers Node start-up, which can take tens of seconds on a loaded host.
        wall = (self.timeout_ms / 1000.0) * (len(history) + 2 * len(segments) + 1) + self.process_slack_s
        res = await self.run_node(req, wall)
        res["png"] = base64.b64decode(res.pop("png_base64"))
        return res

    async def run_node(self, req: dict, wall: float) -> dict:
        """Run the Node renderer script once with `req` on stdin; return the parsed JSON reply."""
        async with self._sem:
            proc = await asyncio.create_subprocess_exec(
                *self.node_command(), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, env=self._scrubbed_env(), cwd=str(self.script.parent))
            try:
                out, err = await asyncio.wait_for(proc.communicate(json.dumps(req).encode()), timeout=wall)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                raise CanvasRenderError(f"renderer process exceeded {wall:.0f}s and was killed")
        if proc.returncode != 0 and not out:
            raise CanvasRenderError(f"renderer exited with {proc.returncode}: {err.decode(errors='replace')[-2000:]}")
        try:
            res = json.loads(out.decode())
        except json.JSONDecodeError as e:
            raise CanvasRenderError(f"bad renderer output: {e}; stderr: {err.decode(errors='replace')[-2000:]}")
        if not res.get("ok"):
            raise CanvasRenderError(f"renderer fatal error: {res.get('fatal_error')}")
        return res

    def new_session(self) -> "Canvas2DSession":
        return Canvas2DSession(self)


class Canvas2DSession(RendererSession):
    """Persistent canvas through replay of every accepted code block."""

    def __init__(self, renderer: Canvas2DRenderer):
        self.r = renderer
        self.history: list[str] = []
        self.history_turns: list[int] = []
        self._png = blank_png((renderer.width, renderer.height), renderer.background)

    async def step(self, code_blocks: list[str], turn: int) -> StepResult:
        t0 = time.perf_counter()
        notes = []
        for attempt in range(self.r.render_retries + 1):
            try:
                res = await self.r.render(self.history, code_blocks, filename_prefix=f"turn{turn}")
                break
            except CanvasRenderError as e:  # infrastructure failure (killed / crashed process): retry
                if attempt == self.r.render_retries:
                    raise
                notes.append(f"renderer attempt {attempt + 1} failed and was retried: {e}")
        dt = time.perf_counter() - t0
        blocks = [BlockResult(index=b["index"], status=b["status"], error=b.get("error"),
                              logs=b.get("logs") or "", elapsed_ms=b.get("elapsed_ms", 0.0)) for b in res["results"]]
        for b, code in zip(blocks, code_blocks):
            if b.status == "ok":
                self.history.append(code)
                self.history_turns.append(turn)
        if res.get("history_errors"):
            notes.append(f"WARNING: history replay raised errors (non-deterministic code?): {res['history_errors']}")
        self._png = flatten_png(res["png"], (self.r.width, self.r.height), self.r.background)
        return StepResult(png=self._png, blocks=blocks, render_time_s=dt, notes=notes)

    def current_png(self) -> bytes:
        return self._png

    def export_state(self) -> dict:
        return {"accepted_blocks": len(self.history), "accepted_block_turns": self.history_turns}

    def final_source(self):
        if not self.history:
            return None
        parts = [f"// ---- block {i + 1} (turn {t}) ----\n{c}" for i, (c, t) in
                 enumerate(zip(self.history, self.history_turns))]
        return "program.js", "\n\n".join(parts) + "\n"

    def format_report(self, result: StepResult) -> str:
        lines = []
        n = len(result.blocks)
        for b in result.blocks:
            tag = f"Code block {b.index + 1}/{n}"
            if b.status == "ok":
                lines.append(f"{tag}: executed successfully ({b.elapsed_ms:.0f} ms).")
            elif b.status == "error":
                lines.append(f"{tag}: ERROR - this block was rolled back and has no effect on the canvas.\n{b.error}")
            elif b.status == "skipped":
                lines.append(f"{tag}: skipped because an earlier block in this reply failed.")
            if b.logs:
                lines.append(f"console output of block {b.index + 1}:\n{b.logs}")
        return "\n".join(lines)
