"""Renderer interface + registry.

A harness pairs a system prompt with a renderer. A renderer creates one
`RendererSession` per drawing job; `session.step(code_blocks, turn)` executes the
code extracted from one model reply and returns the new canvas and a report.
New drawing tools (e.g. extra Canvas2D helpers) = a new renderer class registered
under a new name, referenced from `harnesses.<name>.renderer` in config.yaml.
"""
from __future__ import annotations

import abc
from dataclasses import asdict, dataclass, field

_RENDERERS: dict[str, type["Renderer"]] = {}


def register_renderer(name: str):
    def deco(cls):
        cls.renderer_name = name
        _RENDERERS[name] = cls
        return cls
    return deco


def get_renderer_class(name: str) -> type["Renderer"]:
    # import built-ins so they register themselves
    from . import canvas2d  # noqa: F401
    from .paintover import renderer as _paintover  # noqa: F401
    if name not in _RENDERERS:
        raise KeyError(f"unknown renderer {name!r}; known: {sorted(_RENDERERS)}")
    return _RENDERERS[name]


@dataclass
class BlockResult:
    index: int
    status: str                  # ok | error | skipped | rejected | ignored
    error: str | None = None
    logs: str = ""
    elapsed_ms: float = 0.0


@dataclass
class StepResult:
    png: bytes                   # canvas after this step (RGB, canvas size); for the photo harness: the photo
    blocks: list[BlockResult] = field(default_factory=list)
    render_time_s: float = 0.0
    notes: list[str] = field(default_factory=list)
    # Optional extras (None/empty for the canvas2d and svg baselines, so their logs are unchanged):
    raw_png: bytes | None = None          # photo harness: canvas before camera post-processing
    lib_calls: dict | None = None         # library function -> number of calls in this step's new blocks
    feedback_text: str | None = None      # text sent to the model after the image (photo statistics)
    extra_log: dict = field(default_factory=dict)   # extra per-turn log fields
    artifacts: dict = field(default_factory=dict)   # extra files saved as turn_<k>_<name> (e.g. scene.json)
    feedback_png: bytes | None = None     # image shown to the model instead of png (e.g. photo + enlarged detail)

    @property
    def errors(self) -> list[str]:
        return [b.error for b in self.blocks if b.error]

    def to_log(self) -> dict:
        return {"blocks": [asdict(b) for b in self.blocks], "render_time_s": round(self.render_time_s, 4),
                "notes": self.notes}


class RendererSession(abc.ABC):
    @abc.abstractmethod
    async def step(self, code_blocks: list[str], turn: int) -> StepResult: ...

    @abc.abstractmethod
    def current_png(self) -> bytes: ...

    @abc.abstractmethod
    def export_state(self) -> dict:
        """Serializable state for the log (accepted code history / current document)."""

    @abc.abstractmethod
    def final_source(self) -> tuple[str, str] | None:
        """(filename, text) of the program/document that produced the final canvas."""

    @abc.abstractmethod
    def format_report(self, result: StepResult) -> str:
        """Execution report text sent back to the model."""


class Renderer(abc.ABC):
    renderer_name = ""

    def __init__(self, renderer_cfg: dict, canvas_cfg: dict, seed: int):
        self.cfg = renderer_cfg or {}
        self.width = int(canvas_cfg["width"])
        self.height = int(canvas_cfg["height"])
        self.background = canvas_cfg.get("background", "#ffffff")
        self.seed = seed

    @abc.abstractmethod
    def new_session(self) -> RendererSession: ...

    @classmethod
    def from_config(cls, cfg: dict, harness_cfg: dict, seed: int) -> "Renderer":
        """Build the renderer of a harness (subclasses may read more of the config)."""
        return cls(cfg["renderers"].get(harness_cfg["renderer"], {}), cfg["canvas"], seed)
