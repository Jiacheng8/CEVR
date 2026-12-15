"""Independent realism judge for living subjects (harness option `judge`, used by the `creature_judge` variant).

After every render an independent VLM (a different model from the drawing model) sees ONLY the caption, the
developed photo and the enlarged render of the animal (renderers/paintover zoom view). It never sees the source
photograph or any feature derived from it. It returns a realism score (1-10) and the 3 things that most give the
animal away as not real, each with a concrete fix; the fixes are sent to the drawing model after the image.
The final image is the turn with the highest score (ties: the later turn), not necessarily the last turn.
"""
from __future__ import annotations

import io
import json
import re
import time

from models.base import ImagePart, Message, TextPart, call_with_retries
from models.registry import build_adapter, load_registry

# Appended to both judge prompts: fixes the script cannot make are wasted tokens and turns (the drawer tries them,
# fails or is overridden). The runner overrides render settings and disables the compositor after the script runs.
FIX_LIMITS = """
Only suggest fixes the script can make: objects, geometry, materials, lights, the sky, the camera (position, lens,
f-stop, focus), exposure / look and capture(). The harness sets everything else after the script runs, so a fix that
needs any of the following is wasted - never suggest it: importing or downloading models, scans, textures, HDRIs,
photos or any other external file (the sandbox has no network and no files besides the script); changing the render
resolution, aspect ratio, sample count, denoising, light bounces or motion blur; compositor or other post-processing
nodes (the compositor is off)."""

SYSTEM = """You are a strict photo editor who knows dogs very well. You review one rendered image at a time.
You get the caption of the photograph that should be produced, the current photo, and an enlarged view of the dog in it.
The image was made with code: a Blender scene whose dog comes from dog(name, loc, heading, height, coat, coat2, pattern,
ears, fur, pose, head_turn, head_tilt, head, muzzle, build) - pose standing / sitting / lying; head = head size
(1.0 typical), muzzle = muzzle length (1.2 long, 0.8 short), build = body and leg thickness, fur = coat length in
metres - plus camera(pos, target, lens, fstop) and lights. The code can also add or reshape parts with blob() ellipsoids.

Judge only how real the dog looks as a real dog in a real photograph: anatomy and proportions (head-to-body size,
muzzle length and width, skull, eye size and placement, ears, neck, legs, paws, tail), face and expression, eyes,
nose, fur texture, length and direction, pose, how the light falls on the dog, and whether it is the dog the caption
describes (breed, colours, markings, pose, size in the frame). Ignore the rest of the scene.

Reply with JSON only:
{"realism": <1-10, 10 = indistinguishable from a real dog in a photo>,
 "problems": [{"issue": "...", "fix": "..."}, {"issue": "...", "fix": "..."}, {"issue": "...", "fix": "..."}]}
The 3 problems are the ones that most give the dog away as not real, worst first. Every fix must be concrete and
actionable in the code: dog() argument values, camera or light changes, or added / reshaped blob() parts with sizes.""" + FIX_LIMITS


SYSTEM_SCENE = """You are a strict photo editor. You review one rendered image at a time: it should be a real photograph of what
the caption describes. It was made with code: a Blender scene script (helpers such as mat(kind, wear=...), sky(), ground(),
lawn(), tree(), scatter(), street(), room(), terrain(), forest(), studio(), car(), camera(pos, target, lens, fstop),
capture(), lights), rendered with path tracing and developed like a camera. You get the caption, the scene script and
the photo.

Judge the whole frame: what gives it away as a 3D render / CGI rather than a photograph taken by a person - surfaces
too clean, new or uniform; missing wear, dirt, clutter and incidental objects; flat, uniform or implausible light;
a painted-looking or too-perfect sky; plastic-looking materials; perfect alignment, symmetry or repetition; empty
areas; missing depth and atmosphere; a camera position, lens or framing no photographer would use; wrong scale - and
whether it shows what the caption says (viewpoint, framing, objects, colours, light).

Reply with JSON only:
{"realism": <1-10, 10 = indistinguishable from a real photograph>,
 "problems": [{"issue": "...", "fix": "..."}, {"issue": "...", "fix": "..."}, {"issue": "...", "fix": "..."}]}
The 3 problems are the ones that most give the image away, worst first. Every fix must be concrete against the script:
name the call or line and give the new values or the code to add.""" + FIX_LIMITS

# Ablation `paintover_judge_noparts` (judge option no_scene_kit): the scene kit is not loaded, so the judge's helper
# list must not name it either (a fix calling street() etc. would only raise a NameError). Nothing else changes.
SCENE_KIT_NAMES = " street(), room(), terrain(), forest(), studio(), car(),"
assert SCENE_KIT_NAMES in SYSTEM_SCENE
SYSTEM_SCENE_NO_KIT = SYSTEM_SCENE.replace(SCENE_KIT_NAMES, "")

# Ablation `canvas2d_judge` (judge mode "canvas"): SYSTEM_SCENE with the minimal changes needed to review a Canvas 2D
# picture - how it was made (a JavaScript Canvas 2D program instead of a Blender scene script), "drawing / illustration"
# next to "3D render / CGI", "program" for "script", and the fix limits of the canvas sandbox. The criteria, the JSON
# format and the 3-problem / concrete-fix rule are unchanged.
FIX_LIMITS_CANVAS = """
Only suggest fixes the program can make by drawing on the canvas with the Canvas 2D API (shapes, gradients, patterns,
transforms, compositing, filters, pixel operations with getImageData / putImageData, painting over earlier strokes).
A fix that needs any of the following is wasted - never suggest it: loading images, photos, textures, fonts or any other
external file (the sandbox has no network and no files besides the program); changing the canvas size; other
libraries, WebGL or 3D engines."""

SYSTEM_CANVAS = """You are a strict photo editor. You review one image at a time: it should be a real photograph of what
the caption describes. It was made with code: a JavaScript program that draws on an HTML Canvas 2D (paths, gradients,
transforms, compositing, filters, pixel operations); every turn paints on top of the previous result. You get the
caption, the drawing program and the photo.

Judge the whole frame: what gives it away as a drawing, illustration, 3D render or CGI rather than a photograph taken
by a person - surfaces too clean, new or uniform; missing wear, dirt, clutter and incidental objects; flat, uniform or
implausible light; a painted-looking or too-perfect sky; plastic-looking materials; perfect alignment, symmetry or
repetition; empty areas; missing depth and atmosphere; a camera position, lens or framing no photographer would use;
wrong scale - and whether it shows what the caption says (viewpoint, framing, objects, colours, light).

Reply with JSON only:
{"realism": <1-10, 10 = indistinguishable from a real photograph>,
 "problems": [{"issue": "...", "fix": "..."}, {"issue": "...", "fix": "..."}, {"issue": "...", "fix": "..."}]}
The 3 problems are the ones that most give the image away, worst first. Every fix must be concrete against the program:
name the block or line and give the new values or the code to add.""" + FIX_LIMITS_CANVAS

SYSTEM_V2_EXTRA = """
You also get the current scene code (the dog may come from dog() or from the script's own blobs, meshes and hair), and your own reviews of the earlier
turns of this photo. First check whether your previous fixes were applied and whether they helped; do not repeat a fix
that was applied and did not help, propose a different one. Score consistently with your earlier scores (the same
dog gets the same score). Besides the dog itself, judge whether it belongs in the photo: light direction and colour on
the dog matching the scene, its size against the objects around it, a contact shadow where it touches the ground.
Write every fix against the current code: name the argument or line and give its new value (e.g. "dog(...): muzzle
1.0 -> 1.25", "camera pos (0, -1.2, 0.4) -> (0.3, -0.9, 0.35)", "add blob part ... at ... radius ...")."""

_CODE_LINE = re.compile(r"^\s*(?:\w+\s*=\s*)?(?:dog|camera|sky|world|area_light|point_light|spot_light|flash|capture|blob)\(", re.M)


def scene_excerpt(script: str, max_chars: int = 2500) -> str:
    """The statements of a scene script that make the dog, its extra parts, the camera and the light."""
    if not script:
        return "(no scene code yet)"
    out, lines = [], script.splitlines()
    i = 0
    while i < len(lines):
        if _CODE_LINE.match(lines[i]):
            j, depth = i, lines[i].count("(") - lines[i].count(")")
            while depth > 0 and j + 1 < len(lines):
                j += 1
                depth += lines[j].count("(") - lines[j].count(")")
            out.append("\n".join(lines[i:j + 1]))
            i = j + 1
        else:
            i += 1
    return "\n".join(out)[:max_chars] or "(no dog / camera / light calls found)"


def _extract(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON object")
    d = json.loads(m.group(0))
    r = float(d["realism"])
    probs = [p for p in d.get("problems", []) if isinstance(p, dict) and p.get("issue")]
    if not 1 <= r <= 10 or not probs:
        raise ValueError("bad realism or problems")
    return {"realism": r, "problems": [{"issue": str(p["issue"])[:300], "fix": str(p.get("fix", ""))[:400]}
                                       for p in probs[:3]]}


class JudgeJob:
    """Per-job plugin (core/job.py interface: prepare, initial_user_text, after_render, on_done, summary)."""

    def __init__(self, cfg: dict, harness_cfg: dict, image, provider_sems: dict, budget, adapter):
        self.cfg, self.image, self.budget, self.adapter = cfg, image, budget, adapter
        self.version = int((harness_cfg.get("judge") or {}).get("version", 1))
        self.mode = str((harness_cfg.get("judge") or {}).get("mode", "dog"))
        self.no_scene_kit = bool((harness_cfg.get("judge") or {}).get("no_scene_kit", False))
        self.history: list = []         # v2: (turn, realism, problems) of the earlier reviews
        self.sem = provider_sems[adapter.spec.provider]
        self.plan = None
        self.session = None
        self.scores: list = []          # (turn, realism)
        self.best = None                # (realism, turn, png, raw_png)
        self.cost = 0.0
        self.time = 0.0
        self.failures = 0

    def bind_session(self, session) -> None:
        self.session = session

    def prepare(self) -> str | None:
        return None

    def initial_user_text(self, base_text: str, common: dict) -> str:
        return base_text

    async def after_render(self, developed_png: bytes, turn: int) -> tuple[str | None, dict]:
        s = self.session
        zoom = s._zoom_view() if (s is not None and getattr(s, "zoom_png", None) and getattr(s, "zoom_info", None)
                                  and "box" in (s.zoom_info or {})) else None
        head = f"Caption: {self.image.caption.strip()}\n\n"
        if self.mode == "scene":
            code = getattr(s, "scene_script", "") or ""
            code = code if len(code) <= 8000 else scene_excerpt(code)
            head += "Scene script:\n```python\n" + (code or "(no scene code yet)") + "\n```\n\n"
            zoom = None
        elif self.mode == "canvas":     # the accumulated Canvas 2D program (the most recent 8000 characters)
            src = s.final_source() if s is not None and hasattr(s, "final_source") else None
            code = src[1] if src else ""
            if len(code) > 8000:
                code = "// ... (earlier blocks omitted)\n" + code[-8000:]
            head += "Drawing program:\n```javascript\n" + (code or "// (nothing drawn yet)") + "\n```\n\n"
            zoom = None
        if self.version >= 2:
            code = getattr(s, "scene_script", "") or ""
            code = code if len(code) <= 8000 else scene_excerpt(code) + "\n# (full script too long; the dog / camera / light calls above)"
            head += "Current scene code:\n```python\n" + (code or "(no scene code yet)") + "\n```\n\n"
            if self.history:
                head += "Your earlier reviews of this photo:\n" + "\n".join(
                    f"turn {t}: realism {r:.0f}/10; " + " | ".join(f"{p['issue']} -> {p['fix']}" for p in ps)
                    for t, r, ps in self.history) + "\n\n"
        parts = [TextPart(head + f"Turn {turn}. The current photo" + (" (left) and the dog enlarged (right):" if zoom else ":")),
                 ImagePart(zoom or developed_png)]
        if self.mode == "scene":
            system = SYSTEM_SCENE_NO_KIT if self.no_scene_kit else SYSTEM_SCENE
        elif self.mode == "canvas":
            system = SYSTEM_CANVAS
        else:
            system = SYSTEM + (SYSTEM_V2_EXTRA if self.version >= 2 else "")
        msgs = [Message("user", parts)]
        t0 = time.perf_counter()
        log: dict = {"judge": {"model": self.adapter.spec.key}}
        for k in range(2):
            call = await call_with_retries(self.adapter, system, msgs, self.sem, self.cfg["run"].get("retry", {}),
                                           metadata={"role": "judge", "turn": turn, "image_id": self.image.image_id})
            if call.response is None:
                log["judge"]["error"] = str(call.error)[:300]
                break
            r = call.response
            self.cost += r.cost.total_usd
            self.budget.add(r.cost.total_usd)
            log["judge"].setdefault("raw", []).append(r.text[:3000])
            try:
                v = _extract(r.text)
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                log["judge"]["error"] = f"malformed reply: {e}"
                msgs = msgs + [Message("assistant", [TextPart(r.text or "(empty)")]),
                               Message("user", [TextPart("Reply with the JSON object only.")])]
                continue
            self.time += time.perf_counter() - t0
            self.scores.append((turn, v["realism"]))
            self.history.append((turn, v["realism"], v["problems"]))
            log["judge"].update(v)
            log["judge"]["cost_usd"] = round(self.cost, 6)
            raw = s.current_raw_png() if s is not None and hasattr(s, "current_raw_png") else None
            if self.best is None or v["realism"] >= self.best[0]:
                self.best = (v["realism"], turn, developed_png, raw)
            what = "the dog" if self.mode == "dog" else "the photo"
            fb = (f"Independent photo editor on {what} (realism {v['realism']:.0f}/10). Fix these first:\n"
                  + "\n".join(f"{i + 1}. {p['issue']} -> {p['fix']}" for i, p in enumerate(v["problems"])))
            return fb, log
        self.failures += 1
        self.time += time.perf_counter() - t0
        return None, log

    def on_done(self, turn: int, max_turns: int) -> str | None:
        return None

    def final_override(self):
        """(png, raw_png, turn) of the best-scored turn, or None."""
        if self.best is None:
            return None
        return self.best[2], self.best[3], self.best[1]

    def summary(self) -> dict:
        return {"judge_model": self.adapter.spec.key, "realism_per_turn": self.scores,
                "best_turn": self.best[1] if self.best else None, "best_realism": self.best[0] if self.best else None,
                "reviewer_cost_usd": round(self.cost, 6), "reviewer_time_s": round(self.time, 3),
                "done_rejections": 0, "final_pass_rate": None, "judge_failures": self.failures}


def make_judge_adapter(cfg: dict, key: str):
    reg = load_registry(cfg)
    if key not in reg:
        raise KeyError(f"judge model {key!r} is not in the model registry")
    spec = reg[key]
    spec.max_output_tokens = 4000
    return build_adapter(spec, cfg)


RANK_SYSTEM = """You are a strict photo editor who knows dogs very well. You compare candidate renders of the same
photograph and pick the one whose dog looks most like a real dog in a real photo. Every candidate image shows the photo
(left) and the dog enlarged (right). Candidates A, B, C are new variants made from the same script (VARIANTS[0], [1],
[2]); BEST, if present, is the best photo so far. Judge only the dog and how it sits in the photo: anatomy and
proportions (head-to-body size, muzzle length and width, skull, eyes, ears, legs, paws, tail), face, fur, pose, the
light on it, and whether it is the dog the caption describes. Compare the candidates with each other; do not reward
small differences in the rest of the scene.

Reply with JSON only:
{"ranking": ["<best label>", "...", "<worst label>"],
 "realism": <1-10 for the winner, 10 = indistinguishable from a real dog in a photo>,
 "problems": [{"issue": "...", "fix": "..."}, {"issue": "...", "fix": "..."}, {"issue": "...", "fix": "..."}]}
The problems are the 3 things that most give the WINNER's dog away as not real, worst first; every fix must be concrete
against the script (dog() argument values, VARIANTS values to try next, camera or light, blob parts with sizes)."""


async def rank_candidates(adapter, sem, retry_cfg: dict, caption: str, code: str, cands: list, turn: int):
    """cands = [(label, png)]. Returns (verdict | None, cost_usd, log)."""
    code = code if len(code) <= 8000 else scene_excerpt(code)
    parts = [TextPart(f"Caption: {caption.strip()}\n\nScript of the new variants:\n```python\n{code}\n```\n")]
    for lab, png in cands:
        parts += [TextPart(f"Candidate {lab}:"), ImagePart(png)]
    msgs = [Message("user", parts)]
    labels = [l for l, _ in cands]
    cost, log = 0.0, {"labels": labels, "turn": turn}
    for k in range(2):
        call = await call_with_retries(adapter, RANK_SYSTEM, msgs, sem, retry_cfg, metadata={"role": "judge_rank", "turn": turn})
        if call.response is None:
            log["error"] = str(call.error)[:300]
            return None, cost, log
        r = call.response
        cost += r.cost.total_usd
        log.setdefault("raw", []).append(r.text[:3000])
        try:
            m = re.search(r"\{.*\}", r.text or "", re.S)
            d = json.loads(m.group(0))
            rank = [str(x).strip().upper() for x in d["ranking"]]
            rank = [x for x in rank if x in labels] + [x for x in labels if x not in rank]
            probs = [p for p in d.get("problems", []) if isinstance(p, dict) and p.get("issue")][:3]
            v = {"ranking": rank, "realism": float(d.get("realism", 0)),
                 "problems": [{"issue": str(p["issue"])[:300], "fix": str(p.get("fix", ""))[:400]} for p in probs]}
            log.update(v)
            return v, cost, log
        except (AttributeError, KeyError, TypeError, ValueError, json.JSONDecodeError) as e:
            log["error"] = f"malformed reply: {e}"
            msgs = msgs + [Message("assistant", [TextPart(r.text or "(empty)")]),
                           Message("user", [TextPart("Reply with the JSON object only.")])]
    return None, cost, log
