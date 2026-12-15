"""One drawing job = one (harness, model, image): the multi-turn draw-render-feedback loop.

Writes outputs/<harness>/<model_key>/<image_id>/{turn_<k>.png, final.png, log.json,
program.js | final.svg}. log.json is rewritten after every turn (status "running"),
and the final write sets status "complete" or "error".
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from models.base import BaseAdapter, call_with_retries

from .conversation import TurnRecord, build_messages
from .images import resize_png
from .parsing import parse_reply

log = logging.getLogger(__name__)

COMPLETE_END_REASONS = {"DONE", "max_turns", "stopped"}


def fill(template: str, **kw) -> str:
    """str.format-like substitution that leaves other braces (e.g. in captions) alone."""
    out = template
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def job_dir(outputs: Path, harness: str, model_key: str, image_id: str) -> Path:
    return outputs / harness / model_key / image_id


def read_log(d: Path) -> dict | None:
    p = d / "log.json"
    if not p.exists():
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def is_complete(d: Path) -> bool:
    lg = read_log(d)
    return bool(lg and lg.get("status") == "complete" and (d / "final.png").exists())


@dataclass
class Budget:
    limit_usd: float | None
    spent_usd: float = 0.0
    missing_price_flags: set = field(default_factory=set)

    def add(self, usd: float) -> None:
        self.spent_usd += usd

    @property
    def exceeded(self) -> bool:
        return self.limit_usd is not None and self.spent_usd >= self.limit_usd


@dataclass
class JobContext:
    cfg: dict
    harness: str
    harness_cfg: dict
    system_prompt: str
    templates: dict[str, str]
    adapter: BaseAdapter
    provider_sem: asyncio.Semaphore
    renderer: object             # renderers.base.Renderer
    outputs: Path
    budget: Budget
    max_turns: int
    plugin_factory: object = None   # optional: image -> per-job plugin (PVD harness); None for the other harnesses
    caption_version: str = "v1"


async def run_job(ctx: JobContext, image) -> dict:
    cfg, spec = ctx.cfg, ctx.adapter.spec
    run_cfg = cfg["run"]
    W, H = int(cfg["canvas"]["width"]), int(cfg["canvas"]["height"])
    # multi-language harnesses (paintover: Blender python + Canvas javascript) may name both in the prompts
    code_lang = ctx.harness_cfg.get("code_lang_label") or ctx.harness_cfg["code_languages"][0]
    langs = ctx.harness_cfg["code_languages"]
    out = job_dir(ctx.outputs, ctx.harness, spec.key, image.image_id)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("turn_*.png"):  # a restarted (previously failed) job starts clean
        old.unlink()

    session = ctx.renderer.new_session()
    if hasattr(session, "set_caption"):          # paintover variants judge (renderers/paintover) needs the caption
        session.set_caption(image.caption)
    common = dict(width=W, height=H, max_turns=ctx.max_turns, code_lang=code_lang)
    records = [TurnRecord(user_text=fill(ctx.templates["user_initial"], caption=image.caption, **common))]
    plugin = ctx.plugin_factory(image) if ctx.plugin_factory else None
    plugin_error = None
    if plugin is not None:
        plugin_error = plugin.prepare()
        if plugin_error is None:
            records[0].user_text = plugin.initial_user_text(records[0].user_text, common)
            if hasattr(session, "attach_job"):
                session.attach_job(image, plugin.plan)
            if hasattr(plugin, "bind_session"):     # realism judge (core/judge.py) reads the session's zoom view
                plugin.bind_session(session)
    logd: dict = {
        "status": "running",
        "meta": {
            "harness": ctx.harness, "model_key": spec.key, "provider": spec.provider, "adapter": spec.adapter,
            "model_name": spec.model_name, "reasoning_effort": spec.reasoning_effort,
            "image_id": image.image_id, "wnid": image.wnid, "folder": image.folder, "source_path": image.path,
            "caption": image.caption, "start_time": now_iso(), "end_time": None,
            "canvas": {"width": W, "height": H, "background": cfg["canvas"].get("background")},
            "max_turns": ctx.max_turns, "keep_last_images": run_cfg.get("keep_last_images", 2),
            "canvas_seed": run_cfg.get("canvas_seed"), "prices_per_1m": spec.prices,
            "cache_breakpoints": run_cfg.get("cache_breakpoints", "stable_prefix"),
            "request_params": ctx.adapter.request_params_for_log(),
            "model_concurrency": spec.max_concurrency,
        },
        "system_prompt": ctx.system_prompt,
        "initial_user_message": records[0].user_text,
        "turns": [],
        "summary": {},
    }
    if ctx.caption_version != "v1":
        logd["meta"]["caption_version"] = ctx.caption_version
    if plugin is not None:
        logd["meta"]["caption_version"] = ctx.caption_version
        logd["initial_user_message"] = records[0].user_text
    write_json_atomic(out / "log.json", logd)

    end_reason, error = None, None
    t_first_request = None
    api_wait_total = render_total = queue_total = 0.0
    nudges = 0
    keep = int(run_cfg.get("keep_last_images", 2))
    fb_size = int(run_cfg.get("feedback_image_size", W))
    removed_note = cfg["prompts"].get("removed_image_note", "[earlier render removed]")
    max_nudges = int(run_cfg.get("max_nudges", 2))

    for turn in range(1, ctx.max_turns + 1):
        if plugin_error:
            end_reason, error = "error", plugin_error
            break
        msgs = build_messages(records, keep, removed_note, run_cfg.get("cache_breakpoints", "stable_prefix"))
        if t_first_request is None:
            t_first_request = time.perf_counter()
        call = await call_with_retries(ctx.adapter, ctx.system_prompt, msgs, ctx.provider_sem,
                                       run_cfg.get("retry", {}), metadata={"harness": ctx.harness})
        api_wait_total += call.api_time_s + call.backoff_s
        queue_total += call.queue_wait_s
        tlog: dict = {"turn": turn, "request": {"n_messages": len(msgs), "n_images": sum(m.n_images() for m in msgs)},
                      "attempts": call.attempts, "queue_wait_s": round(call.queue_wait_s, 3),
                      "backoff_s": round(call.backoff_s, 3)}
        if call.response is None:
            tlog["api_error"] = call.error
            logd["turns"].append(tlog)
            end_reason, error = "error", f"API call failed on turn {turn}: {call.error}"
            break
        resp = call.response
        ctx.budget.add(resp.cost.total_usd)
        if resp.cost.missing_prices:
            ctx.budget.missing_price_flags.update(f"{spec.key}:{k}" for k in resp.cost.missing_prices)
        records[-1].assistant_text = resp.text
        parsed = parse_reply(resp.text, langs)
        tlog.update({
            "response_text": resp.text, "stop_reason": resp.stop_reason, "response_id": resp.response_id,
            "model_served": resp.model_served, "usage": resp.usage.to_dict(), "cost_usd": round(resp.cost.total_usd, 6),
            "cost_components_usd": {k: round(v, 6) for k, v in resp.cost.components_usd.items()},
            "missing_prices": resp.cost.missing_prices, "api_latency_s": round(resp.latency_s, 3),
            "parsed": {"n_code_blocks": len(parsed.blocks), "ignored_languages": parsed.ignored_languages,
                       "truncated_block": parsed.truncated_block, "done": parsed.is_done},
            "code_blocks": parsed.blocks,
        })
        if resp.extra:
            tlog["response_extra"] = resp.extra
        turn_png = out / f"turn_{turn}.png"

        if resp.stop_reason == "refusal":
            tlog["render"] = None
            turn_png.write_bytes(session.current_png())
            tlog["png"] = str(turn_png.relative_to(ctx.outputs))
            logd["turns"].append(tlog)
            end_reason, error = "error", f"model refused on turn {turn}: {resp.extra.get('refusal')}"
            break

        if parsed.blocks:
            nudges = 0
            try:
                if getattr(session, "accepts_block_languages", False):   # paintover: python and javascript blocks
                    step = await session.step(parsed.blocks, turn, langs=parsed.block_langs)
                else:
                    step = await session.step(parsed.blocks, turn)
            except Exception as e:  # renderer infrastructure failure (not a model error)
                tlog["render_error"] = f"{type(e).__name__}: {e}"
                logd["turns"].append(tlog)
                end_reason, error = "error", f"renderer failure on turn {turn}: {e}"
                break
            render_total += step.render_time_s
            report = session.format_report(step)
            extra = []
            if parsed.ignored_languages:
                extra.append(f"Ignored code blocks with language(s) {parsed.ignored_languages}; use ```{code_lang}.")
            if parsed.truncated_block:
                extra.append("Your reply ended inside an unclosed code block (output limit?); that block was not run.")
            if extra:
                report = report + "\n" + "\n".join(extra)
            turn_png.write_bytes(step.png)
            tlog.update({"render": step.to_log(), "render_time_s": round(step.render_time_s, 4),
                         "errors": step.errors, "feedback_report": report})
            # photo-harness extras (absent for the baselines, whose logs stay unchanged)
            if step.raw_png is not None:
                (out / f"turn_{turn}_raw.png").write_bytes(step.raw_png)
                tlog["raw_png"] = str((out / f"turn_{turn}_raw.png").relative_to(ctx.outputs))
            if step.lib_calls is not None:
                tlog["lib_calls"] = step.lib_calls
            if step.feedback_text:
                tlog["photo_feedback"] = step.feedback_text
            if step.extra_log:
                tlog.update(step.extra_log)
            for name, data in (step.artifacts or {}).items():
                (out / f"turn_{turn}_{name}").write_bytes(data)
                tlog.setdefault("artifacts", []).append(f"turn_{turn}_{name}")
            after = step.feedback_text
            if plugin is not None:   # PVD: reviewer verdict on the developed image, sent after the image
                review_fb, review_log = await plugin.after_render(step.png, turn)
                tlog.update(review_log)
                if review_fb:
                    after = (after + "\n" if after else "") + review_fb
                    tlog["review_feedback"] = review_fb
            if turn < ctx.max_turns:
                records.append(TurnRecord(
                    user_text=fill(ctx.templates["user_feedback"], turn=turn, report=report, **common),
                    user_image=(resize_png(step.feedback_png, 2 * fb_size + 8) if step.feedback_png
                                else resize_png(step.png, fb_size)), image_turn=turn,
                    user_text_after=after))
        else:
            turn_png.write_bytes(session.current_png())  # canvas unchanged this turn
            if hasattr(session, "current_raw_png"):
                (out / f"turn_{turn}_raw.png").write_bytes(session.current_raw_png())
            if parsed.is_done:
                rejection = plugin.on_done(turn, ctx.max_turns) if plugin is not None else None
                if rejection is None:
                    tlog["png"] = str(turn_png.relative_to(ctx.outputs))
                    logd["turns"].append(tlog)
                    end_reason = "DONE"
                    break
                tlog["done_rejected"] = rejection         # DONE gate: checklist items still fail
                tlog["png"] = str(turn_png.relative_to(ctx.outputs))
                logd["turns"].append(tlog)
                records.append(TurnRecord(user_text=rejection))
                write_json_atomic(out / "log.json", logd)
                continue
            nudges += 1
            detail = ""
            if parsed.ignored_languages:
                detail = f"(Code blocks in {parsed.ignored_languages} are not executed.) "
            elif parsed.truncated_block:
                detail = "(Your reply ended inside an unclosed code block, probably the output limit.) "
            elif parsed.has_done:
                detail = "(DONE must be sent without any code block.) "
            tlog["nudge"] = nudges
            if nudges > max_nudges:
                tlog["png"] = str(turn_png.relative_to(ctx.outputs))
                logd["turns"].append(tlog)
                end_reason = "stopped"
                break
            if turn < ctx.max_turns:
                records.append(TurnRecord(user_text=fill(ctx.templates["user_nudge"], turn=turn,
                                                         detail=detail, **common)))
        tlog["png"] = str(turn_png.relative_to(ctx.outputs))
        logd["turns"].append(tlog)
        write_json_atomic(out / "log.json", logd)
    else:
        end_reason = "max_turns"

    if end_reason is None:  # loop ended through max_turns on the last iteration's break-less path
        end_reason = "max_turns"
    override = plugin.final_override() if plugin is not None and hasattr(plugin, "final_override") else None
    if override is not None:                # judge: the best-scored turn is the final image (the last one is kept too)
        (out / "final_last.png").write_bytes(session.current_png())
        (out / "final.png").write_bytes(override[0])
        if override[1] is not None:
            (out / "final_raw.png").write_bytes(override[1])
        logd["meta"]["final_turn"] = override[2]
    else:
        (out / "final.png").write_bytes(session.current_png())
        if hasattr(session, "current_raw_png"):
            (out / "final_raw.png").write_bytes(session.current_raw_png())
    if hasattr(session, "final_artifacts"):
        for name, data in session.final_artifacts().items():
            (out / f"final_{name}").write_bytes(data)
    src = session.final_source()
    if src:
        (out / src[0]).write_text(src[1], encoding="utf-8")
    wall = (time.perf_counter() - t_first_request) if t_first_request else 0.0
    turns = logd["turns"]
    usage_tot = {k: sum((t.get("usage") or {}).get(k) or 0 for t in turns)
                 for k in ("input_tokens", "uncached_input_tokens", "cached_input_tokens", "cache_write_tokens",
                           "output_tokens", "reasoning_tokens")}
    missing = sorted({m for t in turns for m in t.get("missing_prices", [])})
    logd["meta"]["end_time"] = now_iso()
    logd["renderer_state"] = session.export_state()
    logd["summary"] = {
        "n_turns": len(turns),
        "end_reason": end_reason,
        "error": error,
        "total_cost_usd": round(sum(t.get("cost_usd") or 0 for t in turns), 6),
        "missing_prices": missing,
        "cost_note": ("price missing for: " + ", ".join(missing) + " (those terms counted as $0)") if missing else None,
        "wall_time_s": round(wall, 3),              # first request -> end
        "api_wait_s": round(api_wait_total, 3),      # inside HTTP attempts + retry backoff
        "render_time_s": round(render_total, 3),
        "queue_wait_s": round(queue_total, 3),       # waiting for the provider concurrency slot
        "api_latency_per_turn_s": [t.get("api_latency_s") for t in turns],
        "n_render_errors": sum(len(t.get("errors") or []) for t in turns),
        "n_retries": sum(max(0, len(t.get("attempts", [])) - 1) for t in turns),
        "usage_total": usage_tot,
        "final_png": str((out / "final.png").relative_to(ctx.outputs)),
        "final_source": src[0] if src else None,
    }
    lib_tot: dict = {}
    for t in turns:
        for k, v in (t.get("lib_calls") or {}).items():
            lib_tot[k] = lib_tot.get(k, 0) + v
    if any("lib_calls" in t for t in turns):
        logd["summary"]["lib_calls_total"] = lib_tot
    if plugin is not None:
        ps = plugin.summary()
        logd["pvd"] = ps
        drawer = logd["summary"]["total_cost_usd"]
        logd["summary"].update({"drawer_cost_usd": drawer, "reviewer_cost_usd": ps["reviewer_cost_usd"],
                                "total_cost_with_reviewer_usd": round(drawer + ps["reviewer_cost_usd"], 6),
                                "done_rejections": ps["done_rejections"], "final_pass_rate": ps["final_pass_rate"],
                                "reviewer_time_s": ps["reviewer_time_s"]})
    logd["status"] = "complete" if end_reason in COMPLETE_END_REASONS else "error"
    write_json_atomic(out / "log.json", logd)
    return logd
