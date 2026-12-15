#!/usr/bin/env python3
"""Caption each image in sources.json with one fresh headless `claude -p` call.

- Prompt = prompts.md text (contents of the first ``` block if there is one) + "\n" + "Image: <abs path>".
- Claude reads the image with the Read tool; Read is the only tool it has.
- Output: captions.jsonl (one line per accepted caption), failed.jsonl (rejected after retries).
- Image paths in sources.json are relative to $IMAGENET_ROOT.
- Resumable: image_ids already in captions.jsonl are skipped.
- On a usage limit / rate limit: stops starting new calls, keeps what is saved, prints progress, exits 2.
- Images are processed in sources.json order (classes interleaved), so --n 5 covers 5 classes.
"""
import argparse
import json
import re
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import os

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT
CAPTIONS = DATA / "captions.jsonl"
FAILED = DATA / "failed.jsonl"
MAX_CONCURRENCY = 2

def image_path(r):
    p = r["path"]
    if os.path.isabs(p):
        return p
    root = os.environ["IMAGENET_ROOT"]
    std = os.path.join(root, p)
    return std if os.path.exists(std) else os.path.join(root, "train", r["folder"], os.path.basename(p))


# ---------- prompt ----------

def load_prompt():
    text = (ROOT / "prompts.md").read_text()
    m = re.search(r"```[^\n]*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()

# ---------- validation ----------

BAD_START = re.compile(r"^\s*(this image|the photo)\b", re.I)
# Mentions of the file / path / image id (plain "path" is not matched: "a dirt path" is a valid description).
FILE_MENTION = re.compile(
    r"/[\w.-]+/|\.jpe?g\b|\.png\b|ILSVRC|\bn\d{8}\b|imagenet|file ?name|file ?path|"
    r"\b(?:the|this|image|provided|given) file\b|\b(?:file|image) path\b",
    re.I,
)
# Signs that the model is talking about not being able to see / read the image.
CANNOT_READ = re.compile(
    r"\b(?:unable to|cannot|can ?not|can't|couldn't|could not|not able to)\s+(?:read|open|access|view|see|load|display)\b|"
    r"\bno image\b|\bdoes(?:n't| not) exist\b|\bnot found\b|\bpermission\b|\bI'm sorry\b|\bI apologi[sz]e\b|"
    r"^\s*I\s+(?:am|'m|can|cannot|can't|don't|do not|was|will|need)\b",
    re.I,
)


def check_caption(text):
    """Return None if acceptable, else a short reason."""
    t = (text or "").strip()
    if not t:
        return "empty"
    n = len(t.split())
    if not 40 <= n <= 130:
        return f"word_count={n}"
    if BAD_START.search(t):
        return "bad_start"
    if m := FILE_MENTION.search(t):
        return f"mentions_file:{m.group(0)!r}"
    if m := CANNOT_READ.search(t):
        return f"cannot_read:{m.group(0)!r}"
    return None

# ---------- claude call ----------

LIMIT_RE = re.compile(
    r"usage limit|rate.?limit|hit your limit|limit reached|limit will reset|resets? at|quota|"
    r"too many requests|\b429\b|out of (?:credits|extra usage)",
    re.I,
)
AUTH_RE = re.compile(r"/login|not logged in|authenticat|invalid api key|oauth token", re.I)


class StopRun(Exception):
    """Quota / rate limit / auth problem: stop the whole run cleanly."""


def build_cmd(cfg):
    c = cfg["caption"]
    return [
        "claude", "-p",
        "--model", str(c["model"]),
        "--output-format", "json",
        "--tools", "Read",               # only built-in tool available in the session
        "--allowedTools", "Read",        # pre-approved, so it runs without a prompt
        "--permission-prompts", "none",  # anything else that would ask is denied
        "--max-turns", str(c.get("max_turns", 3)),
        "--safe-mode",                   # no CLAUDE.md, hooks, plugins' skills, user MCP servers
        "--strict-mcp-config",           # no MCP servers at all
        "--disable-slash-commands",
        "--no-session-persistence",      # fresh session each call, nothing saved to resume
        "--add-dir", os.path.join(os.environ["IMAGENET_ROOT"], "train"),
    ]


def call_claude(cmd, message, timeout):
    """Run one call. Returns (text, model, info). Raises StopRun on limits/auth problems."""
    try:
        p = subprocess.run(cmd, input=message, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return None, None, "timeout"
    try:
        res = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {}
    except (json.JSONDecodeError, IndexError):
        res = {}
    text = res.get("result") if isinstance(res.get("result"), str) else ""
    is_err = bool(res.get("is_error")) or p.returncode != 0 or res.get("subtype") != "success"
    if is_err:
        blob = f"{text}\n{p.stderr}\n{res.get('api_error_status')}"
        if res.get("api_error_status") == 429 or LIMIT_RE.search(blob):
            raise StopRun(f"usage/rate limit: {(text or p.stderr).strip()[:300]}")
        if AUTH_RE.search(blob):
            raise StopRun(f"auth problem: {(text or p.stderr).strip()[:300]}")
        return None, None, f"error subtype={res.get('subtype')} rc={p.returncode} {(text or p.stderr).strip()[:200]}"
    return text.strip(), resolve_model(res, cmd[cmd.index("--model") + 1]), None


def resolve_model(res, requested):
    """Full id of the model that wrote the answer. Usage also lists a small background helper model
    (e.g. haiku), so pick the entry whose name contains the requested alias/id."""
    usage = res.get("modelUsage") or res.get("model_usage_since_last_result") or {}
    hits = [k for k in usage if requested.lower() in k.lower()]
    return hits[0] if len(hits) == 1 else requested

# ---------- run ----------

def done_ids():
    if not CAPTIONS.exists():
        return set()
    ids = set()
    for line in CAPTIONS.read_text().splitlines():
        if line.strip():
            try:
                ids.add(json.loads(line)["image_id"])
            except (json.JSONDecodeError, KeyError):
                pass
    return ids


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="only the first n images of sources.json")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, call nothing")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    ccfg = cfg["caption"]
    concurrency = int(ccfg.get("concurrency", 1))
    if not 1 <= concurrency <= MAX_CONCURRENCY:
        sys.exit(f"caption.concurrency must be 1..{MAX_CONCURRENCY}, got {concurrency}")
    retries = int(ccfg.get("retries", 2))
    timeout = int(ccfg.get("timeout_s", 300))

    prompt = load_prompt()
    cmd = build_cmd(cfg)
    items = json.loads((DATA / "sources.json").read_text())  # already class-interleaved
    if args.n is not None:
        items = items[: args.n]
    done = done_ids()
    todo = [r for r in items if r["image_id"] not in done]
    print(f"selected {len(items)}, already done {len(items) - len(todo)}, to run {len(todo)}, "
          f"model={ccfg['model']}, concurrency={concurrency}")

    if args.dry_run:
        print("\n--- prompt text (sent on stdin, followed by the Image line) ---\n" + prompt + "\n---")
        for r in todo:
            print(f"\n[{r['image_id']}] {shlex.join(cmd)} <<< '...prompt...\\nImage: {image_path(r)}'")
        return

    lock = threading.Lock()
    stop = threading.Event()
    stop_reason = []
    stats = {"ok": 0, "failed": 0}

    def append(path, rec):
        with lock, open(path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

    def work(r):
        if stop.is_set():
            return
        message = f"{prompt}\nImage: {image_path(r)}"
        reasons = []
        for attempt in range(retries + 1):
            if stop.is_set():
                return
            try:
                text, model, err = call_claude(cmd, message, timeout)
            except StopRun as e:
                stop_reason.append(str(e))
                stop.set()
                return
            reason = err or check_caption(text)
            if reason is None:
                append(CAPTIONS, {"image_id": r["image_id"], "wnid": r["wnid"], "caption": text,
                                  "model": model or ccfg["model"], "created_at": now()})
                with lock:
                    stats["ok"] += 1
                print(f"ok   {r['image_id']} ({len(text.split())} words, attempt {attempt + 1})", flush=True)
                return
            reasons.append({"attempt": attempt + 1, "reason": reason, "text": text})
            print(f"bad  {r['image_id']} attempt {attempt + 1}: {reason}", flush=True)
            if err:
                time.sleep(5)
        append(FAILED, {"image_id": r["image_id"], "wnid": r["wnid"], "path": r["path"],
                        "attempts": reasons, "created_at": now()})
        with lock:
            stats["failed"] += 1

    DATA.mkdir(exist_ok=True)
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            list(ex.map(work, todo))
    except KeyboardInterrupt:
        stop.set()
        stop_reason.append("interrupted")

    total = len(json.loads((DATA / "sources.json").read_text()))
    n_done = len(done_ids())
    print(f"\nthis run: {stats['ok']} captioned, {stats['failed']} failed")
    print(f"captions.jsonl: {n_done}/{total} done, {total - n_done} remaining")
    if stop_reason:
        print(f"STOPPED: {stop_reason[0]}\nProgress is saved; run the same command again to continue.")
        sys.exit(2)


if __name__ == "__main__":
    main()
