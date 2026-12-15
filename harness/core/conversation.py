"""Turn the per-turn records of one drawing job into a provider-neutral message list.

Context policy (cost control):
  * every assistant reply is kept verbatim (code text stays in the history);
  * only the renders attached to the most recent `keep_last_images` user messages are
    kept; older renders are replaced by a short text note.

Prompt-cache breakpoints (TextPart.cache_breakpoint; adapters with explicit caching put a
cache marker on exactly these content blocks, and on the system prompt):
  * "static":        the first user message (caption + rules) - never changes.
  * "stable_prefix": static + the end of the longest prefix that is guaranteed to be
                     byte-identical on the NEXT request. Dropping a render edits its user
                     message, so when the image cap is reached the stable prefix ends at the
                     feedback text of the user message whose render will be dropped next
                     turn (the text comes before the image in that message). Earlier turns,
                     including the large turn-1 code, are thus written to the cache once and
                     read on every later turn instead of being re-written at 1.25x each turn.
                     Every earlier boundary stays marked as well (the first text block of each
                     user message up to the current boundary): OpenAI's explicit mode only
                     looks up cache entries at breakpoints present in the current request, so
                     a boundary that moves forward must not drop the previous one.
                     Adapters with a breakpoint limit (Anthropic: 4) keep the first and last.
  * "none":          no markers.

Replayed assistant turns contain only text (no provider reasoning/thinking items), so
removing images never invalidates provider-side reasoning state.
"""
from __future__ import annotations

from dataclasses import dataclass

from models.base import ImagePart, Message, TextPart


@dataclass
class TurnRecord:
    user_text: str
    user_image: bytes | None = None      # render shown with this user message
    image_turn: int | None = None        # turn whose render this is (for the removal note)
    assistant_text: str | None = None    # the reply to this user message (None = pending)
    user_text_after: str | None = None   # text after the image (photo harness statistics); None for baselines


def build_messages(records: list[TurnRecord], keep_last_images: int, removed_note: str,
                   cache_strategy: str = "stable_prefix") -> list[Message]:
    with_img = [i for i, r in enumerate(records) if r.user_image is not None]
    kept = set(with_img[-keep_last_images:]) if keep_last_images > 0 else set()

    msgs: list[Message] = []
    first_text_of_record: list[TextPart] = []
    for i, r in enumerate(records):
        head = TextPart(r.user_text)
        parts: list = [head]
        if r.user_image is not None:
            if i in kept:
                parts.append(ImagePart(r.user_image))
            else:
                parts.append(TextPart(removed_note.format(turn=r.image_turn)))
        if r.user_text_after:
            parts.append(TextPart(r.user_text_after))
        first_text_of_record.append(head)
        msgs.append(Message("user", parts))
        if r.assistant_text is not None:
            msgs.append(Message("assistant", [TextPart(r.assistant_text)]))

    if cache_strategy in ("static", "stable_prefix") and records:
        first_text_of_record[0].cache_breakpoint = True
    if cache_strategy == "stable_prefix" and records:
        if keep_last_images > 0 and len(with_img) >= keep_last_images:
            boundary = with_img[-keep_last_images]   # its render is dropped on the next request
        else:
            boundary = len(records) - 1               # nothing is dropped next turn
        for i in range(boundary + 1):
            first_text_of_record[i].cache_breakpoint = True
    elif cache_strategy not in ("static", "none", "stable_prefix"):
        raise ValueError(f"unknown cache strategy {cache_strategy!r}")
    return msgs
