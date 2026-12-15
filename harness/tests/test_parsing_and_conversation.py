from core.conversation import TurnRecord, build_messages
from core.parsing import parse_reply
from models.base import ImagePart, TextPart

JS = ["javascript", "js"]


def test_code_blocks_and_done():
    r = parse_reply("Plan...\n```javascript\nctx.fillRect(0,0,1,1)\n```\nmore\n```js\nb()\n```\n", JS)
    assert r.blocks == ["ctx.fillRect(0,0,1,1)", "b()"] and not r.is_done
    assert parse_reply("DONE", JS).is_done
    assert parse_reply("The picture is complete.\n\n**DONE**", JS).is_done
    assert not parse_reply("I am not DONE yet, continuing", JS).is_done        # DONE must be standalone
    assert not parse_reply("```javascript\nx()\n```\nDONE", JS).is_done        # code + DONE -> not finished
    r = parse_reply("```python\nprint(1)\n```", JS)
    assert r.blocks == [] and r.ignored_languages == ["python"] and not r.is_done
    r = parse_reply("```javascript\nctx.fillRect(0,0,", JS)
    assert r.truncated_block and r.blocks == []
    assert parse_reply("```svg\n<svg/>\n```", ["svg"]).blocks == ["<svg/>"]
    assert parse_reply("```xml\n<svg xmlns='x'/>\n```", ["svg"]).blocks == ["<svg xmlns='x'/>"]


def test_only_last_two_images_kept_and_code_kept():
    recs = [TurnRecord("t0", None, None, "reply0 ```javascript a()```")]
    for k in range(1, 5):
        recs.append(TurnRecord(f"t{k}", b"png%d" % k, k, f"reply{k}"))
    recs[-1].assistant_text = None
    msgs = build_messages(recs, 2, "[render {turn} removed]")
    imgs = [p.data for m in msgs for p in m.parts if isinstance(p, ImagePart)]
    assert imgs == [b"png3", b"png4"]
    texts = [p.text for m in msgs for p in m.parts if isinstance(p, TextPart)]
    assert "[render 1 removed]" in texts and "[render 2 removed]" in texts
    assert any("a()" in t for t in texts)                         # code text retained
    # cache breakpoints (stable_prefix): the first text block of every user message up to and
    # including the one whose render (png3) is dropped on the next request; nothing after it
    marked = [(mi, pi) for mi, m in enumerate(msgs) for pi, p in enumerate(m.parts)
              if isinstance(p, TextPart) and p.cache_breakpoint]
    img3_msg = next(i for i, m in enumerate(msgs) if any(isinstance(p, ImagePart) and p.data == b"png3" for p in m.parts))
    assert marked == [(0, 0), (2, 0), (4, 0), (img3_msg, 0)]


def test_stable_prefix_really_is_stable_next_turn():
    """The prefix up to the marked boundary must be identical in the next request."""
    recs = [TurnRecord("t0", None, None, None)]
    for turn in range(1, 6):
        msgs = build_messages(recs, 2, "[removed {turn}]")
        # index (in flattened order) of the LAST marked part = stable boundary
        flat_now, last_mark = [], None
        for m in msgs:
            for p in m.parts:
                flat_now.append((m.role, p.text if isinstance(p, TextPart) else p.data))
                if isinstance(p, TextPart) and p.cache_breakpoint:
                    last_mark = len(flat_now)
        recs[-1].assistant_text = f"reply{turn}"
        recs.append(TurnRecord(f"fb{turn}", b"png%d" % turn, turn, None))
        nxt = build_messages(recs, 2, "[removed {turn}]")
        flat_next = [(m.role, p.text if isinstance(p, TextPart) else p.data) for m in nxt for p in m.parts]
        assert flat_next[:last_mark] == flat_now[:last_mark], f"turn {turn}"
        # every breakpoint of this request is still a breakpoint (same position) next request
        marks_now = [i for i, (m, p) in enumerate((m, p) for m in msgs for p in m.parts)
                     if isinstance(p, TextPart) and p.cache_breakpoint]
        marks_next = [i for i, (m, p) in enumerate((m, p) for m in nxt for p in m.parts)
                      if isinstance(p, TextPart) and p.cache_breakpoint]
        assert set(marks_now) <= set(marks_next), f"turn {turn}: a breakpoint disappeared"


def test_static_and_none_strategies():
    recs = [TurnRecord("t0", None, None, "r0"), TurnRecord("t1", b"p1", 1, "r1"), TurnRecord("t2", b"p2", 2, None)]
    marks = lambda msgs: [(mi, pi) for mi, m in enumerate(msgs) for pi, p in enumerate(m.parts)  # noqa: E731
                          if isinstance(p, TextPart) and p.cache_breakpoint]
    assert marks(build_messages(recs, 2, "x", "static")) == [(0, 0)]
    assert marks(build_messages(recs, 2, "x", "none")) == []
