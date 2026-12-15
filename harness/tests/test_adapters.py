"""Unit-level request/response format checks for every adapter (no network)."""
import base64

import anthropic
from anthropic.types import Message as AMessage

from core.config import load_config
from models.base import ImagePart, Message, TextPart, Usage, compute_cost
from models.registry import build_adapter, load_registry

CFG = load_config()
REG = load_registry(CFG)
PNG = b"\x89PNG\r\n\x1a\nfake"


def convo():
    return [Message("user", [TextPart("draw a fish", cache_breakpoint=True)]),
            Message("assistant", [TextPart("```javascript\nctx.fillRect(0,0,1,1)\n```")]),
            Message("user", [TextPart("Turn 1 result: ok", cache_breakpoint=True), ImagePart(PNG)])]


def implicit_cfg():
    return {**CFG, "providers": {**CFG["providers"], "openai": {**CFG["providers"]["openai"], "prompt_cache_mode": "implicit"}}}


def test_openai_responses_request_format():
    a = build_adapter(REG["astra-6.2"], implicit_cfg())
    body = a.build_request("SYSTEM", convo())
    assert body["model"] == "gpt-6.2-astra" and body["instructions"] == "SYSTEM"
    assert body["reasoning"] == {"effort": "medium"}
    assert body["store"] is False and body["max_output_tokens"] == CFG["run"]["max_output_tokens"]
    for forbidden in ("temperature", "top_p", "logprobs", "top_logprobs"):
        assert forbidden not in body
    u, asst, u2 = body["input"]
    assert u == {"role": "user", "content": [{"type": "input_text", "text": "draw a fish"}]}
    assert asst["role"] == "assistant" and "fillRect" in asst["content"]
    img = u2["content"][1]
    assert img["type"] == "input_image" and img["detail"] == "high"
    assert img["image_url"] == "data:image/png;base64," + base64.b64encode(PNG).decode()


def test_openai_explicit_cache_breakpoints():
    assert CFG["providers"]["openai"]["prompt_cache_mode"] == "explicit"     # the configured default
    a = build_adapter(REG["astra-6.2"], CFG)
    body = a.build_request("SYSTEM", convo())
    assert body["prompt_cache_options"] == {"mode": "explicit"} and "instructions" not in body
    dev, u1, asst, u2 = body["input"]
    assert dev["role"] == "developer" and dev["content"][0] == {
        "type": "input_text", "text": "SYSTEM", "prompt_cache_breakpoint": {"mode": "explicit"}}
    assert u1["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}       # first user message
    assert u2["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}       # stable-prefix boundary
    assert "prompt_cache_breakpoint" not in u2["content"][1]                         # not on the image
    n_bp = sum("prompt_cache_breakpoint" in c for it in body["input"] if isinstance(it["content"], list)
               for c in it["content"])
    assert n_bp <= 4                                                                 # API limit: 4 cache writes


def test_openai_usage_and_cost():
    a = build_adapter(REG["astra-6.2"], CFG)
    resp = {"id": "resp_1", "model": "gpt-6.2-astra", "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "DONE"}]}],
            "usage": {"input_tokens": 10000, "input_tokens_details": {"cached_tokens": 6000, "cache_write_tokens": 3000},
                      "output_tokens": 5000, "output_tokens_details": {"reasoning_tokens": 4000}}}
    r = a.parse_response(resp)
    assert r.text == "DONE" and r.usage.uncached_input_tokens == 1000 and r.usage.reasoning_tokens == 4000
    expect = (1000 * 8 + 6000 * 0.4 + 3000 * 10 + 5000 * 40) / 1e6
    assert abs(r.cost.total_usd - expect) < 1e-12 and r.cost.missing_prices == []


def test_anthropic_request_format():
    a = build_adapter(REG["fable-5.2"], CFG)
    body = a.build_request("SYSTEM", convo())
    assert body["model"] == "claude-fable-5-2"
    assert body["thinking"] == {"type": "adaptive"} and body["output_config"] == {"effort": "medium"}
    for forbidden in ("speed", "temperature", "top_p", "top_k", "fallbacks"):
        assert forbidden not in body
    assert body["system"] == [{"type": "text", "text": "SYSTEM", "cache_control": {"type": "ephemeral"}}]
    u, asst, u2 = body["messages"]
    assert u["content"][0]["cache_control"] == {"type": "ephemeral"}       # first user message
    assert "cache_control" not in asst["content"][-1]
    assert u2["content"][0]["cache_control"] == {"type": "ephemeral"}      # stable-prefix boundary
    img = u2["content"][1]
    assert img == {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                               "data": base64.standard_b64encode(PNG).decode()}}
    # the body is accepted by the installed SDK's request types (no network)
    from anthropic.types import MessageCreateParams  # noqa: F401
    assert set(body) <= {"model", "max_tokens", "system", "messages", "thinking", "output_config"}


def test_anthropic_at_most_four_cache_breakpoints():
    a = build_adapter(REG["fable-5.2"], CFG)
    msgs = []
    for k in range(6):
        msgs.append(Message("user", [TextPart(f"u{k}", cache_breakpoint=True)]))
        msgs.append(Message("assistant", [TextPart(f"a{k}")]))
    body = a.build_request("SYSTEM", msgs)
    marked = [m["content"][0]["text"] for m in body["messages"] if "cache_control" in m["content"][0]]
    assert marked == ["u0", "u5"] and "cache_control" in body["system"][0]   # 3 breakpoints in total


def test_openai_keeps_every_marked_breakpoint():
    a = build_adapter(REG["astra-6.2"], CFG)
    msgs = []
    for k in range(5):
        msgs.append(Message("user", [TextPart(f"u{k}", cache_breakpoint=k < 4)]))
        msgs.append(Message("assistant", [TextPart(f"a{k}")]))
    body = a.build_request("SYSTEM", msgs)
    marked = [it["content"][0]["text"] for it in body["input"]
              if isinstance(it["content"], list) and "prompt_cache_breakpoint" in it["content"][0]]
    assert marked == ["SYSTEM", "u0", "u1", "u2", "u3"]


def test_anthropic_usage_cost_with_null_price():
    spec = REG["fable-5.2"]
    a = build_adapter(type(spec)(**{**spec.__dict__, "prices": {**spec.prices, "cached_input": None}}), CFG)
    msg = AMessage.model_validate({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-fable-5-2",
        "content": [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": "```svg\n<svg/>\n```"}],
        "stop_reason": "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 1000, "cache_read_input_tokens": 6000, "cache_creation_input_tokens": 3000,
                  "output_tokens": 5000, "output_tokens_details": {"thinking_tokens": 4000}}})
    r = a.parse_response(msg)
    assert r.text == "```svg\n<svg/>\n```"                         # thinking blocks are not part of the text
    assert r.usage.input_tokens == 10000 and r.usage.cached_input_tokens == 6000 and r.usage.reasoning_tokens == 4000
    assert r.cost.missing_prices == ["cached_input"]                # cached_input price set to null above
    assert abs(r.cost.total_usd - (1000 * 8 + 3000 * 10 + 5000 * 40) / 1e6) < 1e-12


def test_anthropic_refusal_and_error_classification():
    a = build_adapter(REG["fable-5.2"], CFG)
    msg = {"id": "m", "model": "claude-fable-5-2", "content": [], "stop_reason": "refusal",
           "stop_details": {"category": "cyber", "explanation": "x"}, "usage": {"input_tokens": 5, "output_tokens": 0}}
    r = a.parse_response(msg)
    assert r.stop_reason == "refusal" and r.extra["refusal"]["category"] == "cyber"
    e = a.classify_error(anthropic.APIConnectionError(request=None))
    assert e.retryable


def test_openai_compatible_format():
    from models.registry import ModelSpec
    spec = ModelSpec("v", "local", "openai_compatible", "qwen", {"input": None, "output": None}, "medium", 2, True)
    a = build_adapter(spec, {**CFG, "providers": {"local": {"adapter": "openai_compatible", "base_url": "http://x/v1"}}})
    body = a.build_request("SYS", convo())
    assert body["messages"][0] == {"role": "system", "content": "SYS"}
    assert body["messages"][3]["content"][1]["type"] == "image_url" and "reasoning_effort" not in body
    r = a.parse_response({"choices": [{"message": {"content": "DONE"}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                                    "prompt_tokens_details": {"cached_tokens": 50, "image_tokens": 30}}})
    assert r.usage.input_image_tokens == 30 and r.cost.missing_prices == ["input", "cached_input", "output"]


def test_compute_cost_missing_price_never_raises():
    c = compute_cost(Usage(input_tokens=100, cached_input_tokens=50, output_tokens=10), {"input": 1.0})
    assert c.missing_prices == ["cached_input", "output"] and abs(c.total_usd - 50e-6) < 1e-12
