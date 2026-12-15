"""Anthropic adapter (Messages API) for claude-opus-5-5 / claude-fable-5-2 and similar models.

Request shape (Claude API docs + installed `anthropic` SDK):
  client.messages.stream(
      model=..., max_tokens=...,
      system=[{"type": "text", "text": <system>, "cache_control": {"type": "ephemeral"}}],
      messages=[{"role": "user", "content": [{"type": "text", "text": ...},
                 {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ...}}]},
                {"role": "assistant", "content": [{"type": "text", "text": ...}]}, ...],
      thinking={"type": "adaptive"},          # Opus 5.5 / Fable 5.2: thinking is always on; only
                                              # "adaptive" (or omitting it) is accepted
      output_config={"effort": "medium"})     # effort lives inside output_config
  Not sent: speed (standard speed, no fast mode), temperature/top_p/top_k (rejected on these
  models), fallbacks (a refusal must not silently switch the model being evaluated).
  Streaming is used so long outputs do not hit HTTP timeouts.

Usage fields:
  usage.input_tokens                    UNCACHED input only
  usage.cache_read_input_tokens         cache reads
  usage.cache_creation_input_tokens     cache writes
  usage.output_tokens                   includes thinking tokens (billed at the output price)
  usage.output_tokens_details.thinking_tokens
  Image tokens are not reported separately -> input_image_tokens = None.

Only text is replayed for earlier assistant turns (thinking blocks are dropped from the
history entirely, which the API allows), so removing old renders never trips the
history-editing check on replayed thinking blocks.
"""
from __future__ import annotations

import base64
from typing import Any

from .base import BaseAdapter, ImagePart, Message, ModelAPIError, ModelResponse, TextPart, Usage, compute_cost
from .registry import register_adapter

_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}
# server errors sent inside an open stream arrive with HTTP status 200; the type is in the error body
_RETRYABLE_STREAM_ERRORS = {"api_error", "overloaded_error", "timeout_error", "rate_limit_error"}


def _stream_error_type(exc: Any) -> str | None:
    body = getattr(exc, "body", None)
    err = body.get("error") if isinstance(body, dict) else None
    return err.get("type") if isinstance(err, dict) else None


def _get(obj: Any, name: str, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def parse_anthropic_usage(u: Any) -> Usage:
    if u is None:
        return Usage()
    uncached = int(_get(u, "input_tokens", 0) or 0)
    read = int(_get(u, "cache_read_input_tokens", 0) or 0)
    write = int(_get(u, "cache_creation_input_tokens", 0) or 0)
    otd = _get(u, "output_tokens_details")
    return Usage(
        input_tokens=uncached + read + write,
        cached_input_tokens=read,
        cache_write_tokens=write,
        output_tokens=int(_get(u, "output_tokens", 0) or 0),
        reasoning_tokens=_get(otd, "thinking_tokens"),
    )


@register_adapter("anthropic")
class AnthropicAdapter(BaseAdapter):
    default_api_key_env = "ANTHROPIC_API_KEY"

    def client(self):
        if self._client is None:
            from anthropic import AsyncAnthropic
            self._client = AsyncAnthropic(api_key=self.api_key(), base_url=self.provider_cfg.get("base_url"),
                                          max_retries=0, timeout=self.timeout_s)
        return self._client

    @property
    def caching(self) -> bool:
        return bool(self.provider_cfg.get("prompt_caching", True))

    def request_params_for_log(self) -> dict[str, Any]:
        p: dict[str, Any] = {"api": "messages (streaming)", "model": self.model_name,
                             "max_tokens": self.max_output_tokens, "thinking": {"type": "adaptive"},
                             "prompt_caching": self.caching}
        if self.reasoning_effort:
            p["output_config"] = {"effort": self.reasoning_effort}
        if self.spec.extra_params:
            p["extra_params"] = self.spec.extra_params
        return p

    def build_request(self, system: str, messages: list[Message]) -> dict[str, Any]:
        cc = {"type": "ephemeral"}
        sys_block: dict[str, Any] = {"type": "text", "text": system}
        if self.caching:
            sys_block["cache_control"] = dict(cc)
        # At most 4 cache_control blocks are allowed: system + the first and the last marked
        # block. The API's automatic look-back finds earlier cached prefixes by itself.
        marked = [p for m in messages for p in m.parts if isinstance(p, TextPart) and p.cache_breakpoint]
        keep_marks = {id(p) for p in (marked[:1] + marked[-1:])}
        out_msgs: list[dict[str, Any]] = []
        for m in messages:
            content: list[dict[str, Any]] = []
            for p in m.parts:
                if isinstance(p, TextPart):
                    if p.text:
                        block = {"type": "text", "text": p.text}
                        if self.caching and p.cache_breakpoint and id(p) in keep_marks:
                            block["cache_control"] = dict(cc)
                        content.append(block)
                elif isinstance(p, ImagePart):
                    content.append({"type": "image", "source": {
                        "type": "base64", "media_type": p.media_type,
                        "data": base64.standard_b64encode(p.data).decode("ascii")}})
            if not content:
                content.append({"type": "text", "text": "(empty)"})
            out_msgs.append({"role": m.role, "content": content})
        body: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": self.max_output_tokens,
            "system": [sys_block],
            "messages": out_msgs,
            "thinking": {"type": "adaptive"},
        }
        if self.reasoning_effort:
            body["output_config"] = {"effort": self.reasoning_effort}
        body.update(self.spec.extra_params)
        return body

    async def _request(self, body: dict[str, Any]) -> ModelResponse:
        async with self.client().messages.stream(**body) as stream:
            msg = await stream.get_final_message()
        return self.parse_response(msg)

    def parse_response(self, msg: Any) -> ModelResponse:
        stop = _get(msg, "stop_reason")
        texts = [_get(b, "text", "") for b in (_get(msg, "content", []) or []) if _get(b, "type") == "text"]
        usage = parse_anthropic_usage(_get(msg, "usage"))
        extra: dict[str, Any] = {}
        if stop == "refusal":
            sd = _get(msg, "stop_details")
            extra["refusal"] = {"category": _get(sd, "category"), "explanation": _get(sd, "explanation")}
        return ModelResponse(text="".join(texts), usage=usage, cost=compute_cost(usage, self.spec.prices),
                             latency_s=0.0, stop_reason=stop, response_id=_get(msg, "id"),
                             model_served=_get(msg, "model"), extra=extra)

    def classify_error(self, exc: BaseException) -> ModelAPIError:
        import anthropic
        if isinstance(exc, (anthropic.APITimeoutError, anthropic.APIConnectionError)):
            return ModelAPIError(f"{type(exc).__name__}: {exc}", retryable=True)
        if isinstance(exc, anthropic.APIStatusError):
            status = exc.status_code
            ra = None
            try:
                ra = float(exc.response.headers.get("retry-after"))
            except (TypeError, ValueError, AttributeError):
                pass
            return ModelAPIError(f"{type(exc).__name__} ({status}): {exc.message}",
                                 retryable=status in _RETRYABLE_STATUS or status >= 500
                                 or _stream_error_type(exc) in _RETRYABLE_STREAM_ERRORS,
                                 status=status, retry_after=ra)
        return ModelAPIError(f"{type(exc).__name__}: {exc}", retryable=False)
