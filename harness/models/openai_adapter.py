"""OpenAI adapter (Responses API) for gpt-6.2-astra / gpt-6.2-sol and similar models.

Request shape (checked against developers.openai.com docs and the installed `openai` SDK):
  client.responses.create(
      model=..., instructions=<system prompt>,
      input=[{"role": "user", "content": [{"type": "input_text", "text": ...},
                                          {"type": "input_image", "image_url": "data:image/png;base64,...",
                                           "detail": "high"}]},
             {"role": "assistant", "content": "<previous reply text>"}, ...],
      reasoning={"effort": "medium"},       # gpt-6.2 accepts low|medium|high|xhigh|max (not none/minimal)
      max_output_tokens=..., store=False)
  temperature / top_p / logprobs are NOT sent (not supported by these models).

Usage fields (Responses API):
  usage.input_tokens                         total input (includes cached + cache-write tokens)
  usage.input_tokens_details.cached_tokens   cache reads
  usage.input_tokens_details.cache_write_tokens
  usage.output_tokens                        includes reasoning tokens
  usage.output_tokens_details.reasoning_tokens
  Image tokens are not reported separately -> input_image_tokens = None.
"""
from __future__ import annotations

import base64
from typing import Any

from .base import BaseAdapter, ImagePart, Message, ModelAPIError, ModelResponse, TextPart, Usage, compute_cost
from .registry import register_adapter

_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


def _data_url(p: ImagePart) -> str:
    return f"data:{p.media_type};base64,{base64.b64encode(p.data).decode('ascii')}"


def _get(obj: Any, name: str, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def parse_responses_usage(u: Any) -> Usage:
    if u is None:
        return Usage()
    itd = _get(u, "input_tokens_details")
    otd = _get(u, "output_tokens_details")
    return Usage(
        input_tokens=int(_get(u, "input_tokens", 0) or 0),
        cached_input_tokens=int(_get(itd, "cached_tokens", 0) or 0),
        cache_write_tokens=int(_get(itd, "cache_write_tokens", 0) or 0),
        output_tokens=int(_get(u, "output_tokens", 0) or 0),
        reasoning_tokens=_get(otd, "reasoning_tokens"),
    )


def classify_openai_error(exc: BaseException) -> ModelAPIError:
    import openai
    if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
        return ModelAPIError(f"{type(exc).__name__}: {exc}", retryable=True)
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        ra = None
        try:
            ra = float(exc.response.headers.get("retry-after"))
        except (TypeError, ValueError, AttributeError):
            pass
        msg = str(exc.message)
        code = str(getattr(exc, "code", "") or "")
        # 429 also signals an exhausted account ("insufficient_quota" / no credits): retrying cannot help
        quota = status == 429 and ("insufficient_quota" in code or "quota" in msg.lower() or "credits" in msg.lower())
        return ModelAPIError(f"{type(exc).__name__} ({status}): {exc.message}",
                             retryable=(status in _RETRYABLE_STATUS or status >= 500) and not quota,
                             status=status, retry_after=ra)
    return ModelAPIError(f"{type(exc).__name__}: {exc}", retryable=False)


@register_adapter("openai")
class OpenAIResponsesAdapter(BaseAdapter):
    default_api_key_env = "OPENAI_API_KEY"

    def client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=self.api_key(), base_url=self.provider_cfg.get("base_url"),
                                       max_retries=0, timeout=self.timeout_s)  # retries are ours
        return self._client

    @property
    def explicit_cache(self) -> bool:
        return self.provider_cfg.get("prompt_cache_mode", "implicit") == "explicit"

    def request_params_for_log(self) -> dict[str, Any]:
        p: dict[str, Any] = {"api": "responses", "model": self.model_name,
                             "max_output_tokens": self.max_output_tokens, "store": False,
                             "image_detail": self.provider_cfg.get("image_detail", "high")}
        if self.reasoning_effort:
            p["reasoning"] = {"effort": self.reasoning_effort}
        if self.explicit_cache:
            p["prompt_cache_options"] = {"mode": "explicit"}
        if self.spec.extra_params:
            p["extra_params"] = self.spec.extra_params
        return p

    def build_request(self, system: str, messages: list[Message]) -> dict[str, Any]:
        detail = self.provider_cfg.get("image_detail", "high")
        explicit = self.explicit_cache
        bp = {"mode": "explicit"}
        # Explicit mode: breakpoints on the developer (system) prompt and on the input_text
        # parts marked by the conversation builder (first user message + end of the prefix
        # that stays unchanged next turn). Breakpoints are documented on input_text parts of
        # developer/user messages, which is where the builder places them.
        items: list[dict[str, Any]] = []
        if explicit:
            items.append({"role": "developer", "content": [
                {"type": "input_text", "text": system, "prompt_cache_breakpoint": dict(bp)}]})
        for m in messages:
            if m.role == "assistant":
                items.append({"role": "assistant", "content": m.text()})
                continue
            content: list[dict[str, Any]] = []
            for p in m.parts:
                if isinstance(p, TextPart):
                    c = {"type": "input_text", "text": p.text}
                    if explicit and p.cache_breakpoint:
                        c["prompt_cache_breakpoint"] = dict(bp)
                    content.append(c)
                elif isinstance(p, ImagePart):
                    content.append({"type": "input_image", "image_url": _data_url(p), "detail": detail})
            items.append({"role": "user", "content": content})
        body: dict[str, Any] = {
            "model": self.model_name,
            "input": items,
            "max_output_tokens": self.max_output_tokens,
            "store": False,
        }
        if not explicit:
            body["instructions"] = system
        else:
            body["prompt_cache_options"] = {"mode": "explicit"}
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        body.update(self.spec.extra_params)
        return body

    async def _request(self, body: dict[str, Any]) -> ModelResponse:
        resp = await self.client().responses.create(**body)
        return self.parse_response(resp)

    def parse_response(self, resp: Any) -> ModelResponse:
        text = _get(resp, "output_text")
        if text is None:  # dict form (tests) -> collect output_text parts
            text = ""
            for item in _get(resp, "output", []) or []:
                for c in _get(item, "content", []) or []:
                    if _get(c, "type") == "output_text":
                        text += _get(c, "text", "")
        status = _get(resp, "status")
        inc = _get(resp, "incomplete_details")
        stop = status if status != "incomplete" else f"incomplete:{_get(inc, 'reason')}"
        if status == "failed":
            err = _get(resp, "error")
            raise ModelAPIError(f"response failed: {err}", retryable=True)
        usage = parse_responses_usage(_get(resp, "usage"))
        return ModelResponse(text=text or "", usage=usage, cost=compute_cost(usage, self.spec.prices),
                             latency_s=0.0, stop_reason=stop, response_id=_get(resp, "id"),
                             model_served=_get(resp, "model"))

    def classify_error(self, exc: BaseException) -> ModelAPIError:
        return classify_openai_error(exc)
