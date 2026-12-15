"""OpenAI-compatible Chat Completions adapter (vLLM, SGLang, LM Studio, other gateways).

Provider config:
  adapter: openai_compatible
  base_url: http://localhost:8000/v1      # required
  api_key_env: VLLM_API_KEY                # optional; "EMPTY" is sent when unset
  send_reasoning_effort: false             # send `reasoning_effort` only if the server supports it
  max_tokens_param: max_tokens             # or max_completion_tokens

Images are sent as {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}.
Usage: prompt_tokens, completion_tokens, prompt_tokens_details.cached_tokens,
completion_tokens_details.reasoning_tokens (whatever the server reports).
"""
from __future__ import annotations

import base64
from typing import Any

from .base import BaseAdapter, ImagePart, Message, ModelAPIError, ModelResponse, TextPart, Usage, compute_cost
from .openai_adapter import _get, classify_openai_error
from .registry import register_adapter


@register_adapter("openai_compatible")
class OpenAICompatibleAdapter(BaseAdapter):
    default_api_key_env = None

    def client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            base_url = self.provider_cfg.get("base_url")
            if not base_url:
                raise ModelAPIError("openai_compatible provider needs base_url", retryable=False)
            self._client = AsyncOpenAI(api_key=self.api_key(required=False) or "EMPTY", base_url=base_url,
                                       max_retries=0, timeout=self.timeout_s)
        return self._client

    def request_params_for_log(self) -> dict[str, Any]:
        p = {"api": "chat.completions", "base_url": self.provider_cfg.get("base_url"), "model": self.model_name,
             self.provider_cfg.get("max_tokens_param", "max_tokens"): self.max_output_tokens}
        if self.provider_cfg.get("send_reasoning_effort") and self.reasoning_effort:
            p["reasoning_effort"] = self.reasoning_effort
        return p

    def build_request(self, system: str, messages: list[Message]) -> dict[str, Any]:
        msgs: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            if m.role == "assistant":
                msgs.append({"role": "assistant", "content": m.text()})
                continue
            content = []
            for p in m.parts:
                if isinstance(p, TextPart):
                    content.append({"type": "text", "text": p.text})
                elif isinstance(p, ImagePart):
                    url = f"data:{p.media_type};base64,{base64.b64encode(p.data).decode('ascii')}"
                    content.append({"type": "image_url", "image_url": {"url": url}})
            msgs.append({"role": "user", "content": content})
        body: dict[str, Any] = {"model": self.model_name, "messages": msgs,
                                self.provider_cfg.get("max_tokens_param", "max_tokens"): self.max_output_tokens}
        if self.provider_cfg.get("send_reasoning_effort") and self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        body.update(self.spec.extra_params)
        return body

    async def _request(self, body: dict[str, Any]) -> ModelResponse:
        resp = await self.client().chat.completions.create(**body)
        return self.parse_response(resp)

    def parse_response(self, resp: Any) -> ModelResponse:
        choices = _get(resp, "choices", []) or []
        msg = _get(choices[0], "message") if choices else None
        text = _get(msg, "content", "") or ""
        u = _get(resp, "usage")
        ptd = _get(u, "prompt_tokens_details")
        ctd = _get(u, "completion_tokens_details")
        usage = Usage(
            input_tokens=int(_get(u, "prompt_tokens", 0) or 0),
            cached_input_tokens=int(_get(ptd, "cached_tokens", 0) or 0),
            cache_write_tokens=int(_get(ptd, "cache_write_tokens", 0) or 0),
            output_tokens=int(_get(u, "completion_tokens", 0) or 0),
            reasoning_tokens=_get(ctd, "reasoning_tokens"),
            input_text_tokens=_get(ptd, "text_tokens"),
            input_image_tokens=_get(ptd, "image_tokens"),
        )
        return ModelResponse(text=text, usage=usage, cost=compute_cost(usage, self.spec.prices), latency_s=0.0,
                             stop_reason=_get(choices[0], "finish_reason") if choices else None,
                             response_id=_get(resp, "id"), model_served=_get(resp, "model"))

    def classify_error(self, exc: BaseException) -> ModelAPIError:
        return classify_openai_error(exc)
