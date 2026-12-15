"""Provider-neutral model interface.

Every provider adapter subclasses `BaseAdapter` and implements `_request` (one HTTP
attempt) and `classify_error`. `BaseAdapter.generate` adds timing and cost.
`call_with_retries` adds the provider-level concurrency gate and exponential
backoff around `generate`.
"""
from __future__ import annotations

import abc
import asyncio
import os
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar


# --------------------------------------------------------------------------- messages
@dataclass
class TextPart:
    text: str
    cache_breakpoint: bool = False  # the prompt prefix ending with this block is stable (see core/conversation.py)


@dataclass
class ImagePart:
    data: bytes                    # encoded image bytes
    media_type: str = "image/png"


@dataclass
class Message:
    role: str                      # "user" | "assistant"
    parts: list                    # list[TextPart | ImagePart]

    def text(self) -> str:
        return "\n".join(p.text for p in self.parts if isinstance(p, TextPart))

    def n_images(self) -> int:
        return sum(isinstance(p, ImagePart) for p in self.parts)


# --------------------------------------------------------------------------- usage / cost
@dataclass
class Usage:
    """Normalized token usage of one API call.

    input_tokens is the TOTAL prompt size (uncached + cache reads + cache writes).
    output_tokens INCLUDES reasoning/thinking tokens (both providers bill them as output).
    """
    input_tokens: int = 0
    cached_input_tokens: int = 0        # cache reads
    cache_write_tokens: int = 0         # tokens written to the prompt cache
    output_tokens: int = 0
    reasoning_tokens: int | None = None  # subset of output_tokens, if reported
    input_text_tokens: int | None = None   # only if the provider reports the split
    input_image_tokens: int | None = None  # only if the provider reports the split

    @property
    def uncached_input_tokens(self) -> int:
        return max(0, self.input_tokens - self.cached_input_tokens - self.cache_write_tokens)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["uncached_input_tokens"] = self.uncached_input_tokens
        return d


PRICE_KEYS = {  # usage term -> price_per_1m key
    "uncached_input_tokens": "input",
    "cached_input_tokens": "cached_input",
    "cache_write_tokens": "cache_write",
    "output_tokens": "output",
}


@dataclass
class Cost:
    total_usd: float
    components_usd: dict[str, float]
    missing_prices: list[str]          # price keys that were null/absent while tokens > 0

    def to_dict(self) -> dict:
        return asdict(self)


def compute_cost(usage: Usage, prices: dict[str, float | None]) -> Cost:
    """USD cost from normalized usage and config prices (USD / 1M tokens).

    A null or absent price for a term with tokens > 0 contributes 0 and is reported
    in `missing_prices` (never raises).
    """
    comps: dict[str, float] = {}
    missing: list[str] = []
    for term, key in PRICE_KEYS.items():
        n = getattr(usage, term)
        if not n:
            continue
        price = prices.get(key) if prices else None
        if price is None:
            missing.append(key)
            continue
        comps[key] = n * float(price) / 1e6
    return Cost(total_usd=sum(comps.values()), components_usd=comps, missing_prices=missing)


@dataclass
class ModelResponse:
    text: str
    usage: Usage
    cost: Cost
    latency_s: float                 # wall time of the successful HTTP attempt
    stop_reason: str | None = None   # provider stop reason / status
    response_id: str | None = None
    model_served: str | None = None
    extra: dict = field(default_factory=dict)


class ModelAPIError(Exception):
    def __init__(self, message: str, retryable: bool, status: int | None = None,
                 retry_after: float | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status
        self.retry_after = retry_after


# --------------------------------------------------------------------------- adapter base
class BaseAdapter(abc.ABC):
    """One adapter class per provider type; one instance per model in the registry."""

    adapter_name: ClassVar[str] = ""
    default_api_key_env: ClassVar[str | None] = None

    def __init__(self, spec, provider_cfg: dict, run_cfg: dict):
        self.spec = spec                  # models.registry.ModelSpec
        self.provider_cfg = provider_cfg or {}
        self.run_cfg = run_cfg or {}
        self._client = None

    # -- configuration helpers
    @property
    def model_name(self) -> str:
        return self.spec.model_name

    @property
    def reasoning_effort(self) -> str | None:
        return self.spec.reasoning_effort

    @property
    def max_output_tokens(self) -> int:
        return int(self.spec.max_output_tokens or self.run_cfg.get("max_output_tokens", 16000))

    @property
    def timeout_s(self) -> float:
        return float(self.run_cfg.get("request_timeout_s", 600))

    def api_key(self, required: bool = True) -> str | None:
        env = self.provider_cfg.get("api_key_env", self.default_api_key_env)
        key = os.environ.get(env) if env else None
        if required and not key:
            raise ModelAPIError(f"environment variable {env} is not set (put it in harness/.env)",
                                retryable=False)
        return key

    # -- to implement
    @abc.abstractmethod
    def build_request(self, system: str, messages: list[Message]) -> dict[str, Any]:
        """Provider request body (pure; no network). Used by tests for format checks."""

    @abc.abstractmethod
    async def _request(self, body: dict[str, Any]) -> ModelResponse:
        """Perform one HTTP attempt; return a ModelResponse with usage filled (cost may be empty)."""

    @abc.abstractmethod
    def classify_error(self, exc: BaseException) -> ModelAPIError:
        """Map an SDK exception to ModelAPIError(retryable=...)."""

    def request_params_for_log(self) -> dict[str, Any]:
        """Non-message request parameters actually sent (for logs/README)."""
        return {}

    async def aclose(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            try:
                await self._client.close()
            except Exception:
                pass

    # -- public API
    async def generate(self, system: str, messages: list[Message],
                       metadata: dict | None = None) -> ModelResponse:
        body = self.build_request(system, messages)
        t0 = time.perf_counter()
        try:
            resp = await self._request(body)
        except ModelAPIError:
            raise
        except Exception as e:  # SDK / network errors
            raise self.classify_error(e) from e
        resp.latency_s = time.perf_counter() - t0
        resp.cost = compute_cost(resp.usage, self.spec.prices)
        return resp


# --------------------------------------------------------------------------- retries
@dataclass
class CallRecord:
    response: ModelResponse | None
    error: str | None
    attempts: list[dict]          # one entry per attempt: {latency_s, error, status, retryable}
    queue_wait_s: float           # time spent waiting for the provider concurrency slot
    api_time_s: float             # time inside HTTP attempts (all attempts)
    backoff_s: float              # time sleeping between attempts


async def call_with_retries(adapter: BaseAdapter, system: str, messages: list[Message],
                            provider_sem: asyncio.Semaphore, retry_cfg: dict,
                            metadata: dict | None = None) -> CallRecord:
    max_attempts = int(retry_cfg.get("max_attempts", 6))
    base = float(retry_cfg.get("base_delay_s", 2.0))
    cap = float(retry_cfg.get("max_delay_s", 120.0))
    attempts: list[dict] = []
    queue_wait = api_time = backoff = 0.0
    last_err: str | None = None
    for attempt in range(1, max_attempts + 1):
        tq = time.perf_counter()
        async with provider_sem:  # provider-wide in-flight request cap
            queue_wait += time.perf_counter() - tq
            t0 = time.perf_counter()
            try:
                resp = await adapter.generate(system, messages, metadata)
                dt = time.perf_counter() - t0
                api_time += dt
                attempts.append({"attempt": attempt, "latency_s": round(dt, 3), "error": None})
                return CallRecord(resp, None, attempts, queue_wait, api_time, backoff)
            except ModelAPIError as e:
                dt = time.perf_counter() - t0
                api_time += dt
                last_err = str(e)
                attempts.append({"attempt": attempt, "latency_s": round(dt, 3), "error": last_err[:2000],
                                 "status": e.status, "retryable": e.retryable})
                if not e.retryable or attempt == max_attempts:
                    return CallRecord(None, last_err, attempts, queue_wait, api_time, backoff)
                delay = min(cap, base * (2 ** (attempt - 1)))
                delay = delay * (0.5 + random.random())  # jitter
                if e.retry_after:
                    delay = max(delay, min(cap, e.retry_after))
        backoff += delay
        await asyncio.sleep(delay)
    return CallRecord(None, last_err, attempts, queue_wait, api_time, backoff)
