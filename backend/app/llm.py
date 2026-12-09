"""LLM gateway: the one place this process talks to the OpenAI API.

`client()` returns a per-process `GatewayClient` that mirrors the parts of
`AsyncOpenAI` the app uses (`chat.completions.create`, `embeddings.create`)
and adds, per call:

- a token budget: each call reserves an estimate from an in-process
  `TokenBucket` before it is sent and reconciles with the actual usage after;
- retries for rate limits, timeouts, connection errors and 5xx, with jittered
  exponential backoff that honours the server's `retry-after`. A 429 also
  pauses the whole bucket, so other calls back off instead of piling on;
- an `X-Tabular-Cell` header naming the cell being filled (`current_cell`),
  so provider-side logs can be traced back to a cell.

The raw client is built with `max_retries=0`; retrying happens here only.
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Optional

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

from .config import settings

_log = logging.getLogger(__name__)

current_cell: ContextVar[Optional[str]] = ContextVar("current_cell", default=None)

RETRYABLE = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)
BACKOFF_BASE = 1.0
BACKOFF_CAP = 30.0
# Seed estimates (tokens per call) until real usage has been observed.
INITIAL_ESTIMATES = {"chat": 4000.0, "embedding": 500.0}
ESTIMATE_ALPHA = 0.2
# Share of the per-minute budget that may be spent in a single burst.
BURST_FRACTION = 0.1
_TOKEN_EPSILON = 1e-6
_MIN_WAIT = 0.001

Sleep = Callable[[float], Awaitable[Any]]
Clock = Callable[[], float]


class TokenBucket:
    """Continuously refilling token budget, shared by every coroutine in the process.

    Sized so that any 60-second window admits at most `tpm` tokens: the bucket
    holds a burst of `burst_fraction * tpm` and refills at the remaining
    `(1 - burst_fraction) * tpm` per minute. Waiters are served in order, so a
    large request is not starved by a stream of small ones.
    """

    def __init__(
        self,
        tpm: float,
        *,
        burst_fraction: float = BURST_FRACTION,
        clock: Clock = time.monotonic,
        sleep: Sleep = asyncio.sleep,
    ):
        if tpm <= 0:
            raise ValueError("tpm must be positive")
        self.capacity = float(tpm) * burst_fraction
        self.rate = float(tpm) * (1.0 - burst_fraction) / 60.0
        self._clock = clock
        self._sleep = sleep
        self._tokens = self.capacity
        self._updated = clock()
        self._paused_until = 0.0
        self._lock = asyncio.Lock()

    @property
    def available(self) -> float:
        self._refill()
        return self._tokens

    def _refill(self) -> None:
        now = self._clock()
        self._tokens = min(self.capacity, self._tokens + (now - self._updated) * self.rate)
        self._updated = now

    async def acquire(self, n: float) -> float:
        """Wait until `n` tokens are available and take them. Returns the amount taken.

        A request larger than the bucket takes the whole bucket once it is full.
        """
        n = min(float(n), self.capacity)
        async with self._lock:
            while True:
                now = self._clock()
                if now < self._paused_until:
                    await self._sleep(self._paused_until - now)
                    continue
                self._refill()
                # The tolerance absorbs float rounding in the refill arithmetic.
                if self._tokens + _TOKEN_EPSILON >= n:
                    self._tokens -= n
                    return n
                await self._sleep(max((n - self._tokens) / self.rate, _MIN_WAIT))

    def reconcile(self, reserved: float, actual: float) -> None:
        """Settle a reservation against the tokens the call really used.

        The balance may go negative, which delays the next acquire.
        """
        self._refill()
        self._tokens = min(self.capacity, self._tokens + reserved - actual)

    def pause(self, seconds: float) -> None:
        """Admit nothing for `seconds` (the provider asked us to back off)."""
        self._paused_until = max(self._paused_until, self._clock() + seconds)


def _retry_after(exc: Exception) -> Optional[float]:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            return max(0.0, float(value) * scale)
        except ValueError:
            continue
    return None


def _total_tokens(response: Any) -> Optional[float]:
    usage = getattr(response, "usage", None)
    total = getattr(usage, "total_tokens", None)
    return float(total) if isinstance(total, (int, float)) else None


class _Endpoint:
    def __init__(self, gateway: "GatewayClient", kind: str, resolve: Callable[[Any], Any]):
        self._gateway = gateway
        self._kind = kind
        self._resolve = resolve

    async def create(self, **kwargs: Any) -> Any:
        return await self._gateway.call(self._kind, self._resolve(self._gateway.raw), kwargs)


class GatewayClient:
    def __init__(
        self,
        raw: Any,
        *,
        bucket: Optional[TokenBucket] = None,
        max_retries: Optional[int] = None,
        sleep: Sleep = asyncio.sleep,
    ):
        self.raw = raw
        self.bucket = bucket or TokenBucket(settings.llm_tpm_limit)
        self.max_retries = settings.llm_max_retries if max_retries is None else max_retries
        self.estimates = dict(INITIAL_ESTIMATES)
        self._sleep = sleep

        self.chat = SimpleNamespace(
            completions=_Endpoint(self, "chat", lambda raw: raw.chat.completions.create)
        )
        self.embeddings = _Endpoint(self, "embedding", lambda raw: raw.embeddings.create)

    def _backoff(self, attempt: int, exc: Exception) -> float:
        retry_after = _retry_after(exc)
        if retry_after is not None:
            return retry_after + random.uniform(0, min(1.0, 0.25 * retry_after + 0.1))
        return random.uniform(0.5, 1.0) * min(BACKOFF_CAP, BACKOFF_BASE * 2 ** attempt)

    def _observe(self, kind: str, actual: float) -> None:
        self.estimates[kind] += ESTIMATE_ALPHA * (actual - self.estimates[kind])

    async def call(self, kind: str, create: Callable[..., Awaitable[Any]], kwargs: dict) -> Any:
        headers = {**(kwargs.pop("extra_headers", None) or {}), "X-Tabular-Cell": current_cell.get() or ""}
        attempt = 0
        while True:
            reserved = await self.bucket.acquire(self.estimates[kind])
            try:
                response = await create(**kwargs, extra_headers=headers)
            except RETRYABLE as exc:
                retry_after = _retry_after(exc)
                if isinstance(exc, RateLimitError):
                    # Rejected requests aren't charged; hand the reservation back.
                    self.bucket.reconcile(reserved, 0)
                    if retry_after is not None:
                        self.bucket.pause(retry_after)
                if attempt >= self.max_retries:
                    raise
                delay = self._backoff(attempt, exc)
                attempt += 1
                _log.warning(
                    "%s call failed (%s), retry %d/%d in %.1fs",
                    kind, type(exc).__name__, attempt, self.max_retries, delay,
                )
                await self._sleep(delay)
                continue

            actual = _total_tokens(response)
            if actual is not None:
                self.bucket.reconcile(reserved, actual)
                self._observe(kind, actual)
            return response


def _new_raw_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url or None,
        max_retries=0,
        timeout=settings.llm_timeout,
    )


_client: Optional[GatewayClient] = None
_client_loop: Optional[asyncio.AbstractEventLoop] = None


def client() -> GatewayClient:
    """The process-wide gateway, rebuilt if the event loop it was made on is gone."""
    global _client, _client_loop
    try:
        loop: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if _client is None or (loop is not None and loop is not _client_loop):
        _client = GatewayClient(_new_raw_client())
        _client_loop = loop
    return _client


def reset_client() -> None:
    global _client, _client_loop
    _client = None
    _client_loop = None
