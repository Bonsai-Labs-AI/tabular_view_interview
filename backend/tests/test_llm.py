"""Tests for the LLM gateway (app.llm): token bucket, retries, headers, singleton.

Time is simulated: the bucket and the gateway take `clock`/`sleep` hooks, so
throttling and backoff are asserted exactly without real waiting.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import numpy as np
import openai
import pytest

from app import llm
from app.rag import embeddings

# Captured at import, before the autouse fixture stubs it out for each test.
_REAL_NEW_RAW_CLIENT = llm._new_raw_client


class FakeTime:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)


def _api_error(cls, status: int, headers: dict | None = None):
    request = httpx.Request("POST", "http://fake/v1/chat/completions")
    response = httpx.Response(status, headers=headers or {}, request=request)
    return cls(f"Error code: {status}", response=response, body=None)


def _ok(total_tokens: int | None = None):
    usage = SimpleNamespace(total_tokens=total_tokens) if total_tokens is not None else None
    return SimpleNamespace(choices=[], usage=usage)


class RawClient:
    """Raw-client stand-in: each create() pops the next outcome (exception or response)."""

    def __init__(self, outcomes: list):
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.embeddings = SimpleNamespace(create=self._create)

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _gateway(raw: RawClient, ft: FakeTime, *, tpm: int = 6_000_000, max_retries: int = 5) -> llm.GatewayClient:
    bucket = llm.TokenBucket(tpm, clock=ft.clock, sleep=ft.sleep)
    return llm.GatewayClient(raw, bucket=bucket, max_retries=max_retries, sleep=ft.sleep)


# ---------------------------------------------------------------------------
# TokenBucket
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_token_bucket_throttles_once_the_burst_is_spent():
    ft = FakeTime()
    bucket = llm.TokenBucket(6000, clock=ft.clock, sleep=ft.sleep)  # burst 600, refill 90/s

    await bucket.acquire(600)
    assert ft.sleeps == []

    await bucket.acquire(450)
    assert sum(ft.sleeps) == pytest.approx(5.0)


@pytest.mark.asyncio
async def test_token_bucket_never_exceeds_tpm_in_any_minute():
    ft = FakeTime()
    bucket = llm.TokenBucket(6000, clock=ft.clock, sleep=ft.sleep)
    admitted: list[tuple[float, int]] = []
    while ft.now < 1000.0 + 180:
        await bucket.acquire(100)
        admitted.append((ft.now, 100))

    for start, _ in admitted:
        in_window = sum(n for t, n in admitted if start <= t < start + 60)
        assert in_window <= 6000


@pytest.mark.asyncio
async def test_token_bucket_reconcile_charges_overruns_to_the_next_acquire():
    ft = FakeTime()
    bucket = llm.TokenBucket(6000, clock=ft.clock, sleep=ft.sleep)

    await bucket.acquire(600)
    bucket.reconcile(600, 1500)  # the call used 900 more than reserved
    assert bucket.available == pytest.approx(-900)

    await bucket.acquire(90)
    assert sum(ft.sleeps) == pytest.approx(11.0)


@pytest.mark.asyncio
async def test_token_bucket_reconcile_refunds_unused_tokens():
    ft = FakeTime()
    bucket = llm.TokenBucket(6000, clock=ft.clock, sleep=ft.sleep)

    await bucket.acquire(600)
    bucket.reconcile(600, 100)
    await bucket.acquire(500)
    assert ft.sleeps == []


@pytest.mark.asyncio
async def test_token_bucket_pause_blocks_acquire():
    ft = FakeTime()
    bucket = llm.TokenBucket(6000, clock=ft.clock, sleep=ft.sleep)

    bucket.pause(7.5)
    await bucket.acquire(1)
    assert sum(ft.sleeps) == pytest.approx(7.5)


@pytest.mark.asyncio
async def test_token_bucket_admits_oversized_requests_when_full():
    ft = FakeTime()
    bucket = llm.TokenBucket(6000, clock=ft.clock, sleep=ft.sleep)

    assert await bucket.acquire(10_000) == pytest.approx(600)
    assert ft.sleeps == []


# ---------------------------------------------------------------------------
# GatewayClient
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gateway_retries_429_honouring_retry_after():
    ft = FakeTime()
    raw = RawClient([
        _api_error(openai.RateLimitError, 429, {"retry-after": "3"}),
        _api_error(openai.RateLimitError, 429, {"retry-after": "3"}),
        _ok(),
    ])
    gateway = _gateway(raw, ft)

    response = await gateway.chat.completions.create(model="m", messages=[])

    assert response.choices == []
    assert len(raw.calls) == 3
    backoffs = ft.sleeps
    assert len(backoffs) == 2
    assert all(3.0 <= s <= 4.0 for s in backoffs)


@pytest.mark.asyncio
async def test_gateway_429_pauses_the_whole_bucket():
    ft = FakeTime()
    raw = RawClient([_api_error(openai.RateLimitError, 429, {"retry-after": "20"}), _ok()])
    gateway = _gateway(raw, ft)

    async def no_backoff(_seconds):
        await asyncio.sleep(0)

    gateway._sleep = no_backoff  # only the bucket's pause makes the retry wait

    await gateway.chat.completions.create(model="m", messages=[])
    assert sum(ft.sleeps) == pytest.approx(20.0)


@pytest.mark.asyncio
async def test_gateway_fails_fast_on_bad_request():
    ft = FakeTime()
    raw = RawClient([_api_error(openai.BadRequestError, 400)])
    gateway = _gateway(raw, ft)

    with pytest.raises(openai.BadRequestError):
        await gateway.chat.completions.create(model="m", messages=[])

    assert len(raw.calls) == 1
    assert ft.sleeps == []


@pytest.mark.asyncio
async def test_gateway_retries_server_and_connection_errors_with_capped_backoff():
    ft = FakeTime()
    request = httpx.Request("POST", "http://fake/v1/chat/completions")
    raw = RawClient([
        _api_error(openai.InternalServerError, 500),
        openai.APIConnectionError(request=request),
        openai.APITimeoutError(request=request),
        _ok(),
    ])
    gateway = _gateway(raw, ft)

    await gateway.chat.completions.create(model="m", messages=[])

    assert len(raw.calls) == 4
    assert len(ft.sleeps) == 3
    for attempt, delay in enumerate(ft.sleeps):
        ceiling = min(llm.BACKOFF_CAP, llm.BACKOFF_BASE * 2 ** attempt)
        assert 0.5 * ceiling <= delay <= ceiling


@pytest.mark.asyncio
async def test_gateway_gives_up_after_max_retries():
    ft = FakeTime()
    raw = RawClient([_api_error(openai.InternalServerError, 500) for _ in range(3)])
    gateway = _gateway(raw, ft, max_retries=2)

    with pytest.raises(openai.InternalServerError):
        await gateway.chat.completions.create(model="m", messages=[])
    assert len(raw.calls) == 3


@pytest.mark.asyncio
async def test_gateway_tags_calls_with_the_current_cell():
    ft = FakeTime()
    raw = RawClient([_ok(), _ok()])
    gateway = _gateway(raw, ft)

    await gateway.chat.completions.create(model="m", messages=[], extra_headers={"X-Other": "1"})
    token = llm.current_cell.set("cell-42")
    try:
        await gateway.embeddings.create(model="e", input=["x"])
    finally:
        llm.current_cell.reset(token)

    assert raw.calls[0]["extra_headers"] == {"X-Other": "1", "X-Tabular-Cell": ""}
    assert raw.calls[1]["extra_headers"] == {"X-Tabular-Cell": "cell-42"}


@pytest.mark.asyncio
async def test_gateway_learns_estimates_from_usage():
    ft = FakeTime()
    raw = RawClient([_ok(total_tokens=10_000), _ok(total_tokens=100)])
    gateway = _gateway(raw, ft)

    await gateway.chat.completions.create(model="m", messages=[])
    await gateway.embeddings.create(model="e", input=["x"])

    assert gateway.estimates["chat"] == pytest.approx(4000 + llm.ESTIMATE_ALPHA * 6000)
    assert gateway.estimates["embedding"] == pytest.approx(500 - llm.ESTIMATE_ALPHA * 400)


# ---------------------------------------------------------------------------
# Process singleton and callers
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_client_is_a_singleton_built_from_new_raw_client(monkeypatch):
    built: list[RawClient] = []

    def factory():
        built.append(RawClient([]))
        return built[-1]

    monkeypatch.setattr(llm, "_new_raw_client", factory)
    llm.reset_client()

    assert llm.client() is llm.client()
    assert len(built) == 1
    assert llm.client().raw is built[0]


def test_raw_client_has_no_sdk_retries(monkeypatch):
    monkeypatch.setattr(llm.settings, "openai_api_key", "sk-test")
    monkeypatch.setattr(llm.settings, "openai_base_url", "http://127.0.0.1:9/v1")
    monkeypatch.setattr(llm.settings, "llm_timeout", 12.0)

    raw = _REAL_NEW_RAW_CLIENT()

    assert raw.max_retries == 0
    assert str(raw.base_url).startswith("http://127.0.0.1:9/v1")
    assert raw.timeout == 12.0


@pytest.mark.asyncio
async def test_embed_texts_goes_through_the_gateway(monkeypatch):
    vectors = [[3.0, 4.0] + [0.0] * (embeddings.EMBEDDING_DIM - 2)]
    raw = RawClient([SimpleNamespace(data=[SimpleNamespace(embedding=vectors[0])],
                                     usage=SimpleNamespace(total_tokens=5))])
    monkeypatch.setattr(llm, "_new_raw_client", lambda: raw)
    llm.reset_client()

    arr = await embeddings.embed_texts(["hello"])

    assert arr.shape == (1, embeddings.EMBEDDING_DIM)
    assert np.allclose(arr[0, :2], [0.6, 0.8])
    assert raw.calls[0]["model"] == embeddings.EMBEDDING_MODEL
    assert "X-Tabular-Cell" in raw.calls[0]["extra_headers"]
