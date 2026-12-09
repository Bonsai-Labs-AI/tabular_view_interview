"""Tests for the fake OpenAI server, driven through the real openai SDK."""
from __future__ import annotations

import asyncio
import json
import math

import httpx
import numpy as np
import openai
import pytest
import pytest_asyncio
from openai import AsyncOpenAI

from app.chaos import fake_llm


FAST = {"turn_latency_ms": [0, 0], "synthesis_latency_ms": [0, 0]}

_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "semantic_search",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
    },
}
_FINDINGS_TOOL = {
    "type": "function",
    "function": {"name": "submit_findings", "parameters": {"type": "object", "properties": {}}},
}
_ANSWER_TOOL = {
    "type": "function",
    "function": {"name": "submit_answer", "parameters": {"type": "object", "properties": {}}},
}


def _subagent_user(column: str = "Nationality") -> str:
    return (
        "Research goal: pick a chair\n"
        "Arbitrator: Dr. Amara Okonkwo\n"
        f"Column: {column} (short_text) - Where the arbitrator is from\n\n"
        "Use semantic_search ..."
    )


def _search_result(turn: int) -> str:
    return "\n\n---\n\n".join(
        f"[{i}] chunk_id=cv.md#{turn * 10 + i} **cv.md, p. 1** (score=0.500)\n"
        f"Chunk {turn}-{i} text line that is long enough to be cut at eighty characters, "
        "and then some more words.\nSecond line."
        for i in range(1, 3)
    )


@pytest_asyncio.fixture
async def admin():
    fake_llm.state.set_profile(fake_llm.Profile())
    fake_llm.state.reset()
    transport = httpx.ASGITransport(app=fake_llm.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://fake") as c:
        r = await c.post("/_admin/profile", json={"default": FAST})
        assert r.status_code == 200
        yield c
    fake_llm.state.set_profile(fake_llm.Profile())
    fake_llm.state.reset()


@pytest_asyncio.fixture
async def oai(admin):
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_llm.app))
    client = AsyncOpenAI(
        base_url="http://fake/v1", api_key="fake", max_retries=0, http_client=http,
    )
    yield client
    await client.close()


async def _chat(oai: AsyncOpenAI, messages: list, *, cell: str = "cell-1", **kw):
    return await oai.chat.completions.create(
        model="fake-terra",
        messages=messages,
        extra_headers={"X-Tabular-Cell": cell},
        **kw,
    )


async def test_subagent_conversation_searches_then_submits_findings(oai, admin):
    messages: list = [
        {"role": "system", "content": "You are a document analysis specialist."},
        {"role": "user", "content": _subagent_user()},
    ]
    tools = [_SEARCH_TOOL, _FINDINGS_TOOL]

    for turn in range(3):
        resp = await _chat(oai, messages, tools=tools)
        msg = resp.choices[0].message
        assert resp.choices[0].finish_reason == "tool_calls"
        assert resp.usage.prompt_tokens == 5000 * (turn + 1)
        assert resp.usage.completion_tokens == 300
        (tc,) = msg.tool_calls
        assert tc.function.name == "semantic_search"
        assert json.loads(tc.function.arguments) == {"query": f"Nationality {turn}", "k": 5}
        messages.append(msg)
        messages.append({"role": "tool", "tool_call_id": tc.id, "content": _search_result(turn)})

    resp = await _chat(oai, messages, tools=tools)
    (tc,) = resp.choices[0].message.tool_calls
    assert tc.function.name == "submit_findings"
    args = json.loads(tc.function.arguments)
    assert args["summary"]
    ids = [e["chunk_id"] for e in args["evidence"]]
    assert ids == ["cv.md#1", "cv.md#2", "cv.md#11", "cv.md#12", "cv.md#21", "cv.md#22"]
    first = args["evidence"][0]["quote"]
    assert len(first) <= 80
    assert first.startswith("Chunk 0-1 text line")
    assert first in _search_result(0)

    ledger = (await admin.get("/_admin/ledger")).json()
    assert [(e["kind"], e["turn"], e["status"], e["cell_id"]) for e in ledger] == [
        ("subagent", t, 200, "cell-1") for t in range(4)
    ]
    assert [e["prompt_tokens"] for e in ledger] == [5000, 10000, 15000, 20000]
    assert all(e["t_end"] >= e["t_start"] for e in ledger)


async def test_forced_submit_answer_cites_evidence(oai):
    user = (
        "Arbitrator: Dr. Amara Okonkwo\n"
        "Column: Nationality (short_text) - Where from\n\n"
        "Document findings: something\n\n"
        "Evidence:\n"
        "- chunk_id=cv.md#3 cv.md, p. 1\n"
        '  "Born in Lagos"\n'
        "- chunk_id=award.md#7 award.md, ¶ 12\n\n"
        "Call submit_answer with the final answer."
    )
    resp = await _chat(
        oai,
        [{"role": "system", "content": "You synthesize."}, {"role": "user", "content": user}],
        tools=[_ANSWER_TOOL],
        tool_choice={"type": "function", "function": {"name": "submit_answer"}},
    )
    (tc,) = resp.choices[0].message.tool_calls
    assert tc.function.name == "submit_answer"
    args = json.loads(tc.function.arguments)
    assert args["answer"] == "Fake answer: Nationality for Dr. Amara Okonkwo"
    assert args["confidence"] == "medium"
    assert args["reasoning"]
    assert args["citations"] == [
        {"chunk_id": "cv.md#3", "quote": "Born in Lagos"},
        {"chunk_id": "award.md#7", "quote": ""},
    ]
    assert resp.usage.prompt_tokens == 8000
    assert resp.usage.total_tokens == 8300


async def test_profile_rule_overrides_default_and_plain_reply(oai, admin):
    r = await admin.post("/_admin/profile", json={
        "default": FAST,
        "rules": [{"match_column": "^Slow", "turns": 2, "prompt_tokens_per_turn": 100}],
    })
    assert r.status_code == 200

    messages = [{"role": "user", "content": _subagent_user("Slow column")}]
    tools = [_SEARCH_TOOL, _FINDINGS_TOOL]
    resp = await _chat(oai, messages, tools=tools)
    assert resp.choices[0].message.tool_calls[0].function.name == "semantic_search"
    assert resp.usage.prompt_tokens == 100
    messages += [resp.choices[0].message]
    resp = await _chat(oai, messages, tools=tools)
    tc = resp.choices[0].message.tool_calls[0]
    assert tc.function.name == "submit_findings"
    assert json.loads(tc.function.arguments)["evidence"] == []

    resp = await _chat(oai, [{"role": "user", "content": _subagent_user("Fast column")}], tools=tools)
    assert resp.usage.prompt_tokens == 5000

    resp = await _chat(oai, [{"role": "user", "content": "Propose some columns."}])
    assert resp.choices[0].message.content
    assert not resp.choices[0].message.tool_calls
    assert resp.choices[0].finish_reason == "stop"

    bad = await admin.post("/_admin/profile", json={"rules": [{"match_column": "(", "turns": 2}]})
    assert bad.status_code == 422


async def test_forced_propose_columns_returns_fixed_columns(oai):
    tool = {
        "type": "function",
        "function": {"name": "propose_columns", "parameters": {"type": "object", "properties": {}}},
    }
    resp = await _chat(
        oai, [{"role": "user", "content": "Research goal: pick a chair"}],
        tools=[tool], tool_choice={"type": "function", "function": {"name": "propose_columns"}},
    )
    tc = resp.choices[0].message.tool_calls[0]
    assert tc.function.name == "propose_columns"
    assert json.loads(tc.function.arguments)["columns"] == fake_llm.PROPOSED_COLUMNS


async def test_embeddings_are_deterministic_unit_vectors(oai, admin):
    texts = ["alpha", "beta beta beta", "alpha"]
    resp = await oai.embeddings.create(model="text-embedding-3-small", input=texts)
    vecs = [np.array(d.embedding) for d in resp.data]
    assert [len(v) for v in vecs] == [1536] * 3
    for v in vecs:
        assert math.isclose(float(np.linalg.norm(v)), 1.0, rel_tol=1e-5)
    assert np.allclose(vecs[0], vecs[2])
    assert not np.allclose(vecs[0], vecs[1])
    assert resp.usage.prompt_tokens == sum(math.ceil(len(t) / 4) for t in texts)

    as_float = await oai.embeddings.create(
        model="text-embedding-3-small", input="alpha", encoding_format="float",
    )
    assert np.allclose(np.array(as_float.data[0].embedding), vecs[0], atol=1e-6)

    ledger = (await admin.get("/_admin/ledger")).json()
    assert [e["kind"] for e in ledger] == ["embedding", "embedding"]
    assert ledger[0]["completion_tokens"] == 0


async def test_tpm_limit_returns_openai_429_with_retry_after(oai, admin):
    await admin.post("/_admin/profile", json={"tpm_limit": 6000, "default": FAST})
    messages = [{"role": "user", "content": _subagent_user()}]
    tools = [_SEARCH_TOOL, _FINDINGS_TOOL]

    await _chat(oai, messages, tools=tools)
    with pytest.raises(openai.RateLimitError) as exc_info:
        await _chat(oai, messages, tools=tools, cell="cell-2")

    err = exc_info.value
    retry_after = int(err.response.headers["retry-after"])
    assert 1 <= retry_after <= 60
    assert err.code == "rate_limit_exceeded"
    assert err.body["type"] == "tokens"
    assert err.body["message"] == (
        "Rate limit reached for fake-terra on tokens per min (TPM): "
        "Limit 6000, Used 5300, Requested 5300."
    )

    stats = (await admin.get("/_admin/stats")).json()
    assert stats["requests"] == 2
    assert stats["rejected_429"] == 1
    assert stats["peak_tpm_60s"] == 5300

    ledger = (await admin.get("/_admin/ledger")).json()
    assert [(e["cell_id"], e["status"]) for e in ledger] == [("cell-1", 200), ("cell-2", 429)]


async def test_sliding_window_expires_and_reports_wait(admin, monkeypatch):
    clock = {"t": 1000.0}
    monkeypatch.setattr(fake_llm, "_now", lambda: clock["t"])
    await admin.post("/_admin/profile", json={"tpm_limit": 10_000, "default": FAST})
    body = {
        "model": "fake-terra",
        "messages": [{"role": "user", "content": _subagent_user()}],
        "tools": [_SEARCH_TOOL],
    }

    assert (await admin.post("/v1/chat/completions", json=body)).status_code == 200
    clock["t"] = 1030.0
    r = await admin.post("/v1/chat/completions", json=body)
    assert r.status_code == 429
    assert r.headers["retry-after"] == "30"

    clock["t"] = 1059.5
    r = await admin.post("/v1/chat/completions", json=body)
    assert r.headers["retry-after"] == "1"

    clock["t"] = 1060.0
    assert (await admin.post("/v1/chat/completions", json=body)).status_code == 200

    ledger = (await admin.get("/_admin/ledger", params={"since": 1030.0})).json()
    assert [e["status"] for e in ledger] == [429, 429, 200]
    stats = (await admin.get("/_admin/stats")).json()
    assert stats == {"requests": 4, "rejected_429": 2, "failed_500": 0, "peak_tpm_60s": 5300}


async def test_rpm_limit(admin):
    await admin.post("/_admin/profile", json={"rpm_limit": 2, "default": FAST})
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    codes = [(await admin.post("/v1/chat/completions", json=body)).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    r = await admin.post("/v1/chat/completions", json=body)
    assert r.json()["error"]["type"] == "requests"
    assert "requests per min (RPM)" in r.json()["error"]["message"]


async def test_concurrent_requests_never_exceed_limit(oai, admin):
    await admin.post("/_admin/profile", json={
        "tpm_limit": 3 * 5300, "default": {"turn_latency_ms": [5, 20]},
    })
    messages = [{"role": "user", "content": _subagent_user()}]

    async def one(i: int) -> int:
        try:
            await _chat(oai, messages, tools=[_SEARCH_TOOL], cell=f"c{i}")
            return 200
        except openai.RateLimitError:
            return 429

    codes = await asyncio.gather(*(one(i) for i in range(10)))
    assert codes.count(200) == 3
    assert codes.count(429) == 7
    stats = (await admin.get("/_admin/stats")).json()
    assert stats["peak_tpm_60s"] == 3 * 5300


async def test_fail_rate_returns_500(oai, admin):
    await admin.post("/_admin/profile", json={"fail_rate": 1.0, "default": FAST})
    with pytest.raises(openai.InternalServerError) as exc_info:
        await _chat(oai, [{"role": "user", "content": "hi"}])
    assert exc_info.value.body["type"] == "server_error"
    stats = (await admin.get("/_admin/stats")).json()
    assert stats["failed_500"] == 1
    assert (await admin.get("/_admin/ledger")).json()[0]["status"] == 500


async def test_reset_clears_ledger_and_windows(oai, admin):
    await admin.post("/_admin/profile", json={"tpm_limit": 6000, "default": FAST})
    messages = [{"role": "user", "content": _subagent_user()}]
    await _chat(oai, messages, tools=[_SEARCH_TOOL])
    assert (await admin.post("/_admin/reset")).status_code == 200

    assert (await admin.get("/_admin/ledger")).json() == []
    assert (await admin.get("/_admin/stats")).json() == {
        "requests": 0, "rejected_429": 0, "failed_500": 0, "peak_tpm_60s": 0,
    }
    await _chat(oai, messages, tools=[_SEARCH_TOOL])
    assert (await admin.get("/_admin/profile")).json()["tpm_limit"] == 6000
