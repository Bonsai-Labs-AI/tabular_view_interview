"""OpenAI-compatible fake LLM server for chaos runs.

Speaks enough of the Chat Completions and Embeddings APIs for the cell worker,
the RAG index build and the gateway to run unmodified against it:

- A doc-subagent conversation searches `turns - 1` times, then submits
  findings that cite the chunk_ids it was shown.
- A synthesis call (tool_choice forcing `submit_answer`) answers with
  citations taken from the evidence list in its prompt.
- A column-proposal call (tool_choice forcing `propose_columns`) returns a
  fixed set of arbitrator-research columns.
- Embeddings are deterministic unit vectors derived from the input text.

Latency and reported token usage come from a profile, optionally overridden
per column by regex rules. A global sliding 60s window enforces the profile's
TPM (and RPM) limits with OpenAI-shaped 429s, and `fail_rate` injects 500s.
Every request lands in a ledger the harness reads through the admin API:

    POST /_admin/profile   replace the profile
    POST /_admin/reset     clear the ledger, windows and counters
    GET  /_admin/ledger    ?since=<epoch seconds> filters on t_start
    GET  /_admin/stats     {requests, rejected_429, failed_500, peak_tpm_60s}

    uvicorn app.chaos.fake_llm:app --port 8900

The starting profile can be given as JSON in FAKE_LLM_PROFILE (the demo
overlay, docker-compose.demo.yml, uses this to slow cells down to watch).

All state lives in this process and is only touched between awaits, so
concurrent requests on the event loop see consistent windows.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import random
import re
import time
import uuid
from collections import deque
from functools import lru_cache
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

EMBEDDING_DIM = 1536
WINDOW_SECONDS = 60.0
QUOTE_CHARS = 80
CELL_HEADER = "x-tabular-cell"

_COLUMN_RE = re.compile(r"^Column: (.+?) \(", re.MULTILINE)
_ARBITRATOR_RE = re.compile(r"^Arbitrator: (.+?)\s*$", re.MULTILINE)
_CHUNK_ID_RE = re.compile(r"chunk_id=(\S+)")

PROPOSED_COLUMNS = [
    {"name": "Nationality", "output_type": "short_text", "required_evidence": True,
     "description": "Nationality or nationalities held by the arbitrator."},
    {"name": "Sector Expertise", "output_type": "list", "required_evidence": True,
     "description": "Industries and subject areas the arbitrator has decided disputes in."},
    {"name": "Times Appointed by Claimants", "output_type": "number", "required_evidence": True,
     "description": "Number of known appointments made by the claimant side."},
    {"name": "Has Dissented", "output_type": "boolean", "required_evidence": True,
     "description": "Whether the arbitrator has issued a dissenting opinion in a published award."},
    {"name": "Potential Conflicts", "output_type": "long_text", "required_evidence": True,
     "description": "Relationships with parties, counsel or firms that could raise a conflict."},
]


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------

def _check_range(v: tuple[float, float]) -> tuple[float, float]:
    lo, hi = v
    if lo < 0 or hi < lo:
        raise ValueError("expected [min, max] with 0 <= min <= max")
    return v


class TurnProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turns: int = Field(4, ge=1)
    turn_latency_ms: tuple[float, float] = (300.0, 600.0)
    synthesis_latency_ms: tuple[float, float] = (300.0, 600.0)
    prompt_tokens_per_turn: int = Field(5000, ge=0)
    synthesis_prompt_tokens: int = Field(8000, ge=0)
    completion_tokens: int = Field(300, ge=0)

    @field_validator("turn_latency_ms", "synthesis_latency_ms")
    @classmethod
    def _range(cls, v: tuple[float, float]) -> tuple[float, float]:
        return _check_range(v)


class ProfileRule(BaseModel):
    """Overrides for columns whose name matches `match_column` (re.search)."""

    model_config = ConfigDict(extra="forbid")

    match_column: str
    turns: Optional[int] = Field(None, ge=1)
    turn_latency_ms: Optional[tuple[float, float]] = None
    synthesis_latency_ms: Optional[tuple[float, float]] = None
    prompt_tokens_per_turn: Optional[int] = Field(None, ge=0)
    synthesis_prompt_tokens: Optional[int] = Field(None, ge=0)
    completion_tokens: Optional[int] = Field(None, ge=0)

    @field_validator("match_column")
    @classmethod
    def _compiles(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as exc:
            raise ValueError(f"invalid regex: {exc}") from exc
        return v

    @field_validator("turn_latency_ms", "synthesis_latency_ms")
    @classmethod
    def _range(cls, v: Optional[tuple[float, float]]) -> Optional[tuple[float, float]]:
        return None if v is None else _check_range(v)


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tpm_limit: Optional[int] = Field(None, ge=1)
    rpm_limit: Optional[int] = Field(None, ge=1)
    fail_rate: float = Field(0.0, ge=0.0, le=1.0)
    seed: Optional[int] = None
    default: TurnProfile = Field(default_factory=TurnProfile)
    rules: list[ProfileRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def _rules_resolve(self) -> Profile:
        for rule in self.rules:
            self._merge(rule)
        return self

    def _merge(self, rule: ProfileRule) -> TurnProfile:
        overrides = rule.model_dump(exclude_none=True, exclude={"match_column"})
        return TurnProfile.model_validate({**self.default.model_dump(), **overrides})

    def for_column(self, column: Optional[str]) -> TurnProfile:
        if column is not None:
            for rule in self.rules:
                if re.search(rule.match_column, column):
                    return self._merge(rule)
        return self.default


# ---------------------------------------------------------------------------
# Sliding-window limits and ledger
# ---------------------------------------------------------------------------

def _now() -> float:
    return time.time()


class SlidingWindow:
    """Sum of amounts admitted in the last WINDOW_SECONDS."""

    def __init__(self) -> None:
        self._events: deque[tuple[float, int]] = deque()
        self.total = 0

    def prune(self, now: float) -> None:
        cutoff = now - WINDOW_SECONDS
        while self._events and self._events[0][0] <= cutoff:
            self.total -= self._events.popleft()[1]

    def add(self, now: float, amount: int) -> None:
        self._events.append((now, amount))
        self.total += amount

    def retry_after(self, now: float, limit: int, requested: int) -> float:
        """Seconds until `requested` fits under `limit` as old entries expire."""
        if requested > limit:
            return WINDOW_SECONDS
        excess = self.total + requested - limit
        freed = 0
        for t, amount in self._events:
            freed += amount
            if freed >= excess:
                return max(0.0, t + WINDOW_SECONDS - now)
        return WINDOW_SECONDS


class FakeState:
    def __init__(self) -> None:
        self.profile = Profile()
        self.rng = random.Random()
        self.reset()

    def reset(self) -> None:
        self.tokens = SlidingWindow()
        self.requests = SlidingWindow()
        self.ledger: list[dict[str, Any]] = []
        self.request_count = 0
        self.rejected_429 = 0
        self.failed_500 = 0
        self.peak_tpm = 0
        self._next_id = 0

    def set_profile(self, profile: Profile) -> None:
        self.profile = profile
        self.rng = random.Random(profile.seed)

    def record(self, entry: dict[str, Any]) -> None:
        self._next_id += 1
        self.ledger.append({"id": self._next_id, **entry})

    def admit(self, model: str, prompt_tokens: int, completion_tokens: int) -> Optional[JSONResponse]:
        """Count the request against the windows, or return the 429 to send.

        Runs without awaiting, so check-and-add is atomic on the event loop.
        """
        now = _now()
        self.tokens.prune(now)
        self.requests.prune(now)
        requested = prompt_tokens + completion_tokens
        p = self.profile
        if p.rpm_limit is not None and self.requests.total + 1 > p.rpm_limit:
            wait = self.requests.retry_after(now, p.rpm_limit, 1)
            return _rate_limited(model, "requests per min (RPM)", "requests",
                                 p.rpm_limit, self.requests.total, 1, wait)
        if p.tpm_limit is not None and self.tokens.total + requested > p.tpm_limit:
            wait = self.tokens.retry_after(now, p.tpm_limit, requested)
            return _rate_limited(model, "tokens per min (TPM)", "tokens",
                                 p.tpm_limit, self.tokens.total, requested, wait)
        self.requests.add(now, 1)
        self.tokens.add(now, requested)
        self.peak_tpm = max(self.peak_tpm, self.tokens.total)
        return None

    def stats(self) -> dict[str, Any]:
        return {
            "requests": self.request_count,
            "rejected_429": self.rejected_429,
            "failed_500": self.failed_500,
            "peak_tpm_60s": self.peak_tpm,
        }


def _rate_limited(
    model: str, what: str, kind: str, limit: int, used: int, requested: int, wait: float,
) -> JSONResponse:
    message = (
        f"Rate limit reached for {model} on {what}: "
        f"Limit {limit}, Used {used}, Requested {requested}."
    )
    return JSONResponse(
        status_code=429,
        headers={"retry-after": str(max(1, math.ceil(wait)))},
        content={"error": {"message": message, "type": kind, "param": None,
                           "code": "rate_limit_exceeded"}},
    )


def _server_error() -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"error": {
            "message": "The server had an error while processing your request. Sorry about that!",
            "type": "server_error", "param": None, "code": None,
        }},
    )


def _bad_request(message: str) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"error": {"message": message, "type": "invalid_request_error",
                           "param": None, "code": None}},
    )


# ---------------------------------------------------------------------------
# Prompt parsing
# ---------------------------------------------------------------------------

def _text(content: Any) -> str:
    """Flatten a message `content` (string or list of parts) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    return str(content)


def _user_text(messages: list[dict]) -> str:
    return "\n".join(_text(m.get("content")) for m in messages if m.get("role") == "user")


def _tool_names(tools: Any) -> set[str]:
    names: set[str] = set()
    for tool in tools or []:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            names.add(fn["name"])
    return names


def _forced_tool(tool_choice: Any) -> Optional[str]:
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        if isinstance(fn, dict):
            return fn.get("name")
    return None


def _match(pattern: re.Pattern[str], text: str) -> Optional[str]:
    m = pattern.search(text)
    return m.group(1).strip() if m else None


def _chunks_in_tool_results(messages: list[dict]) -> list[tuple[str, str]]:
    """(chunk_id, quote) for each distinct chunk shown in tool results.

    The quote is the first QUOTE_CHARS of the line after the `chunk_id=`
    header, which is where search results put the chunk text.
    """
    seen: dict[str, str] = {}
    for m in messages:
        if m.get("role") != "tool":
            continue
        lines = _text(m.get("content")).splitlines()
        for i, line in enumerate(lines):
            for chunk_id in _CHUNK_ID_RE.findall(line):
                if chunk_id in seen:
                    continue
                body = ""
                for nxt in lines[i + 1:]:
                    if "chunk_id=" in nxt or nxt.strip() == "---":
                        break
                    if nxt.strip():
                        body = nxt.strip()
                        break
                seen[chunk_id] = body[:QUOTE_CHARS].rstrip()
    return list(seen.items())


def _evidence_citations(user_text: str) -> list[dict[str, str]]:
    """Citations for the evidence list of a synthesis prompt.

    Evidence lines look like `- chunk_id=<id> <citation>`, optionally followed
    by an indented `"quote"` line.
    """
    citations: list[dict[str, str]] = []
    seen: set[str] = set()
    lines = user_text.splitlines()
    for i, line in enumerate(lines):
        for chunk_id in _CHUNK_ID_RE.findall(line):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            quote = ""
            if i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if len(nxt) >= 2 and nxt.startswith('"') and nxt.endswith('"'):
                    quote = nxt[1:-1]
            citations.append({"chunk_id": chunk_id, "quote": quote})
    return citations


# ---------------------------------------------------------------------------
# Response builders
# ---------------------------------------------------------------------------

def _tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _completion(
    model: str,
    *,
    content: Optional[str] = None,
    tool_calls: Optional[list[dict[str, Any]]] = None,
    prompt_tokens: int,
    completion_tokens: int,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content, "refusal": None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "logprobs": None,
            "finish_reason": "tool_calls" if tool_calls else "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "system_fingerprint": "fp_fake",
    }


@lru_cache(maxsize=8192)
def _unit_vector(text: str, dim: int) -> bytes:
    seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
    vec = np.random.default_rng(seed).standard_normal(dim)
    vec /= np.linalg.norm(vec)
    return vec.astype("<f4").tobytes()


def _embedding_inputs(raw: Any) -> list[str]:
    """Normalise `input` (string, list of strings, or token arrays) to text."""
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list):
        if raw and all(isinstance(x, int) for x in raw):
            return [" ".join(map(str, raw))]
        return [x if isinstance(x, str) else " ".join(map(str, x)) for x in raw]
    raise ValueError("'input' must be a string or an array")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

state = FakeState()
if os.environ.get("FAKE_LLM_PROFILE"):
    state.set_profile(Profile.model_validate_json(os.environ["FAKE_LLM_PROFILE"]))
app = FastAPI(title="Fake OpenAI")


async def _serve(
    *,
    model: str,
    cell_id: Optional[str],
    kind: str,
    turn: Optional[int],
    column: Optional[str],
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: tuple[float, float],
    body: dict[str, Any],
) -> JSONResponse:
    """Admit, wait out the simulated latency, and log the call."""
    t_start = _now()
    entry: dict[str, Any] = {
        "t_start": t_start, "t_end": t_start, "cell_id": cell_id, "kind": kind,
        "turn": turn, "column": column, "model": model, "status": 200,
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
    }
    state.request_count += 1

    if state.rng.random() < state.profile.fail_rate:
        state.failed_500 += 1
        state.record({**entry, "status": 500})
        return _server_error()

    rejection = state.admit(model, prompt_tokens, completion_tokens)
    if rejection is not None:
        state.rejected_429 += 1
        state.record({**entry, "status": 429})
        return rejection

    # 499 (client closed request) sticks if the handler is torn down mid-sleep.
    entry["status"] = 499
    try:
        lo, hi = latency_ms
        delay = state.rng.uniform(lo, hi) / 1000.0
        if delay > 0:
            await asyncio.sleep(delay)
        entry["status"] = 200
    finally:
        entry["t_end"] = _now()
        state.record(entry)
    return JSONResponse(body)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> JSONResponse:
    try:
        req = await request.json()
    except ValueError:
        return _bad_request("Request body is not valid JSON.")
    if not isinstance(req, dict) or not isinstance(req.get("messages"), list):
        return _bad_request("'messages' is required.")

    model = str(req.get("model") or "fake")
    messages: list[dict] = [m for m in req["messages"] if isinstance(m, dict)]
    user_text = _user_text(messages)
    column = _match(_COLUMN_RE, user_text)
    arbitrator = _match(_ARBITRATOR_RE, user_text)
    prof = state.profile.for_column(column)
    tools = _tool_names(req.get("tools"))
    common = {"model": model, "cell_id": request.headers.get(CELL_HEADER) or None, "column": column}

    if _forced_tool(req.get("tool_choice")) == "submit_answer":
        citations = _evidence_citations(user_text)
        args = {
            "answer": f"Fake answer: {column or 'unknown column'} for {arbitrator or 'unknown arbitrator'}",
            "confidence": "medium",
            "reasoning": f"Synthesized from {len(citations)} evidence chunk(s).",
            "citations": citations,
        }
        body = _completion(
            model, tool_calls=[_tool_call("submit_answer", args)],
            prompt_tokens=prof.synthesis_prompt_tokens, completion_tokens=prof.completion_tokens,
        )
        return await _serve(
            **common, kind="synthesis", turn=None,
            prompt_tokens=prof.synthesis_prompt_tokens, completion_tokens=prof.completion_tokens,
            latency_ms=prof.synthesis_latency_ms, body=body,
        )

    if _forced_tool(req.get("tool_choice")) == "propose_columns":
        body = _completion(
            model, tool_calls=[_tool_call("propose_columns", {"columns": PROPOSED_COLUMNS})],
            prompt_tokens=prof.prompt_tokens_per_turn, completion_tokens=prof.completion_tokens,
        )
        return await _serve(
            **common, kind="other", turn=None,
            prompt_tokens=prof.prompt_tokens_per_turn, completion_tokens=prof.completion_tokens,
            latency_ms=prof.synthesis_latency_ms, body=body,
        )

    if tools & {"semantic_search", "submit_findings"}:
        turn = sum(1 for m in messages if m.get("role") == "assistant")
        if turn < prof.turns - 1:
            call = _tool_call("semantic_search", {"query": f"{column or 'research'} {turn}", "k": 5})
        else:
            chunks = _chunks_in_tool_results(messages)
            call = _tool_call("submit_findings", {
                "summary": f"Found {len(chunks)} relevant passage(s) on {column or 'the question'}.",
                "evidence": [{"chunk_id": cid, "quote": quote} for cid, quote in chunks],
            })
        prompt_tokens = prof.prompt_tokens_per_turn * (turn + 1)
        body = _completion(
            model, tool_calls=[call],
            prompt_tokens=prompt_tokens, completion_tokens=prof.completion_tokens,
        )
        return await _serve(
            **common, kind="subagent", turn=turn,
            prompt_tokens=prompt_tokens, completion_tokens=prof.completion_tokens,
            latency_ms=prof.turn_latency_ms, body=body,
        )

    prompt_text = "\n".join(_text(m.get("content")) for m in messages)
    prompt_tokens = max(1, math.ceil(len(prompt_text) / 4))
    body = _completion(
        model, content="This is a fake reply.",
        prompt_tokens=prompt_tokens, completion_tokens=prof.completion_tokens,
    )
    return await _serve(
        **common, kind="other", turn=None,
        prompt_tokens=prompt_tokens, completion_tokens=prof.completion_tokens,
        latency_ms=prof.turn_latency_ms, body=body,
    )


@app.post("/v1/embeddings")
async def embeddings(request: Request) -> JSONResponse:
    try:
        req = await request.json()
        texts = _embedding_inputs(req.get("input"))
    except (ValueError, AttributeError) as exc:
        return _bad_request(f"Invalid embeddings request: {exc}")

    model = str(req.get("model") or "fake-embedding")
    dim = int(req.get("dimensions") or EMBEDDING_DIM)
    as_base64 = req.get("encoding_format") == "base64"
    data = []
    for i, text in enumerate(texts):
        raw = _unit_vector(text, dim)
        vector: Any = (
            base64.b64encode(raw).decode("ascii") if as_base64
            else np.frombuffer(raw, dtype="<f4").tolist()
        )
        data.append({"object": "embedding", "index": i, "embedding": vector})
    prompt_tokens = sum(math.ceil(len(t) / 4) for t in texts)
    body = {
        "object": "list",
        "data": data,
        "model": model,
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
    }
    return await _serve(
        model=model, cell_id=request.headers.get(CELL_HEADER) or None,
        kind="embedding", turn=None, column=None,
        prompt_tokens=prompt_tokens, completion_tokens=0,
        latency_ms=(0.0, 0.0), body=body,
    )


@app.get("/_admin/profile")
async def get_profile() -> dict[str, Any]:
    return state.profile.model_dump()


@app.post("/_admin/profile")
async def set_profile(profile: Profile) -> dict[str, Any]:
    state.set_profile(profile)
    return state.profile.model_dump()


@app.post("/_admin/reset")
async def reset() -> dict[str, str]:
    state.reset()
    return {"status": "reset"}


@app.get("/_admin/ledger")
async def ledger(since: Optional[float] = None) -> list[dict[str, Any]]:
    entries = state.ledger if since is None else [e for e in state.ledger if e["t_start"] >= since]
    return sorted(entries, key=lambda e: (e["t_start"], e["id"]))


@app.get("/_admin/stats")
async def stats() -> dict[str, Any]:
    return state.stats()


@app.get("/_admin/health")
async def health() -> dict[str, bool]:
    return {"ok": True}
