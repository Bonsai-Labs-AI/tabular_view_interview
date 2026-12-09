"""SSE parsing and the replica client's resume-from-Last-Event-ID behaviour."""
from __future__ import annotations

import asyncio
import json

import httpx

from app.chaos.replica import ReceivedEvent, Replica, SSEParser, apply_events, parse_sse


def _frame(seq: int, type_: str, **data) -> str:
    return f"id: {seq}\ndata: {json.dumps({'seq': seq, 'type': type_, **data})}\n\n"


# ---------------------------------------------------------------- parser

def test_parse_id_and_data():
    msgs = parse_sse(_frame(1, "table_status", status="running") + _frame(2, "cell_pending", cellId="c1"))
    assert [m.id for m in msgs] == ["1", "2"]
    assert json.loads(msgs[1].data) == {"seq": 2, "type": "cell_pending", "cellId": "c1"}


def test_comments_and_pings_are_ignored():
    msgs = parse_sse(": ping\n\n" + ": hello\n" + _frame(3, "cell_done", cellId="c1", value="v"))
    assert len(msgs) == 1
    assert msgs[0].id == "3"


def test_multiline_data_and_optional_space():
    msgs = parse_sse("id:7\ndata:first\ndata: second\nevent: update\n\n")
    assert msgs[0].id == "7"
    assert msgs[0].data == "first\nsecond"
    assert msgs[0].event == "update"


def test_crlf_lines_and_unterminated_frame():
    msgs = parse_sse("id: 1\r\ndata: {\"seq\": 1}\r\n\r\nid: 2\r\ndata: {\"seq\": 2}")
    assert [m.id for m in msgs] == ["1", "2"]


def test_blank_line_without_data_dispatches_nothing():
    parser = SSEParser()
    assert parser.feed("id: 5") is None
    assert parser.feed("") is None
    # The id persists, as in the EventSource spec.
    parser.feed("data: {}")
    assert parser.feed("").id == "5"


# ---------------------------------------------------------------- state

def test_apply_events_follows_the_latest_state():
    def ev(seq, type_, **data):
        return ReceivedEvent(t=float(seq), seq=seq, type=type_, data={"seq": seq, "type": type_, **data})

    state = apply_events([
        ev(1, "table_status", status="running"),
        ev(2, "cell_working", cellId="a", attempt=1),
        ev(3, "cell_failed", cellId="a", error="boom"),
        ev(4, "cell_working", cellId="b", attempt=1),
        ev(5, "cell_done", cellId="b", value="B"),
        ev(6, "cell_pending", cellId="a"),
        ev(7, "cell_done", cellId="a", value="A"),
        ev(8, "table_status", status="done"),
    ])
    assert state.table_status == "done"
    assert state.cells == {"a": {"status": "done", "value": "A"}, "b": {"status": "done", "value": "B"}}


# ---------------------------------------------------------------- client

class _Server:
    """Serves a fixed event log; each connection sends `per_connection` events then closes."""

    def __init__(self, n_events: int, per_connection: int) -> None:
        self.frames = [_frame(i, "cell_pending", cellId=f"c{i}") for i in range(1, n_events + 1)]
        self.per_connection = per_connection
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        start = int(request.headers.get("last-event-id", "0"))
        body = ": ping\n\n" + "".join(self.frames[start:start + self.per_connection])
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


async def _until(cond, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not cond():
        assert asyncio.get_running_loop().time() < deadline, "timed out"
        await asyncio.sleep(0.01)


async def test_replica_resumes_with_last_event_id(monkeypatch):
    monkeypatch.setattr("app.chaos.replica.RECONNECT_DELAY", 0.01)
    server = _Server(n_events=5, per_connection=2)
    async with httpx.AsyncClient(transport=httpx.MockTransport(server.handler), base_url="http://api") as client:
        replica = Replica(client, "t1")
        replica.start()
        await _until(lambda: replica.last_seq == 5)
        await replica.stop()

    assert [e.seq for e in replica.events] == [1, 2, 3, 4, 5]
    assert all(e.type == "cell_pending" for e in replica.events)
    assert replica.events == sorted(replica.events, key=lambda e: e.t)
    sent = [r.headers.get("last-event-id") for r in server.requests[:3]]
    assert sent == [None, "2", "4"]
    assert server.requests[0].url.path == "/tables/t1/events"
    assert replica.connects >= 3


async def test_replica_drop_pauses_then_resumes(monkeypatch):
    monkeypatch.setattr("app.chaos.replica.RECONNECT_DELAY", 0.01)
    server = _Server(n_events=4, per_connection=2)
    async with httpx.AsyncClient(transport=httpx.MockTransport(server.handler), base_url="http://api") as client:
        replica = Replica(client, "t1")
        replica.drop(0.3)
        replica.start()
        await asyncio.sleep(0.15)
        assert server.requests == []
        await _until(lambda: replica.last_seq == 4)
        await replica.stop()

    assert [e.seq for e in replica.events] == [1, 2, 3, 4]
    assert len(replica.drops) == 1


async def test_replica_records_http_errors_and_retries(monkeypatch):
    monkeypatch.setattr("app.chaos.replica.RECONNECT_DELAY", 0.01)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503)
        return httpx.Response(200, content=_frame(1, "table_status", status="running").encode())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://api") as client:
        replica = Replica(client, "t1")
        replica.start()
        await _until(lambda: replica.last_seq == 1)
        await replica.stop()

    assert "503" in replica.errors[0]
    assert replica.events[0].data["status"] == "running"
