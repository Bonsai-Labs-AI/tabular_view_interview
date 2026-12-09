"""Tests for the event log (app.events) and the SSE endpoint built on it.

The SSE endpoint streams forever, so these tests drive the ASGI app directly
and disconnect once they have read the frames they expect.
"""
from __future__ import annotations

import asyncio
import json
from urllib.parse import urlsplit

import pytest
from sqlalchemy import select

from app import events, sse
from app.database import write_session
from app.models import Event, Table


async def _seed_table(session_factory, table_id: str = "t1") -> str:
    async with session_factory() as db:
        db.add(Table(id=table_id, research_goal="goal", status="running"))
        await db.commit()
    return table_id


async def _append(table_id: str, type: str, payload: dict) -> int:
    async with write_session() as db:
        seq = await events.append(db, table_id, type, payload)
        await db.commit()
    await events.notify(table_id, seq)
    return seq


def _frames(body: bytes) -> list[str]:
    return [f for f in body.decode().split("\n\n") if f]


def _parse(frame: str) -> tuple[int, dict]:
    lines = dict(line.split(": ", 1) for line in frame.splitlines())
    return int(lines["id"]), json.loads(lines["data"])


async def _stream(url: str, *, headers: dict | None = None, frames: int, during=None, timeout: float = 10.0):
    """GET `url` on the app until `frames` SSE frames arrived, then disconnect.

    Returns (status, frames). `during` is an optional coroutine run once the
    response has started, e.g. to append events while the stream is tailing.
    """
    from app.main import app

    parts = urlsplit(url)
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": parts.path,
        "raw_path": parts.path.encode(),
        "query_string": parts.query.encode(),
        "root_path": "",
        "headers": [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()],
        "client": ("testclient", 1234),
        "server": ("testserver", 80),
    }
    state: dict = {"status": None, "body": b""}
    enough = asyncio.Event()
    started = asyncio.Event()

    async def receive():
        await enough.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            state["status"] = message["status"]
            started.set()
        elif message["type"] == "http.response.body":
            state["body"] += message.get("body", b"")
            if len(_frames(state["body"])) >= frames:
                enough.set()

    async def drive():
        if during is not None:
            await started.wait()
            await during()

    await asyncio.wait_for(asyncio.gather(app(scope, receive, send), drive()), timeout)
    # A read the disconnect interrupted finishes in the background; let it
    # return its connection before the test database goes away.
    others = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    if others:
        await asyncio.wait(others, timeout=2)
    return state["status"], _frames(state["body"])


# ---------------------------------------------------------------------------
# append / notify
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_append_numbers_events_densely_per_table(session_factory):
    await _seed_table(session_factory, "t1")
    await _seed_table(session_factory, "t2")

    seqs = await asyncio.gather(*(_append("t1", "cell_pending", {"cellId": str(i)}) for i in range(10)))
    other = await _append("t2", "table_status", {"status": "running"})

    assert sorted(seqs) == list(range(1, 11))
    assert other == 1
    async with session_factory() as db:
        assert (await db.get(Table, "t1")).last_seq == 10
        stored = (await db.execute(select(Event).where(Event.table_id == "t1"))).scalars().all()
        assert sorted(e.seq for e in stored) == list(range(1, 11))


@pytest.mark.asyncio
async def test_append_is_rolled_back_with_its_transaction(session_factory):
    await _seed_table(session_factory)
    async with write_session() as db:
        await events.append(db, "t1", "cell_pending", {"cellId": "x"})
        await db.rollback()

    async with session_factory() as db:
        assert (await db.get(Table, "t1")).last_seq == 0
        assert (await db.execute(select(Event))).scalars().all() == []


@pytest.mark.asyncio
async def test_append_to_missing_table_raises(session_factory):
    async with write_session() as db:
        with pytest.raises(LookupError):
            await events.append(db, "nope", "cell_pending", {})


@pytest.mark.asyncio
async def test_notify_publishes_seq_and_swallows_redis_errors(monkeypatch, caplog):
    async with sse.subscribe("t1") as pubsub:
        await events.notify("t1", 7)
        msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
        assert json.loads(msg["data"]) == {"seq": 7}

    async def broken(*_a, **_k):
        raise ConnectionError("redis down")

    monkeypatch.setattr(sse, "publish", broken)
    await events.notify("t1", 8)  # must not raise
    assert "redis down" in caplog.text


# ---------------------------------------------------------------------------
# GET /tables/{id}/events
# ---------------------------------------------------------------------------


async def _seed_events(session_factory, n: int) -> None:
    await _seed_table(session_factory)
    for i in range(n):
        await _append("t1", "cell_pending", {"cellId": f"c{i}", "rowId": "r", "columnId": f"col{i}"})


@pytest.mark.asyncio
async def test_events_replay_everything_from_the_start(session_factory):
    await _seed_events(session_factory, 3)

    status, frames = await _stream("/tables/t1/events", frames=3)

    assert status == 200
    assert [_parse(f) for f in frames] == [
        (i + 1, {"seq": i + 1, "type": "cell_pending", "cellId": f"c{i}", "rowId": "r", "columnId": f"col{i}"})
        for i in range(3)
    ]


@pytest.mark.asyncio
async def test_events_resume_after_last_event_id(session_factory):
    await _seed_events(session_factory, 5)

    _, frames = await _stream("/tables/t1/events", headers={"Last-Event-ID": "3"}, frames=2)

    assert [frame.splitlines()[0] for frame in frames] == ["id: 4", "id: 5"]
    assert [_parse(f)[1]["cellId"] for f in frames] == ["c3", "c4"]


@pytest.mark.asyncio
async def test_events_resume_from_the_later_of_header_and_query(session_factory):
    await _seed_events(session_factory, 5)

    _, frames = await _stream("/tables/t1/events?after=4", headers={"Last-Event-ID": "2"}, frames=1)
    assert [_parse(f)[0] for f in frames] == [5]

    _, frames = await _stream("/tables/t1/events?after=1", headers={"Last-Event-ID": "3"}, frames=2)
    assert [_parse(f)[0] for f in frames] == [4, 5]


@pytest.mark.asyncio
async def test_events_tail_new_events_after_replay(session_factory):
    await _seed_events(session_factory, 2)

    async def produce():
        await asyncio.sleep(0.1)
        await _append("t1", "table_status", {"status": "done"})

    _, frames = await _stream("/tables/t1/events?after=1", frames=2, during=produce)

    assert [_parse(f) for f in frames][1] == (3, {"seq": 3, "type": "table_status", "status": "done"})


@pytest.mark.asyncio
async def test_events_tail_falls_back_to_polling_without_wakeups(session_factory, monkeypatch):
    await _seed_events(session_factory, 1)

    async def silent(*_a, **_k):
        return None

    monkeypatch.setattr(sse, "publish", silent)

    async def produce():
        await asyncio.sleep(0.1)
        await _append("t1", "table_status", {"status": "done"})

    _, frames = await _stream("/tables/t1/events", frames=2, during=produce)

    assert [_parse(f)[0] for f in frames] == [1, 2]


@pytest.mark.asyncio
async def test_events_404_for_missing_table(session_factory):
    status, _ = await _stream("/tables/nope/events", frames=1)
    assert status == 404
