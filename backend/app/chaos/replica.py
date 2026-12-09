"""SSE replica: a client that follows a table's event stream like a browser.

It parses `id:` / `data:` frames, records every event with its receive time,
and reconnects with `Last-Event-ID` after any disconnect (including ones the
harness forces with `drop`). Applying the received events in order gives the
replica's view of the table, which the `stream_matches_db` check compares to
the database.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

_log = logging.getLogger(__name__)

RECONNECT_DELAY = 0.5
READ_TIMEOUT = 30.0  # the server pings every 15s of silence


@dataclass
class SSEMessage:
    id: Optional[str]
    event: Optional[str]
    data: str


class SSEParser:
    """Incremental parser for the text/event-stream format, fed one line at a time."""

    def __init__(self) -> None:
        self._data: list[str] = []
        self._id: Optional[str] = None
        self._event: Optional[str] = None

    def feed(self, line: str) -> Optional[SSEMessage]:
        line = line.rstrip("\r\n")
        if not line:
            return self._dispatch()
        if line.startswith(":"):
            return None
        name, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        if name == "data":
            self._data.append(value)
        elif name == "id":
            if "\0" not in value:
                self._id = value
        elif name == "event":
            self._event = value
        return None

    def _dispatch(self) -> Optional[SSEMessage]:
        if not self._data:
            self._event = None
            return None
        msg = SSEMessage(id=self._id, event=self._event, data="\n".join(self._data))
        self._data, self._event = [], None
        return msg


def parse_sse(text: str) -> list[SSEMessage]:
    parser = SSEParser()
    out = [m for line in text.splitlines() if (m := parser.feed(line)) is not None]
    if (m := parser.feed("")) is not None:
        out.append(m)
    return out


@dataclass
class ReceivedEvent:
    t: float
    seq: int
    type: str
    data: dict[str, Any]


@dataclass
class ReplicaState:
    """The table as the replica sees it after applying its events in order."""
    table_status: Optional[str] = None
    cells: dict[str, dict[str, Any]] = field(default_factory=dict)


_CELL_STATUS = {"cell_pending": "pending", "cell_working": "working", "cell_done": "done", "cell_failed": "failed"}


def apply_events(events: list[ReceivedEvent]) -> ReplicaState:
    state = ReplicaState()
    for ev in events:
        if ev.type == "table_status":
            state.table_status = ev.data.get("status")
            continue
        status = _CELL_STATUS.get(ev.type)
        cell_id = ev.data.get("cellId")
        if status is None or cell_id is None:
            continue
        cell = state.cells.setdefault(cell_id, {})
        cell["status"] = status
        if status == "done":
            cell["value"] = ev.data.get("value")
        elif status == "pending":
            cell.pop("value", None)
    return state


class Replica:
    """Follows GET /tables/{id}/events, resuming from the last seen id."""

    def __init__(self, client: httpx.AsyncClient, table_id: str) -> None:
        self.client = client
        self.table_id = table_id
        self.events: list[ReceivedEvent] = []
        self.last_event_id: Optional[str] = None
        self.connects = 0
        self.errors: list[str] = []
        self.drops: list[tuple[float, float]] = []
        self._resume_at = 0.0
        self._stopped = False
        self._conn: Optional[asyncio.Task] = None
        self._task: Optional[asyncio.Task] = None

    @property
    def last_seq(self) -> int:
        return self.events[-1].seq if self.events else 0

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name=f"replica-{self.table_id}")

    def drop(self, seconds: float) -> None:
        """Close the current connection and stay disconnected for `seconds`."""
        now = time.time()
        self.drops.append((now, seconds))
        self._resume_at = now + seconds
        if self._conn is not None:
            self._conn.cancel()

    async def stop(self) -> None:
        self._stopped = True
        if self._conn is not None:
            self._conn.cancel()
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)

    async def _run(self) -> None:
        while not self._stopped:
            wait = self._resume_at - time.time()
            if wait > 0:
                await asyncio.sleep(wait)
                continue
            self._conn = asyncio.create_task(self._connect_once())
            await asyncio.wait({self._conn})
            conn, self._conn = self._conn, None
            if not conn.cancelled() and conn.exception() is not None:
                self.errors.append(repr(conn.exception()))
            if not self._stopped and self._resume_at <= time.time():
                await asyncio.sleep(RECONNECT_DELAY)

    async def _connect_once(self) -> None:
        headers = {"Accept": "text/event-stream"}
        if self.last_event_id is not None:
            headers["Last-Event-ID"] = self.last_event_id
        timeout = httpx.Timeout(10.0, read=READ_TIMEOUT)
        async with self.client.stream("GET", f"/tables/{self.table_id}/events", headers=headers,
                                      timeout=timeout) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"events stream returned {resp.status_code}")
            self.connects += 1
            parser = SSEParser()
            async for line in resp.aiter_lines():
                msg = parser.feed(line)
                if msg is not None:
                    self._record(msg)

    def _record(self, msg: SSEMessage) -> None:
        t = time.time()
        try:
            data = json.loads(msg.data)
        except ValueError:
            self.errors.append(f"bad data frame: {msg.data[:200]!r}")
            return
        if msg.id is not None:
            self.last_event_id = msg.id
        seq = data.get("seq")
        if seq is None and msg.id is not None and msg.id.isdigit():
            seq = int(msg.id)
        self.events.append(ReceivedEvent(t=t, seq=int(seq or 0), type=str(data.get("type")), data=data))

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_id": self.table_id,
            "connects": self.connects,
            "drops": self.drops,
            "errors": self.errors,
            "events": [{"t": e.t, "seq": e.seq, "type": e.type, "data": e.data} for e in self.events],
        }
