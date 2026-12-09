"""The handle a scenario's `run(h)` drives the system through."""
from __future__ import annotations

import asyncio
import inspect
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional, Union

import httpx
import redis

from .replica import Replica
from .rundata import Kill
from .scenario import ScenarioConfig
from .supervisor import BROKER_DB, Supervisor, redis_db_url

DEFAULT_GOAL = "Profile each arbitrator's procedural track record for an upcoming ICC energy arbitration."

COLUMN_NAMES = [
    "Document production approach",
    "Bifurcation practice",
    "Interest awarded",
    "Costs allocation",
    "Dissenting opinions",
    "Expert evidence handling",
    "Jurisdictional objections",
    "Industry sectors",
    "Institutional rules",
    "Seats of arbitration",
    "Time to final award",
    "Challenges to appointment",
    "Publications on procedure",
    "Emergency relief",
    "Party-appointed vs chair",
    "Damages methodology",
]

Predicate = Callable[[], Union[Any, Awaitable[Any]]]


def read_rows(db_path: Path, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    """Run one SELECT against the run's SQLite file. Missing tables read as empty."""
    if not db_path.exists():
        return []
    conn = sqlite3.connect(db_path, timeout=10)
    try:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, params).fetchall()]
    except sqlite3.OperationalError as e:
        if "no such table" in str(e):
            return []
        raise
    finally:
        conn.close()


def read_events(db_path: Path, table_id: Optional[str] = None) -> list[dict[str, Any]]:
    sql = "SELECT * FROM events" + (" WHERE table_id = ?" if table_id else "") + " ORDER BY table_id, seq"
    rows = read_rows(db_path, sql, (table_id,) if table_id else ())
    for r in rows:
        payload = r.get("payload")
        r["payload"] = json.loads(payload) if isinstance(payload, str) else (payload or {})
    return rows


class Harness:
    def __init__(self, sup: Supervisor, api: httpx.AsyncClient, fake: httpx.AsyncClient) -> None:
        self.sup = sup
        self.config: ScenarioConfig = sup.config
        self.api = api
        self.fake = fake
        self.replicas: list[Replica] = []
        self.marks: list[tuple[str, float]] = []
        self.kills: list[Kill] = []
        self.start_calls: dict[str, float] = {}
        self.table_ids: list[str] = []

    # ---------------------------------------------------------------- tables

    async def create_table(self, n_columns: int, *, column_names: Optional[list[str]] = None,
                           goal: str = DEFAULT_GOAL) -> str:
        """POST /tables with the 5 predefined rows and `n_columns` columns. Returns the table id."""
        names = list(column_names or COLUMN_NAMES[:n_columns])
        if len(names) < n_columns:
            names += [f"Research question {i + 1}" for i in range(len(names), n_columns)]
        columns = [{"name": n, "description": f"What the record shows about the arbitrator's {n.lower()}.",
                    "output_type": "short_text", "required_evidence": False} for n in names[:n_columns]]
        r = await self.api.post("/tables", json={"research_goal": goal, "columns": columns})
        r.raise_for_status()
        table_id = r.json()["id"]
        self.table_ids.append(table_id)
        return table_id

    async def start(self, table_id: str) -> dict[str, Any]:
        self.start_calls.setdefault(table_id, time.time())
        r = await self.api.post(f"/tables/{table_id}/start")
        r.raise_for_status()
        return r.json()

    async def get_table(self, table_id: str) -> dict[str, Any]:
        r = await self.api.get(f"/tables/{table_id}")
        r.raise_for_status()
        return r.json()

    # ---------------------------------------------------------------- streams

    def watch(self, table_id: str) -> Replica:
        """Follow the table's event stream until the run ends."""
        replica = Replica(self.api, table_id)
        replica.start()
        self.replicas.append(replica)
        return replica

    async def drop_stream(self, table_id: str, seconds: float) -> None:
        """Disconnect every replica of the table; each resumes with Last-Event-ID after `seconds`.

        Returns immediately; the outage runs in the background.
        """
        for r in self.replicas:
            if r.table_id == table_id:
                r.drop(seconds)

    # ---------------------------------------------------------------- workers

    async def kill_worker(self, i: int = 0) -> None:
        t = await asyncio.to_thread(self.sup.kill_worker, i)
        self.kills.append(Kill(worker=i, t=t))
        self.mark(f"kill w{i}")

    async def start_worker(self, i: int = 0) -> None:
        await asyncio.to_thread(self.sup.start_worker, i)
        self.mark(f"start w{i}")

    # ---------------------------------------------------------------- broker

    async def lose_queued_messages(self, n: int, queue: str = "cells") -> int:
        """Delete up to `n` waiting messages from the broker, newest first. Returns how many."""
        def drop() -> int:
            client = redis.Redis.from_url(redis_db_url(self.sup.redis_url, BROKER_DB))
            try:
                return len(client.lpop(queue, n) or [])
            finally:
                client.close()

        lost = await asyncio.to_thread(drop)
        self.mark(f"lost {lost} queued messages")
        return lost

    # ---------------------------------------------------------------- waiting

    async def wait_for(self, pred: Predicate, timeout: float, *, interval: float = 0.2,
                       what: str = "condition") -> Any:
        """Poll `pred` (sync or async) until it returns something truthy; returns that value."""
        deadline = time.monotonic() + timeout
        while True:
            value = pred()
            if inspect.isawaitable(value):
                value = await value
            if value:
                return value
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{what} not met within {timeout:.0f}s")
            await asyncio.sleep(interval)

    async def wait_terminal(self, table_id: str, timeout: Optional[float] = None) -> list[dict[str, Any]]:
        """Wait until every cell of the table is done or failed. Returns the cells."""
        async def terminal() -> Optional[list[dict[str, Any]]]:
            cells = await self.cells(table_id)
            return cells if cells and all(c["status"] in ("done", "failed") for c in cells) else None

        return await self.wait_for(terminal, timeout or self.config.timeout, interval=0.25,
                                   what=f"table {table_id[:8]} terminal")

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)

    def mark(self, name: str) -> None:
        self.marks.append((name, time.time()))

    # ---------------------------------------------------------------- DB reads

    async def cells(self, table_id: str) -> list[dict[str, Any]]:
        return await asyncio.to_thread(read_rows, self.sup.db_path,
                                       "SELECT * FROM cells WHERE table_id = ?", (table_id,))

    async def count(self, table_id: str, status: str) -> int:
        return sum(1 for c in await self.cells(table_id) if c["status"] == status)

    async def table(self, table_id: str) -> Optional[dict[str, Any]]:
        rows = await asyncio.to_thread(read_rows, self.sup.db_path, "SELECT * FROM tables WHERE id = ?", (table_id,))
        return rows[0] if rows else None

    # ---------------------------------------------------------------- teardown

    async def settle(self, timeout: float = 10.0) -> None:
        """Give replicas time to receive the tail of each stream, then stop them."""
        deadline = time.monotonic() + timeout
        for r in self.replicas:
            while time.monotonic() < deadline:
                table = await self.table(r.table_id)
                if table is None or r.last_seq >= int(table.get("last_seq") or 0):
                    break
                await asyncio.sleep(0.2)
        await asyncio.gather(*(r.stop() for r in self.replicas))
