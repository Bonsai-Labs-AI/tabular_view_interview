"""Per-table event log.

Every state change a client needs to see is appended to `events` inside the
same transaction as the change itself, numbered by a per-table `seq` taken
from `tables.last_seq`. The DB log is the source of truth: the SSE endpoint
replays it and tails it, and Redis pub/sub is only a wake-up so the tail
doesn't have to wait for its next poll.

Wire format (one JSON object per SSE `data:` line):
  {"seq": 7, "type": "cell_done", "cellId": ..., "rowId": ..., "columnId": ..., ...}
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from . import sse
from .models import Event, Table

_log = logging.getLogger(__name__)

NOTIFY_TIMEOUT = 2.0


async def append(db: AsyncSession, table_id: str, type: str, payload: dict[str, Any]) -> int:
    """Append an event in the caller's transaction and return its seq.

    Bumping `last_seq` takes the table row's write lock, so seqs are dense and
    commit in order. Raises LookupError if the table doesn't exist.
    """
    result = await db.execute(
        update(Table)
        .where(Table.id == table_id)
        .values(last_seq=Table.last_seq + 1)
        .returning(Table.last_seq)
        .execution_options(synchronize_session=False)
    )
    seq = result.scalar_one_or_none()
    if seq is None:
        raise LookupError(f"table {table_id} not found")
    db.add(Event(table_id=table_id, seq=seq, type=type, payload=payload, created_at=time.time()))
    await db.flush()
    return seq


async def notify(table_id: str, seq: int) -> None:
    """Wake SSE tails for the table. Call after commit; never raises."""
    try:
        await asyncio.wait_for(sse.publish(table_id, {"seq": seq}), timeout=NOTIFY_TIMEOUT)
    except Exception as exc:  # the tail's polling picks the event up anyway
        _log.warning("Event wake-up for table %s (seq %d) not published: %r", table_id, seq, exc)


def to_wire(event: Event) -> dict[str, Any]:
    return {"seq": event.seq, "type": event.type, **(event.payload or {})}


async def read_after(db: AsyncSession, table_id: str, after: int, limit: int = 500) -> list[Event]:
    result = await db.execute(
        select(Event)
        .where(Event.table_id == table_id, Event.seq > after)
        .order_by(Event.seq)
        .limit(limit)
    )
    return list(result.scalars())
