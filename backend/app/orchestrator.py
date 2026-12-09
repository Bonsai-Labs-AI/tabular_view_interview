"""Table-level workflow coordination.

Owns the "start this table" and "retry its failed cells" decisions: which
cells to send, the table status flip, and the dispatch itself. Routes call
into here so the dispatch path has a single seam tests can monkeypatch.

Cells are marked as sent (`enqueued_at`) in the same transaction that
selects them, so concurrent or repeated starts send each cell once. If the
publish fails after that commit, or a message is lost later, the reaper
re-sends the cell (app.cells.reap).
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Iterable

from . import cells, events
from .database import write_session

_log = logging.getLogger(__name__)


class DispatchError(RuntimeError):
    """The task queue could not be reached. Unsent cells are re-sent by the reaper."""


def enqueue_cell(cell_id: str) -> None:
    """Single dispatch seam. Tests monkeypatch this to run inline."""
    from .tasks import fill_cell_task

    fill_cell_task.delay(cell_id)


def enqueue_cells(cell_ids: Iterable[str]) -> int:
    count = 0
    for cell_id in cell_ids:
        enqueue_cell(cell_id)
        count += 1
    return count


async def _dispatch(cell_ids: list[str]) -> int:
    # Publishing is blocking I/O; keep it off the event loop.
    try:
        return await asyncio.to_thread(enqueue_cells, cell_ids)
    except Exception as exc:
        _log.error("Could not send %d cells to the task queue: %r", len(cell_ids), exc)
        raise DispatchError("The task queue is unavailable; queued cells will be sent once it is back") from exc


async def start_table(table_id: str) -> int:
    """Send every never-sent pending cell and flip the table to running.

    Idempotent: a second call finds nothing left to send. Returns the number
    of cells sent by this call.
    """
    now = time.time()
    async with write_session() as db:
        cell_ids = await cells.mark_sent(db, table_id, now)
        seq = await cells.settle_table_status(db, table_id)
        await db.commit()

    if seq is not None:
        await events.notify(table_id, seq)
    return await _dispatch(cell_ids)


async def retry_failed(table_id: str) -> int:
    """Send the table's failed cells again. Returns the number sent."""
    cell_ids = await cells.retry_failed(table_id)
    return await _dispatch(cell_ids)
