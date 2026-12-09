"""Cell state machine.

This module is the only writer of `cells.status`:

    pending --claim-->  working --complete--> done
                        working --fail------> failed
                        working --reap------> pending (lease expired, re-sent)
                        working --reap------> failed  (lease expired max_attempts times)
    failed  --retry_failed--> pending

Every transition is a single conditional UPDATE, so concurrent workers,
redelivered messages and concurrent reapers race safely: whoever's UPDATE
matches wins and everyone else sees zero rows. `attempt` is a fencing token
bumped on every claim; complete/fail only apply while the caller still holds
the lease it claimed, so a worker that lost its lease cannot overwrite the
cell. Each transition appends its event and, when it leaves the table with
no pending or working cells, marks the table done, all in one transaction.
"""
from __future__ import annotations

import logging
import os
import socket
import time
from dataclasses import dataclass
from typing import Any, Optional

from sqlalchemy import and_, case, exists, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from . import events
from .config import settings
from .database import write_session
from .models import Cell, Row, Table, TableColumn

_log = logging.getLogger(__name__)

ACTIVE_STATUSES = ("pending", "working")
ERROR_MAX_CHARS = 300
LEASE_EXPIRED_ERROR = "Lease expired"
MISSING_REFS_ERROR = "Cell references a missing row, column or table"


@dataclass(frozen=True)
class Claim:
    cell_id: str
    table_id: str
    row_id: str
    column_id: str
    attempt: int
    worker_id: str
    arbitrator_id: str
    row_name: str
    column_name: str
    column_description: str
    output_type: str
    research_goal: str


def worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


def describe_error(exc: BaseException) -> str:
    """Exception class plus the first line of its message, capped for storage."""
    lines = str(exc).strip().splitlines()
    text = f"{type(exc).__name__}: {lines[0]}" if lines else type(exc).__name__
    return text[:ERROR_MAX_CHARS]


def _cell_ref(cell_id: str, row_id: str, column_id: str) -> dict[str, Any]:
    return {"cellId": cell_id, "rowId": row_id, "columnId": column_id}


def _update(*where):
    return update(Cell).where(*where).execution_options(synchronize_session=False)


async def _finish_table_if_idle(db: AsyncSession, table_id: str) -> Optional[int]:
    """Mark the table done if no cell is left to run. Returns the event seq, if any."""
    active = exists().where(Cell.table_id == table_id, Cell.status.in_(ACTIVE_STATUSES))
    result = await db.execute(
        update(Table)
        .where(Table.id == table_id, Table.status != "done", ~active)
        .values(status="done")
        .returning(Table.id)
        .execution_options(synchronize_session=False)
    )
    if result.first() is None:
        return None
    return await events.append(db, table_id, "table_status", {"status": "done"})


async def set_table_status(db: AsyncSession, table_id: str, status: str) -> Optional[int]:
    """Move the table to `status` if it isn't there already. Returns the event seq, if any."""
    result = await db.execute(
        update(Table)
        .where(Table.id == table_id, Table.status != status)
        .values(status=status)
        .returning(Table.id)
        .execution_options(synchronize_session=False)
    )
    if result.first() is None:
        return None
    return await events.append(db, table_id, "table_status", {"status": status})


async def _notify_all(notifications: list[tuple[str, int]]) -> None:
    latest: dict[str, int] = {}
    for table_id, seq in notifications:
        latest[table_id] = max(seq, latest.get(table_id, 0))
    for table_id, seq in latest.items():
        await events.notify(table_id, seq)


# ---------------------------------------------------------------------------
# Claim
# ---------------------------------------------------------------------------


async def claim(cell_id: str, worker: str) -> Optional[Claim]:
    """Take the lease on a runnable cell, or return None if someone else has it.

    A cell is runnable when it is pending, or working with a lease that has
    expired (its owner died). Taking over an expired lease counts as a lease
    failure, and a cell already at `max_attempts` is left for the reaper to fail.
    """
    now = time.time()
    expired = and_(
        Cell.status == "working",
        Cell.lease_expires_at < now,
        Cell.lease_failures + 1 < settings.max_attempts,
    )
    notifications: list[tuple[str, int]] = []
    async with write_session() as db:
        result = await db.execute(
            _update(Cell.id == cell_id, or_(Cell.status == "pending", expired))
            .values(
                status="working",
                attempt=Cell.attempt + 1,
                lease_failures=Cell.lease_failures + case((Cell.status == "working", 1), else_=0),
                lease_owner=worker,
                lease_expires_at=now + settings.lease_seconds,
                updated_at=now,
                error=None,
            )
            .returning(Cell.attempt, Cell.table_id, Cell.row_id, Cell.column_id)
        )
        claimed = result.first()
        if claimed is None:
            return None
        attempt, table_id, row_id, column_id = claimed

        inputs = (
            await db.execute(
                select(Row.arbitrator_id, Row.name, TableColumn.name, TableColumn.description,
                       TableColumn.output_type, Table.research_goal)
                .select_from(Cell)
                .join(Row, Row.id == Cell.row_id)
                .join(TableColumn, TableColumn.id == Cell.column_id)
                .join(Table, Table.id == Cell.table_id)
                .where(Cell.id == cell_id)
            )
        ).first()

        if inputs is None:
            _log.error("Cell %s: %s; marking failed", cell_id, MISSING_REFS_ERROR)
            await db.execute(
                _update(Cell.id == cell_id).values(
                    status="failed", error=MISSING_REFS_ERROR, lease_expires_at=None, updated_at=now,
                )
            )
            if await db.get(Table, table_id) is not None:
                seq = await events.append(
                    db, table_id, "cell_failed",
                    {**_cell_ref(cell_id, row_id, column_id), "error": MISSING_REFS_ERROR},
                )
                notifications.append((table_id, seq))
                done_seq = await _finish_table_if_idle(db, table_id)
                if done_seq is not None:
                    notifications.append((table_id, done_seq))
            await db.commit()
            await _notify_all(notifications)
            return None

        seq = await events.append(
            db, table_id, "cell_working",
            {**_cell_ref(cell_id, row_id, column_id), "attempt": attempt},
        )
        await db.commit()

    await events.notify(table_id, seq)
    arbitrator_id, row_name, column_name, column_description, output_type, research_goal = inputs
    return Claim(
        cell_id=cell_id,
        table_id=table_id,
        row_id=row_id,
        column_id=column_id,
        attempt=attempt,
        worker_id=worker,
        arbitrator_id=arbitrator_id,
        row_name=row_name,
        column_name=column_name,
        column_description=column_description or "",
        output_type=output_type or "short_text",
        research_goal=research_goal,
    )


# ---------------------------------------------------------------------------
# Complete / fail (fenced)
# ---------------------------------------------------------------------------


def _fenced(c: Claim):
    return _update(
        Cell.id == c.cell_id,
        Cell.attempt == c.attempt,
        Cell.lease_owner == c.worker_id,
        Cell.status == "working",
    )


async def _finish(c: Claim, values: dict[str, Any], event_type: str, payload: dict[str, Any]) -> bool:
    now = time.time()
    async with write_session() as db:
        result = await db.execute(
            _fenced(c)
            .values(**values, lease_expires_at=None, updated_at=now)
            .returning(Cell.id)
        )
        if result.first() is None:
            await db.rollback()
            _log.warning(
                "Discarding %s for cell %s: attempt %d by %s no longer holds the lease",
                event_type, c.cell_id, c.attempt, c.worker_id,
            )
            return False
        seq = await events.append(
            db, c.table_id, event_type, {**_cell_ref(c.cell_id, c.row_id, c.column_id), **payload}
        )
        done_seq = await _finish_table_if_idle(db, c.table_id)
        await db.commit()

    await events.notify(c.table_id, done_seq or seq)
    return True


async def complete(c: Claim, result: dict[str, Any]) -> bool:
    """Store the agent's answer. False if the lease was lost and the result discarded."""
    value = result.get("answer", "")
    confidence = result.get("confidence", "low")
    reasoning = result.get("reasoning", "")
    citations = result.get("citations") or []
    return await _finish(
        c,
        {"status": "done", "value": value, "confidence": confidence,
         "reasoning": reasoning, "citations": citations, "error": None},
        "cell_done",
        {"value": value, "confidence": confidence, "reasoning": reasoning, "citations": citations},
    )


async def fail(c: Claim, error: str) -> bool:
    """Mark the cell failed. False if the lease was lost and the failure discarded."""
    error = error[:ERROR_MAX_CHARS]
    return await _finish(c, {"status": "failed", "error": error}, "cell_failed", {"error": error})


# ---------------------------------------------------------------------------
# Reaper and retry
# ---------------------------------------------------------------------------


async def reap(now: Optional[float] = None, *, queue_empty: bool = False) -> list[str]:
    """Recover cells whose worker or message went missing. Returns cell ids to re-send.

    - working cells with an expired lease go back to pending, or to failed once
      they have expired `max_attempts` times;
    - pending cells sent more than `pending_requeue_seconds` ago are re-sent;
    - when the caller has just seen the task queue empty, pending cells sent
      more than `reaper_interval` ago are re-sent too. No message is waiting
      for them, so theirs was lost: taken by a worker that died before
      claiming the cell, or never published because the sender failed after
      stamping `enqueued_at`.

    A cell re-sent while its message is still around is harmless: the second
    delivery finds it claimed and does nothing.
    """
    now = time.time() if now is None else now
    stale_after = settings.reaper_interval if queue_empty else settings.pending_requeue_seconds
    expired = (Cell.status == "working", Cell.lease_expires_at < now)
    resend: list[str] = []
    notifications: list[tuple[str, int]] = []
    async with write_session() as db:
        failed = (
            await db.execute(
                _update(*expired, Cell.lease_failures + 1 >= settings.max_attempts)
                .values(
                    status="failed",
                    lease_failures=Cell.lease_failures + 1,
                    lease_expires_at=None,
                    error=LEASE_EXPIRED_ERROR,
                    updated_at=now,
                )
                .returning(Cell.id, Cell.table_id, Cell.row_id, Cell.column_id)
            )
        ).all()
        requeued = (
            await db.execute(
                _update(*expired)
                .values(
                    status="pending",
                    lease_failures=Cell.lease_failures + 1,
                    lease_owner=None,
                    lease_expires_at=None,
                    enqueued_at=now,
                    updated_at=now,
                )
                .returning(Cell.id, Cell.table_id, Cell.row_id, Cell.column_id)
            )
        ).all()
        stale = (
            await db.execute(
                _update(
                    Cell.status == "pending",
                    Cell.enqueued_at.is_not(None),
                    Cell.enqueued_at < now - stale_after,
                )
                .values(enqueued_at=now, updated_at=now)
                .returning(Cell.id)
            )
        ).scalars().all()

        for cell_id, table_id, row_id, column_id in failed:
            _log.warning("Cell %s lease expired %d times; marking failed", cell_id, settings.max_attempts)
            seq = await events.append(
                db, table_id, "cell_failed", {**_cell_ref(cell_id, row_id, column_id), "error": LEASE_EXPIRED_ERROR}
            )
            notifications.append((table_id, seq))
        for cell_id, table_id, row_id, column_id in requeued:
            _log.warning("Cell %s lease expired; re-sending", cell_id)
            seq = await events.append(db, table_id, "cell_pending", _cell_ref(cell_id, row_id, column_id))
            notifications.append((table_id, seq))
            resend.append(cell_id)
        for table_id in {t for _, t, _, _ in failed}:
            seq = await _finish_table_if_idle(db, table_id)
            if seq is not None:
                notifications.append((table_id, seq))
        if stale:
            _log.warning("Re-sending %d pending cells whose message was not picked up", len(stale))
        resend.extend(stale)
        await db.commit()

    await _notify_all(notifications)
    return resend


async def retry_failed(table_id: str) -> list[str]:
    """Move the table's failed cells back to pending. Returns the cell ids to send."""
    now = time.time()
    notifications: list[tuple[str, int]] = []
    async with write_session() as db:
        rows = (
            await db.execute(
                _update(Cell.table_id == table_id, Cell.status == "failed")
                .values(
                    status="pending",
                    lease_failures=0,
                    lease_owner=None,
                    lease_expires_at=None,
                    error=None,
                    enqueued_at=now,
                    updated_at=now,
                )
                .returning(Cell.id, Cell.row_id, Cell.column_id)
            )
        ).all()
        if rows:
            for cell_id, row_id, column_id in rows:
                seq = await events.append(db, table_id, "cell_pending", _cell_ref(cell_id, row_id, column_id))
                notifications.append((table_id, seq))
            seq = await set_table_status(db, table_id, "running")
            if seq is not None:
                notifications.append((table_id, seq))
        await db.commit()

    await _notify_all(notifications)
    return [cell_id for cell_id, _, _ in rows]


async def mark_sent(db: AsyncSession, table_id: str, now: float) -> list[str]:
    """Stamp `enqueued_at` on the table's never-sent pending cells and return their ids."""
    result = await db.execute(
        _update(Cell.table_id == table_id, Cell.status == "pending", Cell.enqueued_at.is_(None))
        .values(enqueued_at=now, updated_at=now)
        .returning(Cell.id)
    )
    return list(result.scalars())


async def settle_table_status(db: AsyncSession, table_id: str) -> Optional[int]:
    """Running while any cell is pending or working, done otherwise."""
    active = await db.scalar(
        select(exists().where(Cell.table_id == table_id, Cell.status.in_(ACTIVE_STATUSES)))
    )
    if active:
        return await set_table_status(db, table_id, "running")
    return await _finish_table_if_idle(db, table_id)
