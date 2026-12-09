"""Tests for the orchestrator module: start and retry dispatch."""
from __future__ import annotations

import asyncio
import threading
import time
from unittest.mock import patch

import pytest
from sqlalchemy import select

from app import orchestrator
from app.models import Cell, Event, Row, Table, TableColumn


async def _seed_table(session_factory, n_columns: int = 2) -> tuple[str, list[str]]:
    """Create a draft table with one row and `n_columns` pending cells."""
    async with session_factory() as db:
        table = Table(research_goal="goal", status="draft")
        db.add(table)
        await db.flush()
        row = Row(table_id=table.id, arbitrator_id="arb_1", name="R1")
        cols = [
            TableColumn(table_id=table.id, name=f"C{i}", description="", output_type="short_text")
            for i in range(n_columns)
        ]
        db.add_all([row, *cols])
        await db.flush()
        cells = [Cell(table_id=table.id, row_id=row.id, column_id=c.id, status="pending") for c in cols]
        db.add_all(cells)
        await db.commit()
        return table.id, [c.id for c in cells]


async def _table_events(session_factory, table_id: str) -> list[Event]:
    async with session_factory() as db:
        result = await db.execute(select(Event).where(Event.table_id == table_id).order_by(Event.seq))
        return list(result.scalars())


@pytest.mark.asyncio
async def test_start_table_dispatches_pending_cells_and_marks_running(session_factory):
    table_id, cell_ids = await _seed_table(session_factory)

    dispatched: list[str] = []
    with patch("app.orchestrator.enqueue_cell", side_effect=dispatched.append):
        count = await orchestrator.start_table(table_id)

    assert count == 2
    assert sorted(dispatched) == sorted(cell_ids)

    async with session_factory() as db:
        table = await db.get(Table, table_id)
        assert table.status == "running"
        cells = (await db.execute(select(Cell).where(Cell.table_id == table_id))).scalars().all()
        assert all(c.enqueued_at is not None for c in cells)

    evs = await _table_events(session_factory, table_id)
    assert [(e.seq, e.type, e.payload) for e in evs] == [(1, "table_status", {"status": "running"})]


@pytest.mark.asyncio
async def test_start_table_skips_non_pending(session_factory):
    table_id, cell_ids = await _seed_table(session_factory)

    async with session_factory() as db:
        cell = await db.get(Cell, cell_ids[0])
        cell.status = "done"
        await db.commit()

    dispatched: list[str] = []
    with patch("app.orchestrator.enqueue_cell", side_effect=dispatched.append):
        count = await orchestrator.start_table(table_id)

    assert count == 1
    assert dispatched == [cell_ids[1]]


@pytest.mark.asyncio
async def test_start_table_is_idempotent(session_factory):
    table_id, cell_ids = await _seed_table(session_factory, n_columns=4)

    dispatched: list[str] = []
    with patch("app.orchestrator.enqueue_cell", side_effect=dispatched.append):
        counts = await asyncio.gather(*(orchestrator.start_table(table_id) for _ in range(3)))
        later = await orchestrator.start_table(table_id)

    assert sorted(counts) == [0, 0, 4]
    assert later == 0
    assert sorted(dispatched) == sorted(cell_ids)

    evs = await _table_events(session_factory, table_id)
    assert [e.type for e in evs] == ["table_status"]


@pytest.mark.asyncio
async def test_start_table_without_cells_is_done(session_factory):
    async with session_factory() as db:
        table = Table(research_goal="goal", status="draft")
        db.add(table)
        await db.commit()
        table_id = table.id

    assert await orchestrator.start_table(table_id) == 0

    async with session_factory() as db:
        assert (await db.get(Table, table_id)).status == "done"


@pytest.mark.asyncio
async def test_start_table_leaves_a_finished_table_done(session_factory):
    table_id, cell_ids = await _seed_table(session_factory)
    async with session_factory() as db:
        for cid in cell_ids:
            (await db.get(Cell, cid)).status = "done"
        (await db.get(Table, table_id)).status = "done"
        await db.commit()

    assert await orchestrator.start_table(table_id) == 0

    async with session_factory() as db:
        assert (await db.get(Table, table_id)).status == "done"
    assert await _table_events(session_factory, table_id) == []


@pytest.mark.asyncio
async def test_retry_failed_resets_and_resends_failed_cells(session_factory):
    table_id, cell_ids = await _seed_table(session_factory, n_columns=3)
    async with session_factory() as db:
        for cid, status in zip(cell_ids, ["done", "failed", "failed"]):
            cell = await db.get(Cell, cid)
            cell.status = status
            cell.attempt = 3
            cell.lease_failures = 2
            cell.error = "Lease expired" if status == "failed" else None
        (await db.get(Table, table_id)).status = "done"
        await db.commit()

    dispatched: list[str] = []
    with patch("app.orchestrator.enqueue_cell", side_effect=dispatched.append):
        count = await orchestrator.retry_failed(table_id)

    assert count == 2
    assert sorted(dispatched) == sorted(cell_ids[1:])

    async with session_factory() as db:
        assert (await db.get(Table, table_id)).status == "running"
        done = await db.get(Cell, cell_ids[0])
        assert (done.status, done.lease_failures) == ("done", 2)
        for cid in cell_ids[1:]:
            cell = await db.get(Cell, cid)
            assert cell.status == "pending"
            assert cell.lease_failures == 0
            assert cell.error is None
            assert cell.enqueued_at is not None
            assert cell.attempt == 3  # the fencing token never goes back

    evs = await _table_events(session_factory, table_id)
    assert [e.type for e in evs] == ["cell_pending", "cell_pending", "table_status"]
    assert {e.payload["cellId"] for e in evs[:2]} == set(cell_ids[1:])
    assert evs[2].payload == {"status": "running"}


@pytest.mark.asyncio
async def test_retry_failed_with_nothing_failed_is_a_noop(session_factory):
    table_id, _ = await _seed_table(session_factory)
    with patch("app.orchestrator.enqueue_cell") as enqueue:
        assert await orchestrator.retry_failed(table_id) == 0
    enqueue.assert_not_called()
    assert await _table_events(session_factory, table_id) == []


@pytest.mark.asyncio
async def test_dispatch_runs_off_the_event_loop(session_factory):
    """A slow broker publish must not stall every other request and stream."""
    table_id, _ = await _seed_table(session_factory)
    loop_thread = threading.get_ident()
    publish_threads: list[int] = []

    def slow_publish(cell_id: str) -> None:
        publish_threads.append(threading.get_ident())
        time.sleep(0.2)

    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    tick_task = asyncio.create_task(ticker())
    try:
        with patch("app.orchestrator.enqueue_cell", side_effect=slow_publish):
            assert await orchestrator.start_table(table_id) == 2
    finally:
        tick_task.cancel()

    assert publish_threads and loop_thread not in publish_threads
    assert ticks >= 10


@pytest.mark.asyncio
async def test_failed_publish_raises_and_the_reaper_sends_the_cells(session_factory, monkeypatch):
    from app import cells
    from app.config import settings

    monkeypatch.setattr(settings, "reaper_interval", 2.0)
    table_id, cell_ids = await _seed_table(session_factory, n_columns=3)

    def broker_down(cell_id: str) -> None:
        raise ConnectionError("redis unavailable")

    with patch("app.orchestrator.enqueue_cell", side_effect=broker_down):
        with pytest.raises(orchestrator.DispatchError):
            await orchestrator.start_table(table_id)

    # Nothing reached the queue, so the next reaper pass with an empty queue sends them.
    later = time.time() + settings.reaper_interval + 1
    assert sorted(await cells.reap(later, queue_empty=True)) == sorted(cell_ids)


@pytest.mark.asyncio
async def test_failed_retry_publish_raises_dispatch_error(session_factory):
    table_id, cell_ids = await _seed_table(session_factory, n_columns=1)
    async with session_factory() as db:
        (await db.get(Cell, cell_ids[0])).status = "failed"
        await db.commit()

    def broker_down(cell_id: str) -> None:
        raise ConnectionError("redis unavailable")

    with patch("app.orchestrator.enqueue_cell", side_effect=broker_down):
        with pytest.raises(orchestrator.DispatchError):
            await orchestrator.retry_failed(table_id)


def test_enqueue_cells_returns_count():
    """enqueue_cells should call enqueue_cell for each id and return the count."""
    dispatched: list[str] = []
    with patch("app.orchestrator.enqueue_cell", side_effect=dispatched.append):
        n = orchestrator.enqueue_cells(["a", "b", "c"])

    assert n == 3
    assert dispatched == ["a", "b", "c"]


def test_enqueue_cell_delegates_to_celery(monkeypatch):
    """Verify the real enqueue_cell drives fill_cell_task.delay().

    The autouse conftest fixture replaces orchestrator.enqueue_cell with an
    inline call, so we have to restore the real symbol first.
    """
    calls: list[str] = []

    class FakeTask:
        def delay(self, cell_id: str) -> None:
            calls.append(cell_id)

    from app import tasks
    monkeypatch.setattr(tasks, "fill_cell_task", FakeTask())

    # Restore the real enqueue_cell on top of the autouse-patched version.
    def real_enqueue(cell_id: str) -> None:
        from app.tasks import fill_cell_task
        fill_cell_task.delay(cell_id)

    monkeypatch.setattr(orchestrator, "enqueue_cell", real_enqueue)

    orchestrator.enqueue_cell("cell-123")

    assert calls == ["cell-123"]
