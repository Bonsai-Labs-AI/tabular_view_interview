"""Tests for the cell state machine (app.cells).

Runs against a real SQLite file with one connection per session, so the
concurrent cases exercise the same locking the workers see.
"""
from __future__ import annotations

import asyncio
import time

import pytest
from sqlalchemy import select

from app import cells
from app.config import settings
from app.models import Cell, Event, Row, Table, TableColumn


async def _seed(session_factory, n_cells: int = 1, table_status: str = "running") -> list[str]:
    async with session_factory() as db:
        db.add(Table(id="t1", research_goal="goal", status=table_status))
        db.add(Row(id="r1", table_id="t1", arbitrator_id="arb_1", name="Vance"))
        ids = []
        for i in range(n_cells):
            db.add(TableColumn(id=f"c{i}", table_id="t1", name=f"Col {i}", description=f"desc {i}",
                               output_type="short_text"))
            db.add(Cell(id=f"cell{i}", table_id="t1", row_id="r1", column_id=f"c{i}", status="pending",
                        enqueued_at=time.time()))
            ids.append(f"cell{i}")
        await db.commit()
    return ids


async def _cell(session_factory, cell_id: str) -> Cell:
    async with session_factory() as db:
        return await db.get(Cell, cell_id)


async def _events(session_factory) -> list[Event]:
    async with session_factory() as db:
        return list((await db.execute(select(Event).order_by(Event.seq))).scalars())


async def _expire_lease(session_factory, cell_id: str) -> None:
    async with session_factory() as db:
        cell = await db.get(Cell, cell_id)
        cell.lease_expires_at = time.time() - 1
        await db.commit()


_RESULT = {"answer": "42", "confidence": "high", "reasoning": "because", "citations": []}


# ---------------------------------------------------------------------------
# claim
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_claim_carries_inputs_and_takes_the_lease(session_factory):
    (cell_id,) = await _seed(session_factory)
    before = time.time()

    claim = await cells.claim(cell_id, "host:1")

    assert claim is not None
    assert (claim.cell_id, claim.table_id, claim.row_id, claim.column_id) == (cell_id, "t1", "r1", "c0")
    assert claim.attempt == 1
    assert (claim.arbitrator_id, claim.row_name, claim.column_name) == ("arb_1", "Vance", "Col 0")
    assert (claim.column_description, claim.output_type, claim.research_goal) == ("desc 0", "short_text", "goal")

    cell = await _cell(session_factory, cell_id)
    assert cell.status == "working"
    assert cell.lease_owner == "host:1"
    assert cell.lease_expires_at >= before + settings.lease_seconds
    evs = await _events(session_factory)
    assert [(e.seq, e.type) for e in evs] == [(1, "cell_working")]
    assert evs[0].payload == {"cellId": cell_id, "rowId": "r1", "columnId": "c0", "attempt": 1}


@pytest.mark.asyncio
async def test_claim_is_exclusive_under_concurrency(session_factory):
    (cell_id,) = await _seed(session_factory)

    claims = await asyncio.gather(*(cells.claim(cell_id, f"host:{i}") for i in range(8)))

    winners = [c for c in claims if c is not None]
    assert len(winners) == 1
    cell = await _cell(session_factory, cell_id)
    assert cell.attempt == 1
    assert cell.lease_owner == winners[0].worker_id
    assert [e.type for e in await _events(session_factory)] == ["cell_working"]


@pytest.mark.asyncio
async def test_claim_refuses_a_live_lease_and_takes_an_expired_one(session_factory):
    (cell_id,) = await _seed(session_factory)
    first = await cells.claim(cell_id, "host:1")

    assert await cells.claim(cell_id, "host:2") is None

    await _expire_lease(session_factory, cell_id)
    second = await cells.claim(cell_id, "host:2")
    assert second is not None
    assert second.attempt == first.attempt + 1
    cell = await _cell(session_factory, cell_id)
    assert (cell.lease_owner, cell.lease_failures) == ("host:2", 1)


@pytest.mark.asyncio
async def test_claim_leaves_an_exhausted_expired_lease_to_the_reaper(session_factory, monkeypatch):
    monkeypatch.setattr(settings, "max_attempts", 2)
    (cell_id,) = await _seed(session_factory)
    await cells.claim(cell_id, "host:1")
    async with session_factory() as db:
        cell = await db.get(Cell, cell_id)
        cell.lease_failures = 1
        cell.lease_expires_at = time.time() - 1
        await db.commit()

    assert await cells.claim(cell_id, "host:2") is None
    assert (await _cell(session_factory, cell_id)).lease_owner == "host:1"


@pytest.mark.parametrize("status", ["done", "failed"])
@pytest.mark.asyncio
async def test_claim_ignores_finished_cells(session_factory, status):
    (cell_id,) = await _seed(session_factory)
    async with session_factory() as db:
        (await db.get(Cell, cell_id)).status = status
        await db.commit()

    assert await cells.claim(cell_id, "host:1") is None
    assert await _events(session_factory) == []


# ---------------------------------------------------------------------------
# complete / fail fencing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_complete_after_reclaim_is_discarded(session_factory, caplog):
    (cell_id,) = await _seed(session_factory)
    stale = await cells.claim(cell_id, "host:1")
    await _expire_lease(session_factory, cell_id)
    fresh = await cells.claim(cell_id, "host:2")

    assert await cells.complete(stale, {**_RESULT, "answer": "stale"}) is False
    assert await cells.fail(stale, "late failure") is False
    assert "no longer holds the lease" in caplog.text

    cell = await _cell(session_factory, cell_id)
    assert (cell.status, cell.value, cell.lease_owner) == ("working", None, "host:2")

    assert await cells.complete(fresh, _RESULT) is True
    cell = await _cell(session_factory, cell_id)
    assert (cell.status, cell.value) == ("done", "42")
    types = [e.type for e in await _events(session_factory)]
    assert types == ["cell_working", "cell_working", "cell_done", "table_status"]


@pytest.mark.asyncio
async def test_same_owner_with_old_attempt_is_fenced(session_factory):
    """A redelivered message on the same worker must not finish with the old token."""
    (cell_id,) = await _seed(session_factory)
    old = await cells.claim(cell_id, "host:1")
    await _expire_lease(session_factory, cell_id)
    new = await cells.claim(cell_id, "host:1")

    assert await cells.complete(old, _RESULT) is False
    assert await cells.complete(new, _RESULT) is True


@pytest.mark.asyncio
async def test_complete_is_applied_once(session_factory):
    (cell_id,) = await _seed(session_factory)
    claim = await cells.claim(cell_id, "host:1")

    assert await cells.complete(claim, _RESULT) is True
    assert await cells.complete(claim, _RESULT) is False
    assert await cells.fail(claim, "boom") is False
    assert (await _cell(session_factory, cell_id)).status == "done"


@pytest.mark.asyncio
async def test_fail_records_error(session_factory):
    (cell_id,) = await _seed(session_factory)
    claim = await cells.claim(cell_id, "host:1")

    assert await cells.fail(claim, "E" * 1000) is True

    cell = await _cell(session_factory, cell_id)
    assert cell.status == "failed"
    assert cell.error == "E" * cells.ERROR_MAX_CHARS
    evs = await _events(session_factory)
    assert evs[1].type == "cell_failed"
    assert evs[1].payload["error"] == cell.error


# ---------------------------------------------------------------------------
# table done
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_table_done_event_is_emitted_once(session_factory):
    ids = await _seed(session_factory, n_cells=6)
    claims = [await cells.claim(cid, "host:1") for cid in ids]

    outcomes = await asyncio.gather(*(
        cells.complete(c, _RESULT) if i % 2 else cells.fail(c, "nope") for i, c in enumerate(claims)
    ))

    assert all(outcomes)
    evs = await _events(session_factory)
    status_events = [e for e in evs if e.type == "table_status"]
    assert len(status_events) == 1
    assert status_events[0].payload == {"status": "done"}
    assert status_events[0].seq == evs[-1].seq
    assert [e.seq for e in evs] == list(range(1, len(evs) + 1))
    async with session_factory() as db:
        table = await db.get(Table, "t1")
        assert (table.status, table.last_seq) == ("done", len(evs))


@pytest.mark.asyncio
async def test_table_stays_running_while_cells_remain(session_factory):
    ids = await _seed(session_factory, n_cells=2)
    claim = await cells.claim(ids[0], "host:1")
    await cells.complete(claim, _RESULT)

    async with session_factory() as db:
        assert (await db.get(Table, "t1")).status == "running"
    assert "table_status" not in [e.type for e in await _events(session_factory)]


# ---------------------------------------------------------------------------
# reap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reap_requeues_expired_lease(session_factory):
    (cell_id,) = await _seed(session_factory)
    claim = await cells.claim(cell_id, "host:1")
    await _expire_lease(session_factory, cell_id)

    assert await cells.reap() == [cell_id]

    cell = await _cell(session_factory, cell_id)
    assert (cell.status, cell.lease_failures, cell.lease_owner) == ("pending", 1, None)
    evs = await _events(session_factory)
    assert evs[-1].type == "cell_pending"
    assert evs[-1].payload == {"cellId": cell_id, "rowId": "r1", "columnId": "c0"}

    # The worker that lost the lease can no longer finish the cell...
    assert await cells.complete(claim, _RESULT) is False
    # ...and the re-sent task claims it with a new token.
    again = await cells.claim(cell_id, "host:2")
    assert again.attempt == claim.attempt + 1


@pytest.mark.asyncio
async def test_reap_fails_after_max_attempts(session_factory, monkeypatch):
    monkeypatch.setattr(settings, "max_attempts", 2)
    (cell_id,) = await _seed(session_factory)

    await cells.claim(cell_id, "host:1")
    await _expire_lease(session_factory, cell_id)
    assert await cells.reap() == [cell_id]

    await cells.claim(cell_id, "host:1")
    await _expire_lease(session_factory, cell_id)
    assert await cells.reap() == []

    cell = await _cell(session_factory, cell_id)
    assert (cell.status, cell.lease_failures, cell.error) == ("failed", 2, "Lease expired")
    types = [e.type for e in await _events(session_factory)]
    assert types == ["cell_working", "cell_pending", "cell_working", "cell_failed", "table_status"]


@pytest.mark.asyncio
async def test_reap_leaves_live_leases_alone(session_factory):
    (cell_id,) = await _seed(session_factory)
    await cells.claim(cell_id, "host:1")

    assert await cells.reap() == []
    assert (await _cell(session_factory, cell_id)).status == "working"


@pytest.mark.asyncio
async def test_reap_resends_pending_cells_that_were_never_picked_up(session_factory, monkeypatch):
    monkeypatch.setattr(settings, "pending_requeue_seconds", 60.0)
    stale, fresh, unsent = await _seed(session_factory, n_cells=3)
    now = time.time()
    async with session_factory() as db:
        (await db.get(Cell, stale)).enqueued_at = now - 120
        (await db.get(Cell, fresh)).enqueued_at = now - 10
        (await db.get(Cell, unsent)).enqueued_at = None
        await db.commit()

    assert await cells.reap(now) == [stale]
    assert (await _cell(session_factory, stale)).enqueued_at == pytest.approx(now)
    # Re-stamped, so the next pass doesn't send it again.
    assert await cells.reap(now + 1) == []
    assert await _events(session_factory) == []


@pytest.mark.asyncio
async def test_reap_with_an_empty_queue_resends_cells_whose_message_was_lost(session_factory, monkeypatch):
    """A worker killed after taking a message but before claiming leaves the cell
    pending with no message left in the queue; it must not wait out
    pending_requeue_seconds."""
    monkeypatch.setattr(settings, "reaper_interval", 2.0)
    monkeypatch.setattr(settings, "pending_requeue_seconds", 600.0)
    lost, fresh, unsent = await _seed(session_factory, n_cells=3)
    now = time.time()
    async with session_factory() as db:
        (await db.get(Cell, lost)).enqueued_at = now - 30
        (await db.get(Cell, fresh)).enqueued_at = now - 1
        (await db.get(Cell, unsent)).enqueued_at = None
        await db.commit()

    # Messages still queued: only pending_requeue_seconds applies.
    assert await cells.reap(now) == []
    # Queue empty: the cell's message is gone.
    assert await cells.reap(now, queue_empty=True) == [lost]
    assert await cells.reap(now + 1, queue_empty=True) == []
    assert (await _cell(session_factory, lost)).enqueued_at == pytest.approx(now)


@pytest.mark.asyncio
async def test_reap_resends_a_requeued_cell_whose_resend_never_went_out(session_factory, monkeypatch):
    """The reaper commits an expired lease back to pending, then its publish fails."""
    monkeypatch.setattr(settings, "reaper_interval", 2.0)
    (cell_id,) = await _seed(session_factory)
    await cells.claim(cell_id, "host:1")
    await _expire_lease(session_factory, cell_id)
    now = time.time()
    assert await cells.reap(now) == [cell_id]  # ...and this send is lost

    assert await cells.reap(now + 1, queue_empty=True) == []
    assert await cells.reap(now + 3, queue_empty=True) == [cell_id]


@pytest.mark.asyncio
async def test_concurrent_reapers_send_each_cell_once(session_factory):
    ids = await _seed(session_factory, n_cells=3)
    for cid in ids:
        await cells.claim(cid, "host:1")
        await _expire_lease(session_factory, cid)

    results = await asyncio.gather(*(cells.reap() for _ in range(4)))

    sent = [cid for r in results for cid in r]
    assert sorted(sent) == sorted(ids)
    assert [e.type for e in await _events(session_factory)].count("cell_pending") == 3


@pytest.mark.asyncio
async def test_retry_failed_only_touches_failed_cells(session_factory):
    ids = await _seed(session_factory, n_cells=2)
    c0 = await cells.claim(ids[0], "host:1")
    c1 = await cells.claim(ids[1], "host:1")
    await cells.fail(c0, "boom")
    await cells.complete(c1, _RESULT)

    assert await cells.retry_failed("t1") == [ids[0]]
    assert await cells.retry_failed("t1") == []

    async with session_factory() as db:
        assert (await db.get(Table, "t1")).status == "running"
    retried = await cells.claim(ids[0], "host:2")
    assert retried.attempt == 2
