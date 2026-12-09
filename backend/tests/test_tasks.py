"""Tests for the Celery task wrappers, the worker-side reaper and queue configuration.

The tasks are sync; they run their coroutines on the worker's shared event
loop. We test that this glue is correct by patching the coroutines.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app import tasks


def test_fill_cell_task_runs_async_fill_cell():
    """The sync Celery task should drive fill_cell to completion."""
    invocations: list[str] = []

    async def fake_fill(cell_id: str) -> None:
        invocations.append(cell_id)

    with patch("app.tasks.fill_cell", side_effect=fake_fill):
        # Run the underlying function directly (bypassing Celery dispatch).
        tasks.fill_cell_task.run("cell-xyz")

    assert invocations == ["cell-xyz"]


def test_fill_cell_task_propagates_exception():
    async def boom(cell_id: str) -> None:
        raise RuntimeError("kaboom")

    with patch("app.tasks.fill_cell", side_effect=boom):
        with pytest.raises(RuntimeError, match="kaboom"):
            tasks.fill_cell_task.run("cell-xyz")


def _fake_reap(seen: list[bool], ids: list[str]):
    async def fake_reap(now=None, *, queue_empty=False):
        seen.append(queue_empty)
        return ids
    return fake_reap


@pytest.mark.parametrize("depth, queue_empty", [(0, True), (3, False)])
def test_reap_once_resends_reaped_cells_and_reports_queue_state(monkeypatch, depth, queue_empty):
    seen: list[bool] = []
    sent: list[str] = []
    monkeypatch.setattr(tasks.cells, "reap", _fake_reap(seen, ["a", "b"]))
    monkeypatch.setattr(tasks, "queued_message_count", lambda: depth)
    monkeypatch.setattr(tasks.orchestrator, "enqueue_cell", sent.append)

    assert tasks.reap_once() == 2
    assert sent == ["a", "b"]
    assert seen == [queue_empty]


def test_reap_once_treats_an_unreadable_queue_as_busy(monkeypatch):
    def broker_down() -> int:
        raise ConnectionError("redis unavailable")

    seen: list[bool] = []
    monkeypatch.setattr(tasks.cells, "reap", _fake_reap(seen, []))
    monkeypatch.setattr(tasks, "queued_message_count", broker_down)

    assert tasks.reap_once() == 0
    assert seen == [False]


def test_worker_runs_the_reaper_until_shutdown(monkeypatch):
    from app.config import settings

    passes = threading.Semaphore(0)

    def counting_pass() -> int:
        passes.release()
        return 0

    monkeypatch.setattr(settings, "reaper_interval", 0.01)
    monkeypatch.setattr(tasks, "reap_once", counting_pass)
    tasks._start_reaper()
    try:
        assert passes.acquire(timeout=5) and passes.acquire(timeout=5)
    finally:
        tasks._stop_reaper()


def test_reaper_survives_a_failed_pass(monkeypatch):
    from app.config import settings

    calls: list[int] = []
    recovered = threading.Event()

    def flaky_pass() -> int:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("database unavailable")
        recovered.set()
        return 0

    monkeypatch.setattr(settings, "reaper_interval", 0.01)
    monkeypatch.setattr(tasks, "reap_once", flaky_pass)
    tasks._start_reaper()
    try:
        assert recovered.wait(timeout=5)
    finally:
        tasks._stop_reaper()


def test_queue_config():
    from app.config import settings
    from app.queue import PromptRefill, celery_app

    assert "reap-cells" not in (celery_app.conf.beat_schedule or {})
    options = celery_app.conf.broker_transport_options
    assert options["visibility_timeout"] == settings.broker_visibility_timeout
    assert options["socket_timeout"] == options["socket_connect_timeout"] == settings.broker_socket_timeout
    assert celery_app.conf.task_acks_late and celery_app.conf.task_reject_on_worker_lost
    assert celery_app.conf.worker_prefetch_multiplier == 1
    assert PromptRefill in celery_app.steps["consumer"]


class _FakeTimerEntry:
    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


class _FakeHub:
    def __init__(self) -> None:
        self.calls: list[tuple[float, object]] = []

    def call_repeatedly(self, secs, fun):
        self.calls.append((secs, fun))
        return _FakeTimerEntry()


def test_prompt_refill_keeps_the_consumer_loop_ticking():
    from app.queue import REFILL_POLL_SECONDS, PromptRefill

    hub = _FakeHub()
    consumer = SimpleNamespace(hub=hub)
    step = PromptRefill(consumer)

    step.start(consumer)
    assert [secs for secs, _ in hub.calls] == [REFILL_POLL_SECONDS]
    entry = step._timer
    step.stop(consumer)
    assert entry.cancelled

    # Re-registered after a reconnect restarts the consumer.
    step.start(consumer)
    assert len(hub.calls) == 2


def test_prompt_refill_is_a_noop_without_an_event_loop():
    from app.queue import PromptRefill

    consumer = SimpleNamespace(hub=None)
    step = PromptRefill(consumer)
    step.start(consumer)
    step.stop(consumer)
