"""Celery tasks and the worker-side reaper.

Tasks are sync at the Celery boundary. We keep a single long-lived asyncio
event loop per worker process and submit coroutines to it via
`run_coroutine_threadsafe`; every thread slot shares it, along with the
loop-bound clients (DB engine, Redis, LLM gateway). Using `asyncio.run`
per-task instead would trigger 'Event loop is closed' errors on subsequent
tasks because the AsyncOpenAI httpx client retains references to the prior
loop.

The reaper runs on its own thread in every worker process, every
`reaper_interval`, rather than as a queued task: a recovery pass must not
wait behind the cells already queued.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, Coroutine, Optional

from celery.signals import worker_ready, worker_shutdown

from . import cells, orchestrator
from .config import settings
from .queue import CELLS_QUEUE, celery_app
from .workers.cell_worker import fill_cell

_log = logging.getLogger(__name__)

_loop: Optional[asyncio.AbstractEventLoop] = None
_loop_lock = threading.Lock()
_reaper_stop = threading.Event()


def _get_loop() -> asyncio.AbstractEventLoop:
    """Return a single long-lived loop for this worker process, lazily started."""
    global _loop
    with _loop_lock:
        if _loop is None or _loop.is_closed():
            _loop = asyncio.new_event_loop()
            t = threading.Thread(target=_loop.run_forever, daemon=True)
            t.start()
        return _loop


def _run(coro: Coroutine[Any, Any, Any]) -> Any:
    return asyncio.run_coroutine_threadsafe(coro, _get_loop()).result()


@celery_app.task(name="cells.fill", bind=True)
def fill_cell_task(self, cell_id: str) -> None:
    try:
        _run(fill_cell(cell_id))
    except Exception:
        _log.exception("fill_cell_task failed for cell %s", cell_id)
        raise


def queued_message_count() -> int:
    """Messages waiting in the cells queue (not counting ones a worker has taken)."""
    with celery_app.connection_or_acquire() as conn:
        # Declaring is idempotent and reports the queue's depth.
        return conn.default_channel.queue_declare(queue=CELLS_QUEUE).message_count


def reap_once() -> int:
    """One reaper pass: recover expired leases and lost messages, then re-send."""
    try:
        queue_empty = queued_message_count() == 0
    except Exception as exc:
        _log.warning("Could not read the cells queue depth: %r", exc)
        queue_empty = False
    cell_ids = _run(cells.reap(queue_empty=queue_empty))
    if cell_ids:
        _log.info("Reaper re-sending %d cells", len(cell_ids))
    return orchestrator.enqueue_cells(cell_ids)


def _reaper_loop() -> None:
    while not _reaper_stop.wait(settings.reaper_interval):
        try:
            reap_once()
        except Exception:
            _log.exception("Reaper pass failed")


@worker_ready.connect
def _start_reaper(**_: Any) -> None:
    _reaper_stop.clear()
    threading.Thread(target=_reaper_loop, name="cell-reaper", daemon=True).start()


@worker_shutdown.connect
def _stop_reaper(**_: Any) -> None:
    _reaper_stop.set()
