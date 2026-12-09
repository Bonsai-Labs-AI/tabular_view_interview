"""Celery application — broker is Redis, no result backend (workers write
results back to the DB directly).

Delivery is at-least-once (`acks_late`); the cell lease in app.cells makes
duplicate deliveries harmless. Each worker process also runs the reaper
(app.tasks), which recovers cells whose worker died or whose message never
arrived.
"""
from __future__ import annotations

from typing import Any, Optional

from celery import Celery, bootsteps

from .config import settings

CELLS_QUEUE = "cells"

# How often the consumer re-checks for free slots; see PromptRefill.
REFILL_POLL_SECONDS = 0.05

celery_app = Celery(
    "arbitrator",
    broker=settings.celery_broker_url,
    include=["app.tasks"],
)

celery_app.conf.update(
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    task_default_queue=CELLS_QUEUE,
    broker_connection_retry_on_startup=True,
    broker_transport_options={
        "visibility_timeout": settings.broker_visibility_timeout,
        # A stalled Redis fails a publish instead of hanging it; the reaper
        # re-sends whatever was not published.
        "socket_timeout": settings.broker_socket_timeout,
        "socket_connect_timeout": settings.broker_socket_timeout,
    },
)


def _noop() -> None:
    pass


class PromptRefill(bootsteps.StartStopStep):
    """Fetch the next message as soon as a thread slot frees up.

    With one prefetched message per slot, the consumer stops reading from the
    broker while every slot is busy and resumes on its next event-loop pass.
    Thread-pool tasks ack from their own threads, which does not wake that
    loop, so without a short timer a free slot waits for the loop's next
    scheduled timer (about a second or two) before it gets work.
    """

    requires = {"celery.worker.consumer.tasks:Tasks"}

    def __init__(self, parent: Any, **kwargs: Any) -> None:
        super().__init__(parent, **kwargs)
        self._timer: Optional[Any] = None

    def start(self, c: Any) -> None:
        # Re-registered on every (re)connect: a reconnect resets the loop's timers.
        if c.hub is not None:
            self._timer = c.hub.call_repeatedly(REFILL_POLL_SECONDS, _noop)

    def stop(self, c: Any) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None


celery_app.steps["consumer"].add(PromptRefill)
