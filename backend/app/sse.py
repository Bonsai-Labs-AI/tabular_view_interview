"""Redis pub/sub wake-ups for server-sent events.

Cell workers run in separate Celery worker processes. Events themselves live
in the DB (app.events); after committing one, the writer publishes `{"seq"}`
on a Redis channel per table_id so SSE tails re-read the log right away.

- `publish(table_id, message)` — fire-and-forget publish from any process
- `subscribe(table_id)` — async context manager yielding a PubSub object the
  caller can iterate with `get_message`
- `subscribe_or_none(table_id)` — the same, but yields None when Redis is
  unreachable so the caller can fall back to polling
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

import anyio
from redis.asyncio import Redis
from redis.asyncio.client import PubSub

from .config import settings


_log = logging.getLogger(__name__)

_CHANNEL_PREFIX = "table-events"
CLEANUP_SECONDS = 5.0

_client: Optional[Redis] = None


def _channel(table_id: str) -> str:
    return f"{_CHANNEL_PREFIX}:{table_id}"


def get_redis() -> Redis:
    """Module-level lazy singleton. Tests monkeypatch this to inject fakeredis."""
    global _client
    if _client is None:
        _client = Redis.from_url(settings.redis_url, decode_responses=True, socket_connect_timeout=5.0)
    return _client


async def publish(table_id: str, event: dict) -> None:
    client = get_redis()
    await client.publish(_channel(table_id), json.dumps(event))


@asynccontextmanager
async def subscribe(table_id: str) -> AsyncIterator[PubSub]:
    client = get_redis()
    pubsub = client.pubsub()
    try:
        await pubsub.subscribe(_channel(table_id))
        # Drain the subscribe ack so callers using get_message with
        # ignore_subscribe_messages=True don't see a spurious None on first read.
        await pubsub.get_message(timeout=1.0)
        yield pubsub
    finally:
        await _release(pubsub, table_id)


@asynccontextmanager
async def subscribe_or_none(table_id: str) -> AsyncIterator[Optional[PubSub]]:
    client = get_redis()
    pubsub = client.pubsub()
    subscribed = False
    try:
        try:
            await pubsub.subscribe(_channel(table_id))
            await pubsub.get_message(timeout=1.0)
            subscribed = True
        except Exception as exc:
            _log.warning("Redis subscribe for table %s failed, polling instead: %r", table_id, exc)
        yield pubsub if subscribed else None
    finally:
        await _release(pubsub, table_id if subscribed else None)


async def _release(pubsub: PubSub, table_id: Optional[str]) -> None:
    """Unsubscribe and hand the connection back to the pool.

    Shielded: when a client disconnects, the server cancels the stream and
    keeps cancelling every await until it unwinds. Without the shield the
    cleanup would be cut short and the connection never returned to the pool.
    """
    with anyio.move_on_after(CLEANUP_SECONDS, shield=True):
        if table_id is not None:
            try:
                await pubsub.unsubscribe(_channel(table_id))
            except Exception:
                pass
        await _close_quietly(pubsub)


async def _close_quietly(pubsub: PubSub) -> None:
    try:
        await pubsub.aclose()
    except Exception:
        pass


async def reset_client() -> None:
    """Drop the cached client. Used in tests between cases."""
    global _client
    if _client is not None:
        try:
            await _client.aclose()
        except Exception:
            pass
        _client = None
