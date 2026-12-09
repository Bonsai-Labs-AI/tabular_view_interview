"""Engine, session factory and transaction helpers.

The API and every worker slot share one SQLite file in WAL mode. The sqlite3
driver keeps its default transaction handling: plain SELECTs run outside a
transaction and the first INSERT/UPDATE/DELETE opens one, so ad-hoc ORM
writes always start with their write statement. Multi-statement state
changes go through `write_session()`, which takes the write lock up front
with BEGIN IMMEDIATE so a transaction never has to upgrade a read lock.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from .config import settings

BUSY_TIMEOUT_MS = 30_000


def _set_sqlite_pragmas(dbapi_conn, connection_record):
    cursor = dbapi_conn.cursor()
    # busy_timeout first: switching journal mode needs a lock of its own.
    cursor.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.close()


def make_engine(url: str, **kwargs) -> AsyncEngine:
    eng = create_async_engine(url, **kwargs)
    if eng.dialect.name == "sqlite":
        event.listen(eng.sync_engine, "connect", _set_sqlite_pragmas)
    return eng


engine = make_engine(settings.database_url)

async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


@asynccontextmanager
async def write_session() -> AsyncIterator[AsyncSession]:
    """A session whose transaction holds the write lock from its first statement.

    The caller commits; anything not committed is rolled back on exit.
    """
    async with async_session() as db:
        if db.bind.dialect.name == "sqlite":
            await db.execute(text("BEGIN IMMEDIATE"))
        yield db


async def init_db():
    from . import models  # noqa: F401
    from .seed_documents import seed_documents
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await seed_documents()


async def get_db():
    async with async_session() as session:
        yield session
