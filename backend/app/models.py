import uuid
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)

from .database import Base


def _new_id() -> str:
    return str(uuid.uuid4())


class Table(Base):
    __tablename__ = "tables"

    id = Column(String, primary_key=True, default=_new_id)
    research_goal = Column(String, nullable=False)
    status = Column(String, default="draft")  # draft | running | done
    last_seq = Column(Integer, nullable=False, default=0)  # seq of the newest Event


class Row(Base):
    __tablename__ = "rows"

    id = Column(String, primary_key=True, default=_new_id)
    table_id = Column(String, ForeignKey("tables.id"), nullable=False)
    arbitrator_id = Column(String, nullable=False, index=True)
    name = Column(String, nullable=False)


class TableColumn(Base):
    __tablename__ = "columns"

    id = Column(String, primary_key=True, default=_new_id)
    table_id = Column(String, ForeignKey("tables.id"), nullable=False)
    name = Column(String, nullable=False)
    description = Column(String, default="")
    output_type = Column(String, default="short_text")
    required_evidence = Column(Boolean, default=False)


class Cell(Base):
    """One (row, column) answer. Status transitions live in app.cells."""

    __tablename__ = "cells"
    __table_args__ = (
        UniqueConstraint("table_id", "row_id", "column_id"),
        Index("ix_cells_table_status", "table_id", "status"),
        Index("ix_cells_status_lease", "status", "lease_expires_at"),
    )

    id = Column(String, primary_key=True, default=_new_id)
    table_id = Column(String, ForeignKey("tables.id"), nullable=False)
    row_id = Column(String, ForeignKey("rows.id"), nullable=False)
    column_id = Column(String, ForeignKey("columns.id"), nullable=False)
    status = Column(String, default="pending")  # pending | working | done | failed
    value = Column(String)
    confidence = Column(String)
    reasoning = Column(String)
    citations = Column(JSON)  # list of resolved chunk citations, see schemas.Citation

    attempt = Column(Integer, nullable=False, default=0)  # fencing token, +1 per claim
    lease_owner = Column(String)  # "<hostname>:<pid>" of the claiming worker
    lease_expires_at = Column(Float)
    lease_failures = Column(Integer, nullable=False, default=0)  # expiries since last (re)start
    enqueued_at = Column(Float)  # when a fill task was last sent
    updated_at = Column(Float)
    error = Column(String)  # short sanitized message for failed cells


class Event(Base):
    """Append-only per-table event log; `seq` is dense and starts at 1."""

    __tablename__ = "events"
    __table_args__ = (UniqueConstraint("table_id", "seq"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    table_id = Column(String, ForeignKey("tables.id"), nullable=False, index=True)
    seq = Column(Integer, nullable=False)
    type = Column(String, nullable=False)
    payload = Column(JSON, nullable=False)
    created_at = Column(Float, nullable=False)


class Document(Base):
    __tablename__ = "documents"

    id = Column(String, primary_key=True, default=_new_id)
    arbitrator_id = Column(String, nullable=False, index=True)
    doc_type = Column(String, nullable=False)
    filename = Column(String, nullable=False)
    content = Column(String, nullable=False)
