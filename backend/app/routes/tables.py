import asyncio
import json
import logging
from typing import AsyncIterator, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .. import events, llm, orchestrator, sse
from ..config import settings
from ..database import async_session, get_db
from ..models import Cell, Row, Table, TableColumn
from ..schemas import (
    CellOut,
    ColumnDef,
    ColumnOut,
    CreateTableRequest,
    ProposeColumnsRequest,
    ProposeColumnsResponse,
    RenameColumnRequest,
    RowOut,
    TableOut,
)

router = APIRouter()
_log = logging.getLogger(__name__)

# The SSE tail re-reads the event log at least this often, even without a
# Redis wake-up, and sends a keep-alive comment after this much silence.
TAIL_POLL_SECONDS = 2.0
PING_SECONDS = 15.0

PREDEFINED_ROWS = [
    {"id": "arb_1", "name": "Prof. Eleanor Vance"},
    {"id": "arb_2", "name": "Hon. Michael Torres (Ret.)"},
    {"id": "arb_3", "name": "Dr. Amara Okonkwo"},
    {"id": "arb_4", "name": "James Whitfield, Esq."},
    {"id": "arb_5", "name": "Dr. Yuki Tanaka"},
]


@router.post("/propose-columns", response_model=ProposeColumnsResponse)
async def propose_columns(req: ProposeColumnsRequest):
    client = llm.client()
    arbitrator_names = [r["name"] for r in PREDEFINED_ROWS]

    response = await client.chat.completions.create(
        model=settings.agent_model,
        # Chat Completions only allows function tools on this model with reasoning off.
        reasoning_effort="none",
        messages=[
            {
                "role": "user",
                "content": (
                    f"Research goal: {req.research_goal}\n\n"
                    f"Arbitrators to compare: {', '.join(arbitrator_names)}\n\n"
                    "Propose 4–6 research columns for this comparison table. "
                    "Each column should be a distinct research dimension that can be investigated from "
                    "each arbitrator's document corpus (CVs, awards, dissents, hearing transcripts, "
                    "articles and news coverage)."
                ),
            }
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "propose_columns",
                    "description": "Propose research columns for the arbitrator comparison table",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "columns": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "name": {"type": "string"},
                                        "description": {"type": "string"},
                                        "output_type": {
                                            "type": "string",
                                            "enum": ["short_text", "long_text", "boolean", "number", "date", "list"],
                                        },
                                        "required_evidence": {"type": "boolean"},
                                    },
                                    "required": ["name", "description", "output_type", "required_evidence"],
                                },
                                "minItems": 4,
                                "maxItems": 6,
                            }
                        },
                        "required": ["columns"],
                    },
                },
            }
        ],
        tool_choice={"type": "function", "function": {"name": "propose_columns"}},
    )

    tc = response.choices[0].message.tool_calls[0]
    columns = [ColumnDef(**c) for c in json.loads(tc.function.arguments)["columns"]]
    return ProposeColumnsResponse(columns=columns)


@router.post("", response_model=TableOut)
async def create_table(req: CreateTableRequest, db: AsyncSession = Depends(get_db)):
    table = Table(research_goal=req.research_goal, status="draft")
    db.add(table)
    await db.flush()

    rows = []
    for r in PREDEFINED_ROWS:
        row = Row(table_id=table.id, arbitrator_id=r["id"], name=r["name"])
        db.add(row)
        rows.append(row)

    columns = []
    for col_def in req.columns:
        col = TableColumn(
            table_id=table.id,
            name=col_def.name,
            description=col_def.description,
            output_type=col_def.output_type,
            required_evidence=col_def.required_evidence,
        )
        db.add(col)
        columns.append(col)

    await db.flush()

    cells = []
    for row in rows:
        for col in columns:
            cell = Cell(
                table_id=table.id,
                row_id=row.id,
                column_id=col.id,
                status="pending",
            )
            db.add(cell)
            cells.append(cell)

    await db.commit()
    await db.refresh(table)

    return TableOut(
        id=table.id,
        research_goal=table.research_goal,
        status=table.status,
        last_seq=table.last_seq,
        rows=[RowOut.model_validate(r) for r in rows],
        columns=[ColumnOut.model_validate(c) for c in columns],
        cells=[CellOut.model_validate(c) for c in cells],
    )


@router.get("/{table_id}", response_model=TableOut)
async def get_table(table_id: str, db: AsyncSession = Depends(get_db)):
    # Read the table (and its last_seq) before the cells: a change that lands
    # in between is then also replayed from last_seq, never missed.
    table = await db.get(Table, table_id)
    if not table:
        raise HTTPException(status_code=404, detail="Table not found")

    rows_result = await db.execute(select(Row).where(Row.table_id == table_id))
    columns_result = await db.execute(select(TableColumn).where(TableColumn.table_id == table_id))
    cells_result = await db.execute(select(Cell).where(Cell.table_id == table_id))

    return TableOut(
        id=table.id,
        research_goal=table.research_goal,
        status=table.status,
        last_seq=table.last_seq,
        rows=[RowOut.model_validate(r) for r in rows_result.scalars()],
        columns=[ColumnOut.model_validate(c) for c in columns_result.scalars()],
        cells=[CellOut.model_validate(c) for c in cells_result.scalars()],
    )


async def _require_table(db: AsyncSession, table_id: str) -> Table:
    table = await db.get(Table, table_id)
    if not table:
        raise HTTPException(status_code=404, detail="Table not found")
    return table


@router.post("/{table_id}/start")
async def start_table(table_id: str, db: AsyncSession = Depends(get_db)):
    await _require_table(db, table_id)
    try:
        count = await orchestrator.start_table(table_id)
    except orchestrator.DispatchError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "started", "cell_count": count}


@router.post("/{table_id}/retry-failed")
async def retry_failed(table_id: str, db: AsyncSession = Depends(get_db)):
    await _require_table(db, table_id)
    try:
        count = await orchestrator.retry_failed(table_id)
    except orchestrator.DispatchError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    # The retry's events can follow the table's previous "done" on the
    # stream; `last_seq` tells the client how far to follow it.
    async with async_session() as fresh:
        last_seq = await fresh.scalar(select(Table.last_seq).where(Table.id == table_id))
    return {"status": "retrying", "cell_count": count, "last_seq": last_seq or 0}


@router.patch("/{table_id}/columns/{column_id}", response_model=ColumnOut)
async def rename_column(
    table_id: str,
    column_id: str,
    req: RenameColumnRequest,
    db: AsyncSession = Depends(get_db),
):
    col = await db.get(TableColumn, column_id)
    if not col or col.table_id != table_id:
        raise HTTPException(status_code=404, detail="Column not found")
    col.name = req.name
    await db.commit()
    await db.refresh(col)
    return ColumnOut.model_validate(col)


def _parse_seq(value: Optional[str]) -> int:
    try:
        return max(0, int(value)) if value else 0
    except ValueError:
        return 0


async def _wait_for_wakeup(pubsub, timeout: float) -> None:
    if pubsub is None:
        await asyncio.sleep(timeout)
        return
    await pubsub.get_message(ignore_subscribe_messages=True, timeout=timeout)


async def _read_frames(table_id: str, after: int) -> list[tuple[int, str]]:
    async with async_session() as db:
        batch = await events.read_after(db, table_id, after)
    return [(ev.seq, f"id: {ev.seq}\ndata: {json.dumps(events.to_wire(ev))}\n\n") for ev in batch]


async def stream_events(table_id: str, after: int) -> AsyncIterator[str]:
    """Replay the table's events after `after`, then follow new ones.

    The DB log is authoritative; a Redis message only cuts the wait short.
    If Redis is unavailable the tail falls back to polling.
    """
    last_seq = after
    loop = asyncio.get_running_loop()
    last_sent = loop.time()
    async with sse.subscribe_or_none(table_id) as pubsub:
        while True:
            # Shielded so a client disconnect never abandons a connection mid-query.
            batch = await asyncio.shield(_read_frames(table_id, last_seq))
            for seq, frame in batch:
                yield frame
                last_seq = seq
            if batch:
                last_sent = loop.time()
                continue

            if loop.time() - last_sent >= PING_SECONDS:
                yield ": ping\n\n"
                last_sent = loop.time()
            try:
                await _wait_for_wakeup(pubsub, TAIL_POLL_SECONDS)
            except Exception as exc:
                _log.warning("Event wake-up channel for table %s lost, polling: %r", table_id, exc)
                pubsub = None


@router.get("/{table_id}/events")
async def table_events(
    table_id: str,
    after: Optional[str] = Query(None),
    last_event_id: Optional[str] = Header(None),
):
    # A short-lived session: the stream itself must not pin a connection.
    async with async_session() as db:
        await _require_table(db, table_id)
    start = max(_parse_seq(last_event_id), _parse_seq(after), 0)
    return StreamingResponse(
        stream_events(table_id, start),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
