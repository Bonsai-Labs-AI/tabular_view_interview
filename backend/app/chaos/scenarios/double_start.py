"""/start is called twice at once on a 5×10 table, then a third time 2s later.

Starting a running table must not dispatch anything twice: the three calls
together send each cell once, every cell runs its agent once and gets
exactly one cell_done.
"""
from __future__ import annotations

import asyncio

from app.chaos import Harness, InvariantResult, RunData, ScenarioConfig
from app.chaos.scenarios import QUICK_PROFILE

CONFIG = ScenarioConfig(
    workers=1,
    slots=4,
    fake_profile=QUICK_PROFILE,
    max_drain_seconds=60,
    timeout=180,
)

SENT_MARK = "start sent "


async def run(h: Harness) -> None:
    table = await h.create_table(10)
    h.watch(table)
    responses = list(await asyncio.gather(h.start(table), h.start(table)))
    await h.sleep(2)
    responses.append(await h.start(table))
    h.mark("third start")
    for r in responses:
        h.mark(f"{SENT_MARK}{r['cell_count']}")
    await h.wait_terminal(table)


def cells_sent_once(run: RunData) -> InvariantResult:
    """The /start calls together dispatched each cell exactly once."""
    sent = [int(name[len(SENT_MARK):]) for name, _ in run.marks if name.startswith(SENT_MARK)]
    detail = f"/start calls sent {' + '.join(map(str, sent)) or 'nothing'} for {len(run.cells)} cells"
    return InvariantResult("cells_sent_once", len(sent) == 3 and sum(sent) == len(run.cells), detail)


INVARIANTS = [cells_sent_once]
