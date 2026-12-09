"""SIGKILL the only worker about 30% of the way through a 5×12 table.

The cells it was running stay `working` until their 8s lease expires; the
reaper (every 2s) re-sends them once the worker is back. Every cell must
still finish exactly once, and only those in-flight cells may run twice.
"""
from __future__ import annotations

import time

from app.chaos import Harness, InvariantResult, RunData, ScenarioConfig
from app.chaos.scenarios import QUICK_PROFILE

CONFIG = ScenarioConfig(
    workers=1,
    slots=4,
    lease_seconds=8,
    reaper_interval=2,
    fake_profile=QUICK_PROFILE,
    max_drain_seconds=80,
    timeout=180,
)

N_COLUMNS = 12
# A cell takes ~2.5s, so one claimed in this window is mid-way through its LLM calls.
CLAIMED_WITHIN = (0.3, 1.2)


async def run(h: Harness) -> None:
    table = await h.create_table(N_COLUMNS)
    h.watch(table)
    await h.start(table)

    target = round(5 * N_COLUMNS * 0.3)

    async def busy_after_target() -> bool:
        cells = await h.cells(table)
        now = time.time()
        running = [c for c in cells if c["status"] == "working"
                   and CLAIMED_WITHIN[0] <= now - (c["updated_at"] or 0) <= CLAIMED_WITHIN[1]]
        return sum(c["status"] == "done" for c in cells) >= target and len(running) >= 2

    await h.wait_for(busy_after_target, timeout=90, interval=0.05,
                     what=f"{target} cells done with cells in flight")
    await h.kill_worker(0)
    await h.sleep(2)
    await h.start_worker(0)
    await h.wait_terminal(table)


def kill_interrupted_cells(run: RunData) -> InvariantResult:
    """The kill hit running cells, and each of them was claimed again and finished."""
    in_flight = set().union(*(cells for _, cells in run.kills_with_in_flight())) if run.kills else set()
    attempts = {c["id"]: (c["attempt"], c["status"]) for c in run.cells}
    unfinished = [cid for cid in in_flight if attempts.get(cid, (0, ""))[1] != "done"]
    reclaimed = [cid for cid in in_flight if attempts.get(cid, (0, ""))[0] >= 2]
    detail = (f"{len(in_flight)} cells in flight at the kill, {len(reclaimed)} re-claimed, "
              f"{len(unfinished)} not done")
    return InvariantResult("kill_interrupted_cells",
                           bool(in_flight) and not unfinished and len(reclaimed) == len(in_flight), detail)


INVARIANTS = [kill_interrupted_cells]
