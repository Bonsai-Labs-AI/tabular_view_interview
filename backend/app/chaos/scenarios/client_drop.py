"""The SSE client loses its connection twice for 3s while a 5×10 table runs.

Each time it reconnects with Last-Event-ID, and its final view must match
the database with no gaps or repeats in the event sequence.
"""
from __future__ import annotations

from app.chaos import Harness, ScenarioConfig
from app.chaos.scenarios import QUICK_PROFILE

CONFIG = ScenarioConfig(
    workers=1,
    slots=4,
    fake_profile=QUICK_PROFILE,
    max_drain_seconds=60,
    timeout=180,
)

N_COLUMNS = 10


async def run(h: Harness) -> None:
    table = await h.create_table(N_COLUMNS)
    h.watch(table)
    await h.start(table)

    for fraction in (0.25, 0.6):
        target = round(5 * N_COLUMNS * fraction)

        async def progressed(target: int = target) -> bool:
            return await h.count(table, "done") >= target

        await h.wait_for(progressed, timeout=90, what=f"{target} cells done")
        await h.drop_stream(table, 3)
        h.mark(f"drop at {target} done")
        await h.sleep(3)

    await h.wait_terminal(table)
