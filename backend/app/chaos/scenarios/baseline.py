"""One worker fills a 5×8 table end to end.

The TPM limit sits a little below the worker's natural token rate, so the
gateway's budget paces the run without the fake ever returning a 429.
"""
from __future__ import annotations

from app.chaos import Harness, ScenarioConfig
from app.chaos.scenarios import QUICK_PROFILE

CONFIG = ScenarioConfig(
    workers=1,
    slots=4,
    tpm_limit=800_000,
    fake_profile=QUICK_PROFILE,
    max_drain_seconds=60,
    timeout=180,
)


async def run(h: Harness) -> None:
    table = await h.create_table(8)
    h.watch(table)
    await h.start(table)
    await h.wait_terminal(table)
