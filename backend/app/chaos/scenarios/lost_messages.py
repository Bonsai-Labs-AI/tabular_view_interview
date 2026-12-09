"""Three waiting messages vanish from the broker while a 5×10 table runs.

Their cells stay pending with nothing left to deliver them, the state a
worker leaves behind when it dies between taking a message and claiming the
cell. Once the queue has drained, the reaper sees it empty and re-sends
them: the table finishes with every cell done exactly once, long before
`pending_requeue_seconds`.
"""
from __future__ import annotations

from app.chaos import Harness, InvariantResult, RunData, ScenarioConfig
from app.chaos.scenarios import QUICK_PROFILE

CONFIG = ScenarioConfig(
    workers=1,
    slots=4,
    reaper_interval=2,
    fake_profile=QUICK_PROFILE,
    max_drain_seconds=60,
    timeout=180,
)

N_LOST = 3
LOST_MARK = "lost "


async def run(h: Harness) -> None:
    table = await h.create_table(10)
    h.watch(table)
    await h.start(table)
    await h.lose_queued_messages(N_LOST)
    await h.wait_terminal(table)


def messages_were_lost(run: RunData) -> InvariantResult:
    """The scenario really removed the messages it meant to."""
    lost = [int(name.split()[1]) for name, _ in run.marks if name.startswith(LOST_MARK)]
    return InvariantResult("messages_lost", lost == [N_LOST], f"removed {sum(lost)} of {N_LOST} messages")


INVARIANTS = [messages_were_lost]
