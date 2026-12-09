"""Everything a run produced, collected after the scenario finishes.

Invariants and the report are pure functions of a `RunData`, so they can be
unit-tested with synthetic data.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional

from .replica import Replica, ReceivedEvent
from .scenario import ScenarioConfig


@dataclass
class ReplicaRecord:
    table_id: str
    events: list[ReceivedEvent]
    connects: int = 1
    drops: list[tuple[float, float]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @classmethod
    def from_replica(cls, r: Replica) -> "ReplicaRecord":
        return cls(table_id=r.table_id, events=list(r.events), connects=r.connects,
                   drops=list(r.drops), errors=list(r.errors))


@dataclass
class Kill:
    worker: int
    t: float


@dataclass
class TableTiming:
    started_at: Optional[float] = None
    first_done_at: Optional[float] = None
    done_at: Optional[float] = None

    @property
    def drain_seconds(self) -> Optional[float]:
        if self.started_at is None or self.done_at is None:
            return None
        return self.done_at - self.started_at


@dataclass
class RunData:
    config: ScenarioConfig
    tables: list[dict[str, Any]] = field(default_factory=list)
    cells: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    ledger: list[dict[str, Any]] = field(default_factory=list)
    replicas: list[ReplicaRecord] = field(default_factory=list)
    marks: list[tuple[str, float]] = field(default_factory=list)
    kills: list[Kill] = field(default_factory=list)
    start_calls: dict[str, float] = field(default_factory=dict)
    logs: dict[str, str] = field(default_factory=dict)
    fake_stats: dict[str, Any] = field(default_factory=dict)
    started_at: float = 0.0
    ended_at: float = 0.0
    error: Optional[str] = None

    # ---------------------------------------------------------------- lookups

    def cell_table(self) -> dict[str, str]:
        return {c["id"]: c["table_id"] for c in self.cells}

    def cells_of(self, table_id: str) -> list[dict[str, Any]]:
        return [c for c in self.cells if c["table_id"] == table_id]

    def events_of(self, table_id: str) -> list[dict[str, Any]]:
        return sorted((e for e in self.events if e["table_id"] == table_id), key=lambda e: e["seq"])

    def calls_for_table(self, table_id: str, after: Optional[float] = None) -> list[dict[str, Any]]:
        """Ledger entries for this table's cells, optionally only those started after `after`."""
        owner = self.cell_table()
        return [e for e in self.ledger
                if owner.get(e.get("cell_id") or "") == table_id and (after is None or e["t_start"] >= after)]

    def synthesis_counts(self) -> Counter[str]:
        """Successful synthesis calls per cell: one per completed execution of the agent."""
        return Counter(e["cell_id"] for e in self.ledger
                       if e.get("kind") == "synthesis" and e.get("status") == 200 and e.get("cell_id"))

    def mark_time(self, name: str) -> Optional[float]:
        return next((t for n, t in self.marks if n == name), None)

    # ---------------------------------------------------------------- kills

    def in_flight_at(self, t: float) -> set[str]:
        """Cells whose agent had started calling the LLM by `t` but were not yet done.

        A cell counts when it has a ledger entry starting at or before `t` and
        no `cell_done` event committed at or before `t`.
        """
        started = {e["cell_id"] for e in self.ledger if e.get("cell_id") and e["t_start"] <= t}
        done = {e["payload"].get("cellId") for e in self.events
                if e["type"] == "cell_done" and (e.get("created_at") or 0.0) <= t}
        return started - done

    def kills_with_in_flight(self) -> list[tuple[Kill, set[str]]]:
        return [(k, self.in_flight_at(k.t)) for k in self.kills]

    # ---------------------------------------------------------------- timings

    def table_timings(self) -> dict[str, TableTiming]:
        """Per-table start → first cell done → table done, from the replica receive times.

        `started_at` is the harness's first /start call. DB event timestamps fill
        in whatever no replica received.
        """
        out: dict[str, TableTiming] = {}
        for t in self.tables:
            tid = t["id"]
            received = [(e.t, e.type, e.data) for e in
                        sorted((e for r in self.replicas if r.table_id == tid for e in r.events), key=lambda e: e.t)]
            stored = [(e.get("created_at"), e["type"], e["payload"]) for e in self.events_of(tid)]
            timing = TableTiming(started_at=self.start_calls.get(tid))
            for source in (received, stored):
                if timing.started_at is None:
                    timing.started_at = _first(source, "table_status", "running")
                if timing.first_done_at is None:
                    timing.first_done_at = _first(source, "cell_done")
                if timing.done_at is None:
                    timing.done_at = _first(source, "table_status", "done")
            out[tid] = timing
        return out


def _first(events: list[tuple[Optional[float], str, dict]], type_: str, status: Optional[str] = None) -> Optional[float]:
    return next((t for t, ty, data in events
                 if ty == type_ and (status is None or data.get("status") == status)), None)
