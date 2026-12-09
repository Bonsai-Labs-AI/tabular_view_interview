"""Built-in run checks. Each takes a `RunData` and returns an `InvariantResult`.

Scenarios can append their own via `INVARIANTS` and skip built-ins via `SKIP`.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Collection, Sequence

from .replica import apply_events
from .rundata import RunData

TERMINAL = ("done", "failed")
_LOCK_ERROR = re.compile(r"database is locked", re.IGNORECASE)


@dataclass
class InvariantResult:
    name: str
    passed: bool
    detail: str = ""
    skipped: bool = False

    @property
    def label(self) -> str:
        return "SKIP" if self.skipped else ("PASS" if self.passed else "FAIL")


Invariant = Callable[[RunData], InvariantResult]


def cells_terminal(run: RunData) -> InvariantResult:
    stuck = Counter(c["status"] for c in run.cells if c["status"] not in TERMINAL)
    n = len(run.cells)
    detail = f"{n - sum(stuck.values())}/{n} cells terminal"
    if stuck:
        detail += " (" + ", ".join(f"{k}={v}" for k, v in sorted(stuck.items())) + ")"
    return InvariantResult("cells_terminal", n > 0 and not stuck, detail)


def all_done(run: RunData) -> InvariantResult:
    if not run.config.expect_all_done:
        return InvariantResult("all_done", True, "not expected", skipped=True)
    failed = [c for c in run.cells if c["status"] == "failed"]
    detail = f"{len(failed)} failed"
    if failed:
        errors = Counter((c.get("error") or "")[:80] for c in failed)
        detail += ": " + "; ".join(f"{e or '?'} x{k}" for e, k in errors.most_common(3))
    return InvariantResult("all_done", not failed, detail)


def single_result(run: RunData) -> InvariantResult:
    done_events = Counter(e["payload"].get("cellId") for e in run.events if e["type"] == "cell_done")
    done = [c["id"] for c in run.cells if c["status"] == "done"]
    bad = {cid: done_events.get(cid, 0) for cid in done if done_events.get(cid, 0) != 1}
    detail = f"{len(done) - len(bad)}/{len(done)} done cells with exactly one cell_done"
    if bad:
        detail += " (counts: " + ", ".join(f"{cid[:8]}={n}" for cid, n in list(bad.items())[:5]) + ")"
    return InvariantResult("single_result", not bad, detail)


def duplicate_executions(run: RunData) -> InvariantResult:
    repeated = {cid for cid, n in run.synthesis_counts().items() if n > 1}
    allowed = set().union(*(cells for _, cells in run.kills_with_in_flight())) if run.kills else set()
    detail = f"{len(repeated)} cells executed more than once, {len(allowed)} in flight at kills"
    unexplained = repeated - allowed
    if unexplained:
        detail += f" ({len(unexplained)} not in flight at any kill)"
    return InvariantResult("duplicate_executions", len(repeated) <= len(allowed), detail)


def stream_matches_db(run: RunData) -> InvariantResult:
    if not run.replicas:
        return InvariantResult("stream_matches_db", True, "no replicas", skipped=True)
    tables = {t["id"]: t for t in run.tables}
    problems: list[str] = []
    for i, r in enumerate(run.replicas):
        table = tables.get(r.table_id)
        if table is None:
            problems.append(f"replica {i}: table missing from DB")
            continue
        last_seq = int(table.get("last_seq") or 0)
        seqs = [e.seq for e in r.events]
        if seqs != list(range(1, last_seq + 1)):
            problems.append(f"replica {i}: {_seq_problem(seqs, last_seq)}")
        state = apply_events(r.events)
        if state.table_status != table.get("status"):
            problems.append(f"replica {i}: table {state.table_status} != db {table.get('status')}")
        mismatched = 0
        for c in run.cells_of(r.table_id):
            seen = state.cells.get(c["id"], {})
            if seen.get("status") != c["status"] or (c["status"] == "done" and seen.get("value") != c.get("value")):
                mismatched += 1
        if mismatched:
            problems.append(f"replica {i}: {mismatched} cells differ from db")
    events = sum(len(r.events) for r in run.replicas)
    reconnects = sum(max(0, r.connects - 1) for r in run.replicas)
    detail = f"{len(run.replicas)} replicas, {events} events, {reconnects} reconnects"
    if problems:
        detail += ": " + "; ".join(problems[:4])
    return InvariantResult("stream_matches_db", not problems, detail)


def _seq_problem(seqs: list[int], last_seq: int) -> str:
    seen = Counter(seqs)
    dupes = sorted(s for s, n in seen.items() if n > 1)
    missing = sorted(set(range(1, last_seq + 1)) - set(seen))
    parts = [f"got {len(seqs)} events for last_seq {last_seq}"]
    if missing:
        parts.append(f"missing {_ranges(missing)}")
    if dupes:
        parts.append(f"duplicated {_ranges(dupes)}")
    if not missing and not dupes:
        parts.append("out of order" if set(seqs) <= set(range(1, last_seq + 1)) else "beyond last_seq")
    return ", ".join(parts)


def _ranges(xs: list[int]) -> str:
    out: list[str] = []
    start = prev = xs[0]
    for x in xs[1:] + [None]:  # type: ignore[list-item]
        if x is not None and x == prev + 1:
            prev = x
            continue
        out.append(str(start) if start == prev else f"{start}-{prev}")
        if x is not None:
            start = prev = x
    return ",".join(out[:6]) + ("…" if len(out) > 6 else "")


def rate_limits(run: RunData) -> InvariantResult:
    requests = len(run.ledger)
    rejected = sum(1 for e in run.ledger if e.get("status") == 429)
    ratio = rejected / requests if requests else 0.0
    detail = f"{rejected}/{requests} requests got 429 ({ratio:.1%}, max {run.config.max_429_ratio:.1%})"
    return InvariantResult("rate_limits", ratio <= run.config.max_429_ratio, detail)


def drain_time(run: RunData) -> InvariantResult:
    limit = run.config.max_drain_seconds
    if limit is None:
        return InvariantResult("drain_time", True, "no limit set", skipped=True)
    timings = run.table_timings()
    if not timings:
        return InvariantResult("drain_time", False, "no tables")
    worst = 0.0
    unfinished = 0
    for t in timings.values():
        if t.drain_seconds is None:
            unfinished += 1
        else:
            worst = max(worst, t.drain_seconds)
    detail = f"slowest table {worst:.1f}s (max {limit:.0f}s)"
    if unfinished:
        detail += f", {unfinished} tables never finished"
    return InvariantResult("drain_time", not unfinished and worst <= limit, detail)


def no_lock_errors(run: RunData) -> InvariantResult:
    hits = {name: len(_LOCK_ERROR.findall(text)) for name, text in run.logs.items()}
    hits = {k: v for k, v in hits.items() if v}
    detail = f"{sum(hits.values())} 'database is locked' lines in {len(run.logs)} logs"
    if hits:
        detail += " (" + ", ".join(f"{k}={v}" for k, v in sorted(hits.items())) + ")"
    return InvariantResult("no_lock_errors", not hits, detail)


BUILTIN: list[Invariant] = [
    cells_terminal,
    all_done,
    single_result,
    duplicate_executions,
    stream_matches_db,
    rate_limits,
    drain_time,
    no_lock_errors,
]


def evaluate(run: RunData, extra: Sequence[Invariant] = (), skip: Collection[str] = ()) -> list[InvariantResult]:
    results: list[InvariantResult] = []
    for check in [*BUILTIN, *extra]:
        name = check.__name__
        if name in skip:
            results.append(InvariantResult(name, True, "skipped by scenario", skipped=True))
            continue
        try:
            result = check(run)
        except Exception as e:  # a broken check is a failed check
            result = InvariantResult(name, False, f"check raised {e!r}")
        results.append(result)
    return results
