"""Run metrics and the printed report."""
from __future__ import annotations

from collections import Counter
from typing import Any

from .invariants import InvariantResult
from .rundata import RunData


def peak_tpm(ledger: list[dict[str, Any]], window: float = 60.0) -> int:
    """Highest token total over any `window` seconds of accepted requests (by start time)."""
    accepted = sorted((e["t_start"], (e.get("prompt_tokens") or 0) + (e.get("completion_tokens") or 0))
                      for e in ledger if e.get("status") == 200)
    best = total = lo = 0
    for t, tokens in accepted:
        total += tokens
        while accepted[lo][0] <= t - window:
            total -= accepted[lo][1]
            lo += 1
        best = max(best, total)
    return best


def metrics(run: RunData) -> dict[str, Any]:
    kinds = Counter(e.get("kind") for e in run.ledger)
    synth = run.synthesis_counts()
    rejected = sum(1 for e in run.ledger if e.get("status") == 429)
    errors = sum(1 for e in run.ledger if (e.get("status") or 0) >= 500)
    tables: dict[str, Any] = {}
    for tid, timing in run.table_timings().items():
        statuses = Counter(c["status"] for c in run.cells_of(tid))
        rel = (lambda t: None if t is None or timing.started_at is None else round(t - timing.started_at, 2))
        tables[tid] = {
            "cells": sum(statuses.values()),
            "statuses": dict(statuses),
            "started_at": timing.started_at,
            "first_done_s": rel(timing.first_done_at),
            "drain_s": rel(timing.done_at),
            "llm_calls": len(run.calls_for_table(tid)),
        }
    return {
        "wall_s": round(run.ended_at - run.started_at, 2) if run.ended_at else None,
        "tables": tables,
        "requests": len(run.ledger),
        "requests_by_kind": dict(kinds),
        "executions": sum(synth.values()),
        "cells_executed_more_than_once": sum(1 for n in synth.values() if n > 1),
        "rejected_429": rejected,
        "server_errors": errors,
        "ratio_429": round(rejected / len(run.ledger), 4) if run.ledger else 0.0,
        "peak_tpm": run.fake_stats.get("peak_tpm_60s", peak_tpm(run.ledger)),
        "tpm_limit": run.config.tpm_limit,
        "gateway_tpm_limit": run.config.gateway_tpm_limit or run.config.tpm_limit,
        "kills": [{"worker": k.worker, "t_s": round(k.t - run.started_at, 2), "in_flight": len(cells)}
                  for k, cells in run.kills_with_in_flight()],
        "reconnects": sum(max(0, r.connects - 1) for r in run.replicas),
    }


def _s(x: Any) -> str:
    return "-" if x is None else f"{x:.1f}s"


def print_report(name: str, results: list[InvariantResult], m: dict[str, Any], *, error: str | None = None) -> None:
    failed = [r for r in results if not r.passed]
    print(f"\nscenario {name}: {'PASS' if not failed and not error else 'FAIL'}"
          + (f": {error}" if error else "") + "\n")
    for r in results:
        print(f"  {r.label:4s}  {r.name:22s} {r.detail}")

    print("\n  metrics:")
    for tid, t in m["tables"].items():
        statuses = " ".join(f"{k}={v}" for k, v in sorted(t["statuses"].items()))
        print(f"  table {tid[:8]}  {t['cells']} cells ({statuses}), first done {_s(t['first_done_s'])}, "
              f"drained in {_s(t['drain_s'])}")
    kinds = ", ".join(f"{k} {v}" for k, v in sorted(m["requests_by_kind"].items(), key=lambda kv: str(kv[0])))
    print(f"  executions           {m['executions']} synthesis calls, "
          f"{m['cells_executed_more_than_once']} cells executed more than once")
    print(f"  llm requests         {m['requests']} ({kinds})" if kinds else f"  llm requests         {m['requests']}")
    print(f"  429s                 {m['rejected_429']} ({m['ratio_429']:.1%}), 5xx {m['server_errors']}")
    print(f"  peak tpm (60s)       {m['peak_tpm']:,} (fake limit {m['tpm_limit']:,}, "
          f"gateway {m['gateway_tpm_limit']:,})")
    for k in m["kills"]:
        print(f"  kill w{k['worker']}              at {k['t_s']:.1f}s with {k['in_flight']} cells in flight")
    if m["reconnects"]:
        print(f"  stream reconnects    {m['reconnects']}")
    if m["wall_s"] is not None:
        print(f"  wall time            {m['wall_s']:.1f}s")
