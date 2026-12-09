"""Chaos runs of the execution layer against a fake LLM.

Each run starts a fresh system (fake OpenAI server, fixture RAG index, API and
Celery workers on a temp SQLite file and Redis DBs 10/11), lets a scenario
drive it (create tables, start them, kill workers, drop SSE streams), then
checks invariants over the final DB, the event log, the SSE replicas and the
fake's request ledger.

    python -m app.chaos --scenario baseline
    python -m app.chaos --scenario worker_kill --repeat 3
    python -m app.chaos --scenario path/to/my_scenario.py --keep

Shipped scenarios live in app/chaos/scenarios/. A scenario file defines
CONFIG = ScenarioConfig(...) and `async def run(h)`, plus optional INVARIANTS
and SKIP. Each run is saved to data/chaos/runs/. The exit code is non-zero
if any invariant fails.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import signal
import sys
import tempfile
import time
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from .harness import Harness, read_events, read_rows
from .invariants import InvariantResult, evaluate
from .report import metrics, print_report
from .rundata import ReplicaRecord, RunData
from .scenario import Scenario, load_scenario, shipped_scenarios
from .supervisor import StartupError, Supervisor

DATA = Path(__file__).resolve().parent.parent.parent.parent / "data"
RUNS = DATA / "chaos" / "runs"


async def _collect(h: Harness, run: RunData) -> None:
    try:
        r = await h.fake.get("/_admin/ledger", params={"since": 0})
        r.raise_for_status()
        body = r.json()
        run.ledger = body if isinstance(body, list) else body.get("entries", body.get("ledger", []))
        r = await h.fake.get("/_admin/stats")
        r.raise_for_status()
        run.fake_stats = r.json()
    except httpx.HTTPError as e:
        run.error = run.error or f"could not read the fake LLM ledger: {e!r}"
    db = h.sup.db_path
    run.tables = await asyncio.to_thread(read_rows, db, "SELECT * FROM tables")
    run.cells = await asyncio.to_thread(read_rows, db, "SELECT * FROM cells")
    run.events = await asyncio.to_thread(read_events, db)
    run.replicas = [ReplicaRecord.from_replica(r) for r in h.replicas]
    run.marks = list(h.marks)
    run.kills = list(h.kills)
    run.start_calls = dict(h.start_calls)


async def run_once(scenario: Scenario, *, redis_url: str) -> tuple[RunData, Path]:
    cfg = scenario.config
    run_dir = Path(tempfile.mkdtemp(prefix=f"chaos-{scenario.name}-"))
    sup = Supervisor(cfg, redis_url=redis_url, run_dir=run_dir)
    run = RunData(config=cfg)
    try:
        try:
            await asyncio.to_thread(sup.start)
        except StartupError as e:
            run.error = f"startup failed: {e}"
            return run, run_dir
        async with httpx.AsyncClient(base_url=sup.api_url, timeout=30) as api, \
                httpx.AsyncClient(base_url=sup.fake_url, timeout=30) as fake:
            h = Harness(sup, api, fake)
            run.started_at = time.time()
            try:
                await asyncio.wait_for(scenario.run(h), cfg.timeout)
            except asyncio.TimeoutError:
                run.error = f"scenario did not finish within {cfg.timeout:.0f}s"
            except Exception as e:
                run.error = f"scenario raised {e!r}"
                traceback.print_exc()
            await h.settle()
            run.ended_at = time.time()
            await _collect(h, run)
    finally:
        await asyncio.to_thread(sup.stop_all)
        run.logs = sup.read_logs()
    return run, run_dir


def _save(name: str, run: RunData, results: list[InvariantResult], m: dict[str, Any],
          run_dir: Path | None) -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
    path = RUNS / f"{stem}.json"
    n = 2
    while path.exists():
        path, n = RUNS / f"{stem}_{n}.json", n + 1
    out = {
        "scenario": name,
        "started_at": run.started_at,
        "error": run.error,
        "config": asdict(run.config),
        "invariants": [asdict(r) for r in results],
        "metrics": m,
        "tables": {tid: asdict(t) for tid, t in run.table_timings().items()},
        "marks": run.marks,
        "kills": [{"worker": k.worker, "t": k.t, "in_flight": sorted(cells)} for k, cells in run.kills_with_in_flight()],
        "replicas": [{"table_id": r.table_id, "connects": r.connects, "drops": r.drops, "errors": r.errors,
                      "events": [[e.t, e.seq, e.type] for e in r.events]} for r in run.replicas],
        "ledger": run.ledger,
        "run_dir": str(run_dir) if run_dir else None,
    }
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


async def main(args: argparse.Namespace) -> int:
    scenario = load_scenario(args.scenario)
    task = asyncio.current_task()
    if task is not None and sys.platform != "win32":
        # docker stop / compose sends SIGTERM: unwind like Ctrl-C so children are cleaned up.
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)

    passed_runs = 0
    for i in range(args.repeat):
        if args.repeat > 1:
            print(f"\n=== {scenario.name} run {i + 1}/{args.repeat}")
        run, run_dir = await run_once(scenario, redis_url=args.redis)
        if not run.started_at:
            print(f"\nscenario {scenario.name}: FAIL: {run.error}\n  logs  -> {run_dir / 'logs'}")
            continue
        results = evaluate(run, scenario.invariants, scenario.skip)
        m = metrics(run)
        print_report(scenario.name, results, m, error=run.error)
        ok = run.error is None and all(r.passed for r in results)
        passed_runs += ok
        keep = args.keep or not ok
        path = _save(scenario.name, run, results, m, run_dir if keep else None)
        print(f"\n  saved -> {path}")
        if keep:
            print(f"  logs  -> {run_dir / 'logs'}")
        else:
            shutil.rmtree(run_dir, ignore_errors=True)

    if args.repeat > 1:
        print(f"\n{scenario.name}: {passed_runs}/{args.repeat} runs passed")
    return 0 if passed_runs == args.repeat else 1


def cli() -> None:
    ap = argparse.ArgumentParser(prog="python -m app.chaos", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True,
                    help=f"shipped scenario ({', '.join(shipped_scenarios())}) or a path to a scenario .py file")
    ap.add_argument("--repeat", type=int, default=1, help="run the scenario N times, each on a fresh system")
    ap.add_argument("--keep", action="store_true", help="keep the run directory (DB, index, logs); "
                                                         "always kept when a run fails")
    ap.add_argument("--redis", default=os.environ.get("CHAOS_REDIS_URL", "redis://localhost:6379"),
                    help="Redis to use; DBs 10 and 11 are flushed (default: $CHAOS_REDIS_URL or "
                         "redis://localhost:6379)")
    args = ap.parse_args()
    if args.repeat < 1:
        ap.error("--repeat must be at least 1")
    try:
        code = asyncio.run(main(args))
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\ninterrupted", file=sys.stderr)
        code = 130
    sys.exit(code)


if __name__ == "__main__":
    cli()
