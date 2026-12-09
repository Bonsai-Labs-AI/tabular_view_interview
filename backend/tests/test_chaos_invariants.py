"""Chaos invariants, run timings and the report over synthetic RunData."""
from __future__ import annotations

import pytest

from app.chaos.invariants import (
    BUILTIN,
    InvariantResult,
    all_done,
    cells_terminal,
    drain_time,
    duplicate_executions,
    evaluate,
    no_lock_errors,
    rate_limits,
    single_result,
    stream_matches_db,
)
from app.chaos.replica import ReceivedEvent
from app.chaos.report import metrics, peak_tpm, print_report
from app.chaos.rundata import Kill, ReplicaRecord, RunData
from app.chaos.scenario import ScenarioConfig

T0 = 1_000.0
TABLE = "t1"


def _cell(i: int, status: str = "done", value: str | None = None) -> dict:
    return {"id": f"c{i}", "table_id": TABLE, "status": status,
            "value": value if value is not None else (f"answer {i}" if status == "done" else None)}


def _event(seq: int, type_: str, created_at: float, **payload) -> dict:
    return {"table_id": TABLE, "seq": seq, "type": type_, "payload": {"seq": seq, "type": type_, **payload},
            "created_at": created_at}


def _completed_run(n: int = 3, **config) -> RunData:
    """A clean run: n cells, each working then done, then the table done."""
    cells = [_cell(i) for i in range(n)]
    events = [_event(1, "table_status", T0 + 0.1, status="running")]
    ledger = []
    seq = 1
    for i, c in enumerate(cells):
        t = T0 + 1 + i
        seq += 1
        events.append(_event(seq, "cell_working", t, cellId=c["id"], attempt=1))
        seq += 1
        events.append(_event(seq, "cell_done", t + 0.9, cellId=c["id"], value=c["value"]))
        ledger += [
            {"t_start": t, "t_end": t + 0.4, "cell_id": c["id"], "kind": "subagent", "turn": 0, "status": 200,
             "prompt_tokens": 1000, "completion_tokens": 100},
            {"t_start": t + 0.5, "t_end": t + 0.8, "cell_id": c["id"], "kind": "synthesis", "turn": None,
             "status": 200, "prompt_tokens": 2000, "completion_tokens": 100},
        ]
    seq += 1
    events.append(_event(seq, "table_status", T0 + n + 1, status="done"))
    replica_events = [ReceivedEvent(t=e["created_at"] + 0.05, seq=e["seq"], type=e["type"], data=e["payload"])
                      for e in events]
    return RunData(
        config=ScenarioConfig(**config),
        tables=[{"id": TABLE, "status": "done", "last_seq": seq}],
        cells=cells,
        events=events,
        ledger=ledger,
        replicas=[ReplicaRecord(table_id=TABLE, events=replica_events)],
        start_calls={TABLE: T0},
        logs={"api": "INFO started\n", "worker-w0-1": "INFO w0@host ready.\n"},
        started_at=T0,
        ended_at=T0 + n + 2,
    )


def test_clean_run_passes_every_builtin():
    results = evaluate(_completed_run(max_drain_seconds=30))
    assert [r.name for r in results] == [f.__name__ for f in BUILTIN]
    assert all(r.passed and not r.skipped for r in results), [(r.name, r.detail) for r in results]


# ---------------------------------------------------------------- cell status

def test_cells_terminal_fails_on_working_cell():
    run = _completed_run()
    run.cells[1]["status"] = "working"
    r = cells_terminal(run)
    assert not r.passed
    assert "working=1" in r.detail


def test_cells_terminal_fails_with_no_cells():
    run = _completed_run()
    run.cells = []
    assert not cells_terminal(run).passed


def test_all_done_fails_on_failed_cell_and_reports_error():
    run = _completed_run()
    run.cells[0].update(status="failed", error="RuntimeError: lease expired")
    r = all_done(run)
    assert not r.passed
    assert "lease expired" in r.detail


def test_all_done_skipped_when_failures_expected():
    run = _completed_run(expect_all_done=False)
    run.cells[0]["status"] = "failed"
    r = all_done(run)
    assert r.passed and r.skipped


# ---------------------------------------------------------------- single_result

def test_single_result_fails_on_second_cell_done():
    run = _completed_run()
    run.events.append(_event(99, "cell_done", T0 + 9, cellId="c0", value="again"))
    r = single_result(run)
    assert not r.passed
    assert "c0=2" in r.detail


def test_single_result_fails_on_done_cell_without_event():
    run = _completed_run()
    run.events = [e for e in run.events if not (e["type"] == "cell_done" and e["payload"]["cellId"] == "c2")]
    assert not single_result(run).passed


# ---------------------------------------------------------------- duplicate_executions

def _synthesis(cell_id: str, t: float, status: int = 200) -> dict:
    return {"t_start": t, "t_end": t + 0.3, "cell_id": cell_id, "kind": "synthesis", "status": status,
            "prompt_tokens": 2000, "completion_tokens": 100}


def test_duplicate_execution_without_kill_fails():
    run = _completed_run()
    run.ledger.append(_synthesis("c1", T0 + 5))
    r = duplicate_executions(run)
    assert not r.passed
    assert "1 cells executed more than once" in r.detail


def test_rate_limited_synthesis_is_not_an_execution():
    run = _completed_run()
    run.ledger.append(_synthesis("c1", T0 + 1.2, status=429))
    assert duplicate_executions(run).passed


def test_duplicates_allowed_up_to_cells_in_flight_at_kill():
    run = _completed_run()
    # c1 started its LLM calls at T0+2 and its cell_done lands at T0+2.9.
    run.kills = [Kill(worker=0, t=T0 + 2.5)]
    assert run.in_flight_at(T0 + 2.5) == {"c1"}
    run.ledger.append(_synthesis("c1", T0 + 12))
    assert duplicate_executions(run).passed
    run.ledger.append(_synthesis("c0", T0 + 13))
    r = duplicate_executions(run)
    assert not r.passed
    assert "1 in flight at kills" in r.detail


def test_in_flight_excludes_unstarted_and_finished_cells():
    run = _completed_run(n=4)
    # At T0+2.95: c0 and c1 are done, c2 and c3 have not called the LLM yet.
    assert run.in_flight_at(T0 + 2.95) == set()
    assert run.in_flight_at(T0 + 3.2) == {"c2"}


# ---------------------------------------------------------------- stream_matches_db

def test_stream_gap_fails():
    run = _completed_run()
    run.replicas[0].events = [e for e in run.replicas[0].events if e.seq != 3]
    r = stream_matches_db(run)
    assert not r.passed
    assert "missing 3" in r.detail


def test_stream_duplicate_fails():
    run = _completed_run()
    events = run.replicas[0].events
    run.replicas[0].events = events[:3] + [events[2]] + events[3:]
    r = stream_matches_db(run)
    assert not r.passed
    assert "duplicated 3" in r.detail


def test_stream_short_of_last_seq_fails():
    run = _completed_run()
    run.replicas[0].events = run.replicas[0].events[:-1]
    r = stream_matches_db(run)
    assert not r.passed
    assert "table running != db done" in r.detail


def test_stream_value_mismatch_fails():
    run = _completed_run()
    run.cells[0]["value"] = "rewritten in the db"
    r = stream_matches_db(run)
    assert not r.passed
    assert "1 cells differ" in r.detail


def test_stream_retry_resets_cell_to_latest_state():
    run = _completed_run(n=1)
    # c0 failed, was retried (cell_pending) and then completed: the replica must end at done.
    replica = run.replicas[0]
    done_event = replica.events[2]
    replica.events = replica.events[:2] + [
        ReceivedEvent(T0 + 2, 3, "cell_failed", {"seq": 3, "type": "cell_failed", "cellId": "c0", "error": "x"}),
        ReceivedEvent(T0 + 3, 4, "cell_pending", {"seq": 4, "type": "cell_pending", "cellId": "c0"}),
        ReceivedEvent(T0 + 4, 5, "cell_done", {**done_event.data, "seq": 5}),
        ReceivedEvent(T0 + 5, 6, "table_status", {"seq": 6, "type": "table_status", "status": "done"}),
    ]
    run.tables[0]["last_seq"] = 6
    assert stream_matches_db(run).passed


def test_stream_skipped_without_replicas():
    run = _completed_run()
    run.replicas = []
    r = stream_matches_db(run)
    assert r.passed and r.skipped


# ---------------------------------------------------------------- rate_limits / drain_time / logs

def test_rate_limits_ratio():
    run = _completed_run(max_429_ratio=0.2)
    run.ledger.append(_synthesis("c0", T0 + 1.1, status=429))
    assert rate_limits(run).passed  # 1/7
    run.ledger += [_synthesis("c1", T0 + 2.1, status=429), _synthesis("c2", T0 + 3.1, status=429)]
    r = rate_limits(run)
    assert not r.passed
    assert "3/9" in r.detail


def test_drain_time_uses_replica_receive_times():
    run = _completed_run(n=3, max_drain_seconds=4.0)
    timing = run.table_timings()[TABLE]
    assert timing.started_at == T0
    assert timing.first_done_at == pytest.approx(T0 + 1.95)
    assert timing.drain_seconds == pytest.approx(4.05)
    assert not drain_time(run).passed
    run.config.max_drain_seconds = 5.0
    assert drain_time(run).passed


def test_drain_time_falls_back_to_db_events():
    run = _completed_run(n=3, max_drain_seconds=5.0)
    run.replicas = []
    assert run.table_timings()[TABLE].drain_seconds == pytest.approx(4.0)
    assert drain_time(run).passed


def test_drain_time_fails_when_table_never_finishes():
    run = _completed_run(max_drain_seconds=60)
    run.events = [e for e in run.events if e["payload"].get("status") != "done"]
    run.replicas[0].events = [e for e in run.replicas[0].events if e.data.get("status") != "done"]
    r = drain_time(run)
    assert not r.passed
    assert "never finished" in r.detail


def test_drain_time_skipped_without_limit():
    assert drain_time(_completed_run()).skipped


def test_no_lock_errors_scans_every_log():
    run = _completed_run()
    run.logs["worker-w0-2"] = "sqlalchemy.exc.OperationalError: (sqlite3.OperationalError) database is locked\n"
    r = no_lock_errors(run)
    assert not r.passed
    assert "worker-w0-2=1" in r.detail


# ---------------------------------------------------------------- evaluate

def test_evaluate_applies_skip_and_extra_checks():
    def every_cell_has_value(run: RunData) -> InvariantResult:
        return InvariantResult("every_cell_has_value", all(c["value"] for c in run.cells))

    def broken(run: RunData) -> InvariantResult:
        raise KeyError("boom")

    run = _completed_run()
    run.cells[0]["status"] = "working"
    results = {r.name: r for r in evaluate(run, [every_cell_has_value, broken], {"cells_terminal"})}
    assert results["cells_terminal"].skipped and results["cells_terminal"].label == "SKIP"
    assert results["every_cell_has_value"].passed
    assert not results["broken"].passed and "boom" in results["broken"].detail


def test_calls_for_table_filters_by_cell_owner_and_time():
    run = _completed_run()
    run.ledger.append({"t_start": T0 + 1, "cell_id": "other", "kind": "subagent", "status": 200})
    run.ledger.append({"t_start": T0 + 1, "cell_id": None, "kind": "embedding", "status": 200})
    assert len(run.calls_for_table(TABLE)) == 6
    assert len(run.calls_for_table(TABLE, after=T0 + 3)) == 2


# ---------------------------------------------------------------- report

def test_peak_tpm_sliding_window():
    ledger = [
        {"t_start": 0.0, "status": 200, "prompt_tokens": 100, "completion_tokens": 0},
        {"t_start": 30.0, "status": 200, "prompt_tokens": 100, "completion_tokens": 0},
        {"t_start": 30.0, "status": 429, "prompt_tokens": 999, "completion_tokens": 0},
        {"t_start": 59.0, "status": 200, "prompt_tokens": 100, "completion_tokens": 50},
        {"t_start": 89.5, "status": 200, "prompt_tokens": 100, "completion_tokens": 0},
    ]
    assert peak_tpm(ledger) == 350
    assert peak_tpm([]) == 0


def test_metrics_and_report(capsys):
    run = _completed_run(max_drain_seconds=30)
    run.kills = [Kill(worker=0, t=T0 + 2.5)]
    run.fake_stats = {"peak_tpm_60s": 12_345}
    m = metrics(run)
    assert m["executions"] == 3
    assert m["tables"][TABLE]["drain_s"] == pytest.approx(4.05)
    assert m["peak_tpm"] == 12_345
    assert m["kills"] == [{"worker": 0, "t_s": 2.5, "in_flight": 1}]
    print_report("baseline", evaluate(run), m)
    out = capsys.readouterr().out
    assert "scenario baseline: PASS" in out
    assert "PASS  cells_terminal" in out
    assert "12,345" in out


# ---------------------------------------------------------------- scenario checks

def test_worker_kill_requires_interrupted_cells_to_be_reclaimed():
    from app.chaos.scenarios.worker_kill import kill_interrupted_cells

    run = _completed_run()
    for c in run.cells:
        c["attempt"] = 1
    # c1's first LLM call started at T0+2 and it was done at T0+2.9.
    run.kills = [Kill(worker=0, t=T0 + 2.5)]
    assert not kill_interrupted_cells(run).passed  # interrupted, but never claimed again

    run.cells[1]["attempt"] = 2
    result = kill_interrupted_cells(run)
    assert result.passed, result.detail
    assert result.detail.startswith("1 cells in flight")

    run.kills = [Kill(worker=0, t=T0 + 0.5)]  # before any cell had started
    assert not kill_interrupted_cells(run).passed


def test_double_start_counts_cells_sent_across_calls():
    from app.chaos.scenarios.double_start import SENT_MARK, cells_sent_once

    run = _completed_run(n=3)
    run.marks = [(f"{SENT_MARK}3", T0), (f"{SENT_MARK}0", T0), ("third start", T0 + 2), (f"{SENT_MARK}0", T0 + 2)]
    assert cells_sent_once(run).passed

    run.marks = [(f"{SENT_MARK}3", T0), (f"{SENT_MARK}3", T0), (f"{SENT_MARK}0", T0 + 2)]
    assert not cells_sent_once(run).passed
