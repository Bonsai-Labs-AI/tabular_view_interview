"""Chaos harness plumbing that runs without processes: config, env, scenario loading, DB reads."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from app.chaos.harness import read_events, read_rows
from app.chaos.scenario import ScenarioConfig, load_scenario, shipped_scenarios
from app.chaos.supervisor import BROKER_DB, EVENTS_DB, Supervisor, redis_db_url


def test_redis_db_url_replaces_the_db():
    assert redis_db_url("redis://localhost:6379", 10) == "redis://localhost:6379/10"
    assert redis_db_url("redis://redis:6379/0", 11) == "redis://redis:6379/11"
    assert redis_db_url("redis://:pw@host:6380/3?ssl=1", 10) == "redis://:pw@host:6380/10?ssl=1"


def test_child_env(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    cfg = ScenarioConfig(lease_seconds=8, reaper_interval=2, tpm_limit=500_000, gateway_tpm_limit=300_000, slots=6)
    sup = Supervisor(cfg, redis_url="redis://redis:6379", run_dir=tmp_path)
    env = sup.env
    assert env["OPENAI_API_KEY"] == "fake"
    assert env["AGENT_MODEL"] == "fake-terra"
    assert env["OPENAI_BASE_URL"] == f"http://127.0.0.1:{sup.fake_port}/v1"
    assert env["REDIS_URL"] == f"redis://redis:6379/{EVENTS_DB}"
    assert env["CELERY_BROKER_URL"] == f"redis://redis:6379/{BROKER_DB}"
    assert env["DATABASE_URL"].startswith("sqlite+aiosqlite:///") and env["DATABASE_URL"].endswith("chaos.db")
    assert Path(env["RAG_INDEX_DIR"]) == tmp_path / "rag_index"
    assert env["LEASE_SECONDS"] == "8"
    assert env["REAPER_INTERVAL"] == "2"
    assert env["LLM_TPM_LIMIT"] == "300000"
    assert env["WORKER_SLOTS"] == "6"
    for key in ("MAX_ATTEMPTS", "PENDING_REQUEUE_SECONDS", "BROKER_VISIBILITY_TIMEOUT"):
        assert key in env
    assert sup.fake_port != sup.api_port
    sup.stop_all()


def test_fake_profile_body_carries_the_tpm_limit():
    cfg = ScenarioConfig(tpm_limit=123, fake_profile={"fail_rate": 0.1, "default": {"turns": 2}})
    assert cfg.profile_body() == {"tpm_limit": 123, "fail_rate": 0.1, "default": {"turns": 2}}
    assert cfg.worker_env()["LLM_TPM_LIMIT"] == "123"


def test_shipped_scenarios_load():
    names = shipped_scenarios()
    assert {"baseline", "worker_kill", "client_drop", "double_start"} <= set(names)
    for name in names:
        s = load_scenario(name)
        assert isinstance(s.config, ScenarioConfig)
        assert callable(s.run)


def test_scenario_from_path(tmp_path):
    path = tmp_path / "my_check.py"
    path.write_text(
        "from app.chaos import InvariantResult, ScenarioConfig\n"
        "CONFIG = ScenarioConfig(workers=2, expect_all_done=False)\n"
        "SKIP = {'drain_time'}\n"
        "def nothing_failed(run):\n"
        "    return InvariantResult('nothing_failed', True)\n"
        "INVARIANTS = [nothing_failed]\n"
        "async def run(h):\n"
        "    pass\n",
        encoding="utf-8",
    )
    s = load_scenario(str(path))
    assert s.name == "my_check"
    assert s.config.workers == 2
    assert s.skip == {"drain_time"}
    assert [f.__name__ for f in s.invariants] == ["nothing_failed"]


def test_unknown_scenario_exits():
    with pytest.raises(SystemExit):
        load_scenario("no_such_scenario")
    with pytest.raises(SystemExit):
        load_scenario("missing/file.py")


def test_read_rows_and_events(tmp_path):
    db = tmp_path / "chaos.db"
    assert read_rows(db, "SELECT * FROM cells") == []
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, table_id TEXT, seq INT, type TEXT, payload JSON, "
                 "created_at REAL)")
    conn.execute("INSERT INTO events (table_id, seq, type, payload, created_at) VALUES (?, ?, ?, ?, ?)",
                 ("t1", 1, "table_status", json.dumps({"status": "running"}), 1.5))
    conn.commit()
    conn.close()
    assert read_rows(db, "SELECT * FROM cells") == []  # no such table yet
    events = read_events(db, "t1")
    assert events == [{"id": 1, "table_id": "t1", "seq": 1, "type": "table_status",
                       "payload": {"status": "running"}, "created_at": 1.5}]
