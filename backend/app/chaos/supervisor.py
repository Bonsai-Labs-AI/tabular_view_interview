"""Process supervisor for one chaos run.

Starts, in order and all with cwd=backend/:

  1. the fake OpenAI server (uvicorn app.chaos.fake_llm:app on a free port)
  2. the fixture index build (python -m app.chaos.fixture_index)
  3. the API (uvicorn app.main:app on a free port)
  4. K Celery workers, each the production worker command with node name
     w<i>@%h

Every child gets the same environment (fresh SQLite file, Redis DBs 10/11,
the fake as OPENAI_BASE_URL, and the scenario's lease/reaper/budget
settings) and logs to its own file under <run_dir>/logs/. `kill_worker`
SIGKILLs the worker's whole process group; `stop_all` tears everything down
and is safe to call more than once, from any thread, or at exit.
"""
from __future__ import annotations

import atexit
import logging
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Optional
from urllib.parse import urlsplit, urlunsplit

import httpx
import redis

from .scenario import ScenarioConfig

_log = logging.getLogger(__name__)

BACKEND = Path(__file__).resolve().parent.parent.parent
EVENTS_DB = 10
BROKER_DB = 11
FAKE_MODEL = "fake-terra"

IS_WINDOWS = sys.platform == "win32"
_READY = re.compile(r"\bready\.")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def redis_db_url(base: str, db: int) -> str:
    """`redis://host:6379[/n]` → `redis://host:6379/<db>`."""
    parts = urlsplit(base)
    return urlunsplit((parts.scheme, parts.netloc, f"/{db}", parts.query, parts.fragment))


@dataclass
class Proc:
    name: str
    popen: subprocess.Popen
    log_path: Path
    log_file: IO[bytes]

    @property
    def alive(self) -> bool:
        return self.popen.poll() is None


class StartupError(RuntimeError):
    pass


class Supervisor:
    def __init__(self, config: ScenarioConfig, *, redis_url: str, run_dir: Path) -> None:
        self.config = config
        self.redis_url = redis_url
        self.run_dir = run_dir
        self.log_dir = run_dir / "logs"
        self.db_path = run_dir / "chaos.db"
        self.index_dir = run_dir / "rag_index"
        self.fake_port = free_port()
        self.api_port = free_port()
        self.fake_url = f"http://127.0.0.1:{self.fake_port}"
        self.api_url = f"http://127.0.0.1:{self.api_port}"
        self.procs: list[Proc] = []
        self.workers: dict[int, Proc] = {}
        self._starts: dict[str, int] = {}
        self._lock = threading.Lock()
        self._closing = False
        atexit.register(self.stop_all)

    # ---------------------------------------------------------------- env

    @property
    def env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update({
            "DATABASE_URL": f"sqlite+aiosqlite:///{self.db_path.as_posix()}",
            "REDIS_URL": redis_db_url(self.redis_url, EVENTS_DB),
            "CELERY_BROKER_URL": redis_db_url(self.redis_url, BROKER_DB),
            "OPENAI_BASE_URL": f"{self.fake_url}/v1",
            "OPENAI_API_KEY": "fake",
            "AGENT_MODEL": FAKE_MODEL,
            "RAG_INDEX_DIR": str(self.index_dir),
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
            **self.config.worker_env(),
        })
        return env

    # ---------------------------------------------------------------- lifecycle

    def start(self) -> None:
        """Bring the whole system up. Raises StartupError (with a log tail) on failure."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.flush_redis()

        self._spawn("fake", [sys.executable, "-m", "uvicorn", "app.chaos.fake_llm:app",
                             "--host", "127.0.0.1", "--port", str(self.fake_port), "--log-level", "warning"])
        self._wait_http("fake", f"{self.fake_url}/_admin/stats", timeout=30)
        self._post_fake("/_admin/profile", self.config.profile_body())

        index = self._spawn("fixture_index", [sys.executable, "-m", "app.chaos.fixture_index"])
        try:
            code = index.popen.wait(timeout=180)
        except subprocess.TimeoutExpired:
            raise StartupError(f"fixture index build timed out\n{self.tail(index)}") from None
        if code != 0:
            raise StartupError(f"fixture index build exited {code}\n{self.tail(index)}")
        self._post_fake("/_admin/reset", {})

        self._spawn("api", [sys.executable, "-m", "uvicorn", "app.main:app",
                            "--host", "127.0.0.1", "--port", str(self.api_port), "--log-level", "info"])
        self._wait_http("api", f"{self.api_url}/openapi.json", timeout=90)

        for i in range(self.config.workers):
            self.start_worker(i)

    def start_worker(self, i: int) -> Proc:
        n = self._next(f"w{i}")
        cmd = [sys.executable, "-m", "celery", "-A", "app.queue", "worker", "--pool=threads",
               f"--concurrency={self.config.slots}", "-Q", "cells", "--loglevel=info", "-n", f"w{i}@%h"]
        worker = self._spawn(f"worker-w{i}-{n}", cmd)
        self.workers[i] = worker
        self._wait_log(worker, _READY, timeout=60)
        return worker

    def kill_worker(self, i: int) -> float:
        """SIGKILL worker i (and anything it spawned). Returns the kill time."""
        worker = self.workers.get(i)
        if worker is None or not worker.alive:
            raise RuntimeError(f"worker {i} is not running")
        t = time.time()
        self._kill(worker)
        return t

    def stop_all(self) -> None:
        with self._lock:
            self._closing = True
            procs = list(self.procs)
        for p in reversed(procs):
            if p.alive:
                self._terminate(p)
        for p in procs:
            try:
                p.log_file.close()
            except OSError:
                pass

    # ---------------------------------------------------------------- redis

    def flush_redis(self) -> None:
        for db in (EVENTS_DB, BROKER_DB):
            client = redis.Redis.from_url(redis_db_url(self.redis_url, db), socket_connect_timeout=5)
            try:
                client.flushdb()
            except redis.RedisError as e:
                raise StartupError(f"cannot reach Redis at {self.redis_url}: {e}") from e
            finally:
                client.close()

    # ---------------------------------------------------------------- logs

    def tail(self, proc: Proc, lines: int = 30) -> str:
        try:
            text = proc.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(f"  [{proc.name}] {line}" for line in text.splitlines()[-lines:])

    def read_logs(self) -> dict[str, str]:
        return {p.name: p.log_path.read_text(encoding="utf-8", errors="replace")
                for p in self.procs if p.log_path.exists()}

    # ---------------------------------------------------------------- internals

    def _next(self, key: str) -> int:
        self._starts[key] = self._starts.get(key, 0) + 1
        return self._starts[key]

    def _spawn(self, name: str, cmd: list[str]) -> Proc:
        with self._lock:
            if self._closing:
                raise StartupError("supervisor is shutting down")
            log_path = self.log_dir / f"{name}.log"
            log_file = log_path.open("ab")
            kwargs: dict = {}
            if IS_WINDOWS:
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                kwargs["start_new_session"] = True
            popen = subprocess.Popen(cmd, cwd=BACKEND, env=self.env, stdin=subprocess.DEVNULL,
                                     stdout=log_file, stderr=subprocess.STDOUT, **kwargs)
            proc = Proc(name=name, popen=popen, log_path=log_path, log_file=log_file)
            self.procs.append(proc)
        _log.info("started %s (pid %d)", name, popen.pid)
        return proc

    def _kill(self, proc: Proc) -> None:
        if IS_WINDOWS:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.popen.pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            if proc.alive:
                proc.popen.kill()
        else:
            try:
                os.killpg(proc.popen.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.popen.kill()
        try:
            proc.popen.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _log.warning("%s (pid %d) did not exit after kill", proc.name, proc.popen.pid)

    def _terminate(self, proc: Proc, grace: float = 3.0) -> None:
        if not IS_WINDOWS:
            try:
                os.killpg(proc.popen.pid, signal.SIGTERM)
                proc.popen.wait(timeout=grace)
            except (ProcessLookupError, PermissionError):
                pass
            except subprocess.TimeoutExpired:
                pass
        if proc.alive or not IS_WINDOWS:
            # Also reaps stragglers left in the process group after a clean exit.
            self._kill(proc)

    def _wait_http(self, name: str, url: str, *, timeout: float) -> None:
        proc = next(p for p in reversed(self.procs) if p.name == name)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not proc.alive:
                raise StartupError(f"{name} exited with {proc.popen.returncode}\n{self.tail(proc)}")
            try:
                if httpx.get(url, timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        raise StartupError(f"{name} not ready after {timeout:.0f}s\n{self.tail(proc)}")

    def _wait_log(self, proc: Proc, pattern: re.Pattern[str], *, timeout: float) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not proc.alive:
                raise StartupError(f"{proc.name} exited with {proc.popen.returncode}\n{self.tail(proc)}")
            try:
                if pattern.search(proc.log_path.read_text(encoding="utf-8", errors="replace")):
                    return
            except OSError:
                pass
            time.sleep(0.2)
        raise StartupError(f"{proc.name} not ready after {timeout:.0f}s\n{self.tail(proc)}")

    def _post_fake(self, path: str, body: dict) -> None:
        r = httpx.post(f"{self.fake_url}{path}", json=body, timeout=10)
        if r.status_code >= 400:
            raise StartupError(f"fake LLM {path} returned {r.status_code}: {r.text[:300]}")
