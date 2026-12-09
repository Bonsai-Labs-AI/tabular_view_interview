# Async Arbitrator Table Fill

## Quickstart (Docker)

Only Docker is required — no local Python or Node setup.

```bash
cp backend/.env.example backend/.env   # fill in OPENAI_API_KEY
docker compose up --build
```

Open http://localhost:5173

**No API key?** Run on the fake LLM instead. Columns are proposed from a fixed set, and cells fill with placeholder answers that cite real passages, so the whole flow works without spending tokens:

```bash
cp backend/.env.example backend/.env   # the placeholder key is fine
docker compose -f docker-compose.yml -f docker-compose.demo.yml up --build
```

Source code is bind-mounted, so edits to `backend/app/**` and `frontend/src/**` hot-reload inside the containers. The SQLite database lives on a named Docker volume (`db_data`) shared between the API and worker services — wipe it with `docker compose down -v`.

> **Schema change:** cells now carry a lease (`attempt`, `lease_owner`, `lease_expires_at`, `lease_failures`, `enqueued_at`, `error`), tables carry `last_seq`, and there is a new `events` table. The SQLite schema is created with `create_all` and there are no migrations, so after pulling this version recreate the database: `docker compose down -v` (or delete `backend/arbitrator.db` when running locally).

## Quickstart (local, optional)

Requires a Redis instance reachable at `REDIS_URL` (default `redis://localhost:6379/0`) and broker at `CELERY_BROKER_URL` (default `redis://localhost:6379/1`).

### Backend (API)
```bash
cd backend
cp .env.example .env
poetry install
poetry run uvicorn app.main:app --port 8765 --reload
```

### Backend (worker)
```bash
cd backend
poetry run celery -A app.queue worker --pool=threads --concurrency=4 -Q cells --loglevel=info
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173

---

## Architecture

```
HTTP (FastAPI)                     SQLite                              Celery worker process (threads pool)
──────────────                     ──────                              ────────────────────────────────────

POST /tables/propose-columns  ─►  LLM gateway (synchronous)
POST /tables                  ─►  table (draft), cells (pending)
POST /tables/:id/start        ─►  cells marked sent, table running  ─┐
POST /tables/:id/retry-failed ─►  failed cells back to pending      ─┴─► Redis broker (db 1) ─► fill_cell(cell_id)
                                                                                                    │
                                                                       claim: pending → working ◄───┤
                                                                       agent: LLM gateway + RAG ◄───┤
                                                                       complete / fail (fenced) ◄───┘
                                   cells + events (seq per table)  ◄── one transaction per transition
                                                                   ──► {seq} wake-up on Redis pub/sub (db 0)
GET  /tables/:id/events       ◄─  replay the event log after Last-Event-ID, then tail it
GET  /tables/:id              ─►  snapshot: rows, columns, cells, last_seq
PATCH /tables/:id/columns/:cid ─► rename a column

                                   reaper thread in each worker process, every REAPER_INTERVAL:
                                   expired leases → pending (or failed), lost messages → re-sent
```

The cell worker runs a two-stage agent loop per cell. All research is over the arbitrator's own document corpus — there is no web search.

1. **Document subagent** — hybrid (FAISS + BM25) `semantic_search` over the arbitrator's indexed corpus, plus `read_document` for bounded page/paragraph excerpts. Every chunk it is shown (search hits, and the chunks a `read_document` excerpt covers) is recorded by `chunk_id`. It reports back via `submit_findings` with a summary and evidence (`chunk_id` + verbatim quote).
2. **Synthesis** — final LLM call via the `submit_answer` tool: answer + confidence + reasoning + `citations` (`chunk_id` + short verbatim quote).

Citations are validated server-side: a citation survives only if its `chunk_id` was retrieved during that cell's run, and its quote is resolved to the exact span of the chunk text (or cleared if it can't be found). Each citation is then enriched from the chunk metadata (filename, title, doc type, date, section path, pages, ¶ numbers, citation string and a capped excerpt) and stored on the cell, so the UI renders it without fetching the document.

The RAG layer (`app/rag/`) serves per-arbitrator indexes (FAISS + BM25 over structure-aware chunks) built offline with `python -m app.rag.build`; queries against an arbitrator without a built index raise `IndexNotBuilt`. Each Celery worker process keeps loaded indexes in an in-memory cache.

### Cell lifecycle (`app/cells.py`)

`app/cells.py` is the only module that writes a cell's status:

```
pending --claim-->  working --complete--> done
                    working --fail------> failed
                    working --reap------> pending (lease expired, re-sent)
                    working --reap------> failed  (lease expired MAX_ATTEMPTS times)
failed  --retry_failed--> pending
```

Every transition is a single conditional UPDATE. It appends its event and, when no cell of the table is left pending or working, marks the table done — all in the same transaction. These transactions take SQLite's write lock up front (`database.write_session`, `BEGIN IMMEDIATE`).

- **Claim.** `fill_cell` claims the cell with an UPDATE that matches only a pending cell, or a working cell whose lease has expired. The claim sets the owner (`<hostname>:<pid>`), `lease_expires_at = now + LEASE_SECONDS`, and bumps `attempt`. A delivery whose claim matches nothing is a no-op, so redelivered or duplicate messages are harmless.
- **Fenced completion.** `complete` and `fail` only apply while the caller still holds the claim it took (same `attempt`, same owner, still working). A worker that lost its lease has its result discarded and logged.
- **Errors.** Anything that escapes the gateway's retries fails the cell with a short message (exception class and first line, at most 300 characters), which the UI shows on the cell.
- **Reaper.** Every worker process runs a reaper thread every `REAPER_INTERVAL` seconds (a thread rather than a queued task, so it never waits behind queued cells). It sends cells with an expired lease back to pending and re-sends them; a cell whose lease has expired `MAX_ATTEMPTS` times is failed with `Lease expired`. It also re-sends pending cells whose message went missing: after `PENDING_REQUEUE_SECONDS`, or after `REAPER_INTERVAL` when it has just seen the `cells` queue empty. Concurrent reapers are safe.

### Dispatch (`app/orchestrator.py`, `app/tasks.py`, `app/queue.py`)

- **`POST /tables/:id/start`** stamps `enqueued_at` on the table's never-sent pending cells and moves the table to running in one transaction, then publishes one `cells.fill` task per cell. Calling it again, or concurrently, finds nothing left to send, so each cell is sent once. It returns `{"status": "started", "cell_count": n}`, where `n` is the number of cells this call sent.
- **`POST /tables/:id/retry-failed`** moves failed cells back to pending (resetting their lease-failure count), moves the table back to running and sends them. It returns `{"status": "retrying", "cell_count": n, "last_seq": s}`.
- Every task goes out through one seam, `orchestrator.enqueue_cell`, which tests patch to run cells inline. Publishing runs off the event loop. If the broker can't be reached, both endpoints answer 503; the cells are already marked as sent and the reaper sends them once the broker is back.
- The worker uses Celery's threads pool: `WORKER_SLOTS` thread slots (`--concurrency`) share one asyncio event loop per process, along with its DB engine, Redis client and LLM gateway. Tasks are acked late, rejected on worker loss, and prefetched one per slot.

### LLM gateway (`app/llm.py`)

Every model call — cell agents, column proposal, index builds and the eval — goes through `llm.client()`, one `GatewayClient` per process that mirrors `AsyncOpenAI`'s `chat.completions.create` and `embeddings.create`. Per call it:

- reserves an estimated token count from the process's token bucket (`LLM_TPM_LIMIT` tokens per minute; the estimate is a running average of real usage) and settles it against the actual usage afterwards;
- retries 429s, 5xx, timeouts and connection errors up to `LLM_MAX_RETRIES` times, with jittered exponential backoff that honours `retry-after`; a 429 also pauses the bucket. Other errors raise immediately;
- sends an `X-Tabular-Cell` header naming the cell being filled.

The raw OpenAI client is built with `max_retries=0` and `timeout=LLM_TIMEOUT`, so retrying happens in one place.

### Event log and stream (`app/events.py`, `app/sse.py`)

Every change a client needs to see is appended to the `events` table in the same transaction as the change, numbered by a per-table `seq` (`tables.last_seq`). The wire format is one JSON object per SSE frame:

```
id: 7
data: {"seq": 7, "type": "cell_done", "cellId": ..., "rowId": ..., "columnId": ..., "value": ..., ...}
```

Event types: `cell_pending`, `cell_working` (with `attempt`), `cell_done`, `cell_failed` (with `error`) and `table_status`.

`GET /tables/:id/events` starts after `max(Last-Event-ID, ?after=)`, replays the log from the database, then tails it. After each commit the writer publishes `{"seq"}` on Redis pub/sub as a wake-up; the tail re-reads the log on a wake-up or every 2s, so it keeps working without Redis. Idle streams get a `: ping` every 15s. `GET /tables/:id` reads `last_seq` before the cells, so a snapshot followed by a stream from its `last_seq` misses nothing.

### Frontend (`frontend/src`)

- The open table's id is in the URL (`?table=<id>`). A reload restores the table from `GET /tables/:id` and resumes the stream from its `last_seq`. A 404 returns to the setup screen; a network error or 5xx keeps the URL and retries with backoff.
- The stream stays open while the table isn't done and relies on EventSource's own reconnect with `Last-Event-ID`. Events at or below the table's `last_seq` are ignored, and `table_status` drives the header.
- Failed cells show their error, and **Retry failed** re-runs them. The stream is followed at least up to the `last_seq` the retry returned.

---

## Chaos harness

`app/chaos/` runs the real API and Celery workers against a fake OpenAI server, drives them through a scenario (create and start tables, kill workers, drop SSE streams, lose broker messages), then checks invariants over the final database, the event log, the streams clients saw and the fake's request log. No API key is needed and nothing calls OpenAI, so runs cost nothing.

Each run builds a fresh system in a temp directory. The supervisor starts:

1. **the fake LLM** (`app/chaos/fake_llm.py`) — speaks enough of Chat Completions and Embeddings for the cell agent and index build to run unmodified. Agent turns, latency and reported token usage come from a profile, overridable per column by regex. It enforces a TPM (and optional RPM) limit over a sliding 60s window with OpenAI-shaped 429s, can inject 500s, and records every request, tagged with the cell from `X-Tabular-Cell`, in a ledger;
2. **a fixture index build** — small per-arbitrator indexes from `app/chaos/fixtures/`, embedded through the gateway;
3. **the API and K workers** — the production commands, on a fresh SQLite file, Redis DBs 10 (events) and 11 (broker), and the scenario's lease, reaper and budget settings.

> The harness **flushes Redis DBs 10 and 11** of the Redis it is given.

### Running it

```bash
docker compose run --rm chaos --scenario baseline
docker compose run --rm chaos --scenario worker_kill --repeat 3    # N runs, each on a fresh system
docker compose run --rm chaos --scenario client_drop --keep        # keep the run directory
```

The report lists PASS/FAIL per invariant, then metrics (per-table drain times, LLM requests by kind, 429s, peak TPM, kills). The exit code is non-zero if any invariant fails. Every run is saved to `data/chaos/runs/<timestamp>_<scenario>.json` with its config, invariant results, metrics, per-table timings, kills, stream replicas and the full LLM ledger. `--keep` also keeps the run directory (SQLite file, fixture index, one log per process), which is kept anyway when a run fails; under `docker compose run --rm` it goes away with the container, so leave out `--rm` and `docker cp` it out when you want the logs.

Locally, from `backend/`: `poetry run python -m app.chaos --scenario baseline --redis redis://localhost:6379`.

### Shipped scenarios (`app/chaos/scenarios/`)

| Scenario | What it does |
|---|---|
| `baseline` | One worker fills a 5×8 table; the TPM limit is set just below the worker's natural rate, so the gateway paces the run without a 429. |
| `worker_kill` | SIGKILLs the only worker about 30% into a 5×12 table (lease 8s, reaper 2s) and restarts it 2s later. The cells it was running must be re-claimed and finish. |
| `client_drop` | Drops the SSE client twice for 3s during a 5×10 table; it resumes with `Last-Event-ID` and must end equal to the database. |
| `double_start` | Two concurrent `/start` calls on a 5×10 table, then a third 2s later. Together they must send each cell exactly once. |
| `lost_messages` | Deletes 3 waiting messages from the broker during a 5×10 table. The reaper must notice and re-send their cells. |

### Built-in invariants (`app/chaos/invariants.py`)

| Invariant | Passes when |
|---|---|
| `cells_terminal` | every cell is done or failed |
| `all_done` | no cell failed (unless `expect_all_done=False`) |
| `single_result` | every done cell has exactly one `cell_done` event |
| `duplicate_executions` | cells whose agent ran more than once (more than one synthesis call) are no more than the cells in flight at a worker kill |
| `stream_matches_db` | every stream replica saw seqs `1..last_seq` with no gaps or repeats, and its final view equals the database |
| `rate_limits` | 429s are at most `max_429_ratio` of LLM requests |
| `drain_time` | every table went from start to done within `max_drain_seconds`, when set |
| `no_lock_errors` | no `database is locked` in any process log |

### Writing a scenario

A scenario is a Python module that defines:

- `CONFIG = ScenarioConfig(...)` — `workers`, `slots`, `lease_seconds`, `reaper_interval`, `max_attempts`, `tpm_limit` (for the fake and the gateway; `gateway_tpm_limit` overrides the gateway's), `pending_requeue_seconds`, `broker_visibility_timeout`, `fake_profile` (the fake's profile: `default` turn settings, per-column `rules`, `fail_rate`, `rpm_limit`), `max_drain_seconds`, `max_429_ratio`, `timeout` and `expect_all_done`;
- `async def run(h: Harness)` — drives the system. `h` has `create_table(n_columns, column_names=...)`, `start`, `get_table`, `watch` (an SSE replica that resumes like a browser), `drop_stream`, `kill_worker` / `start_worker`, `lose_queued_messages`, `wait_for`, `wait_terminal`, `sleep`, `mark`, DB reads (`cells`, `count`, `table`), and `api` / `fake` HTTP clients for anything else;
- optionally `INVARIANTS`, a list of functions `RunData -> InvariantResult` appended to the built-ins. `RunData` holds the final `tables`, `cells` and `events`, the fake's `ledger`, the `replicas`, `marks`, `kills` and process `logs`, with helpers such as `calls_for_table`, `table_timings`, `synthesis_counts` and `kills_with_in_flight`;
- optionally `SKIP`, a set of built-in invariant names to skip.

Save the file into `backend/app/chaos/scenarios/` and run it by name — `backend/app` is bind-mounted into the chaos container, so no rebuild is needed (a path to a `.py` file works too):

```python
# backend/app/chaos/scenarios/flaky_provider.py
"""The provider answers 5% of requests with a 500 while a 5x6 table runs.

The gateway retries them, so every cell must still end done exactly once.
"""
from __future__ import annotations

from app.chaos import Harness, InvariantResult, RunData, ScenarioConfig
from app.chaos.scenarios import QUICK_PROFILE

CONFIG = ScenarioConfig(
    fake_profile={**QUICK_PROFILE, "fail_rate": 0.05},
    max_drain_seconds=60,
    timeout=180,
)


async def run(h: Harness) -> None:
    table = await h.create_table(6)
    h.watch(table)
    await h.start(table)
    await h.wait_terminal(table)


def errors_were_injected(run: RunData) -> InvariantResult:
    errors = sum(1 for e in run.ledger if e.get("status") == 500)
    return InvariantResult("errors_were_injected", errors > 0, f"{errors} requests got a 500")


INVARIANTS = [errors_were_injected]
```

```bash
docker compose run --rm chaos --scenario flaky_provider
```

---

## Evaluation

`data/evals/golden.json` is a set of 104 questions over the corpus, of the form *"In how many cases has &lt;arbitrator&gt; awarded compound interest? List each case and cite the paragraph(s)."* Each question lists the cases that count, with the paragraph that states the holding, and the expected count.

`app/evals/funnel.py` follows those cases through the pipeline and reports how many survive each stage:

| Stage | Question it answers |
|---|---|
| 1. search | Is the case in the top-k results of one `semantic_search` with the question? |
| 2. agent | Across every search and read the cell agent made, did it see the case? |
| 3. answer | Is the case cited in the final answer — and is the count right? |

A case counts as found at a stage when any chunk of its document is there; `--detailed` also scores the exact paragraph and lists the misses per question.

```bash
# Docker
docker compose exec backend python -m app.evals.funnel                  # stage 1, all questions
docker compose exec backend python -m app.evals.funnel --stage agent    # stages 1-3, first 6 questions

# Local (from backend/)
RAG_INDEX_DIR=../data/rag_index poetry run python -m app.evals.funnel --arbitrator arb_1 --k 50 --detailed
```

Stage 1 only embeds the queries, so it is effectively free — iterate on retrieval there. Stages 2–3 run the real agent: roughly 100–160k input tokens per question, so the agent stage runs 6 questions unless you pass `--limit` (`--limit 0` = all). Every run is saved to `data/evals/runs/`, including each query and document read the agent made.

---

## Services (docker-compose)

| Service | Purpose |
|----------|---------|
| `rag-indexer` | One-shot: builds any RAG index that is missing or out of date, then exits |
| `backend` | FastAPI API on port 8765 |
| `worker` | Celery worker (threads pool, `WORKER_SLOTS` slots) consuming the `cells` queue; also runs the reaper |
| `redis` | Broker for Celery + pub/sub wake-ups for SSE (internal only) |
| `frontend` | Vite dev server on port 5173 |
| `chaos` | Chaos harness, only via `docker compose run --rm chaos ...` (profile `chaos`) |

---

## Required env vars

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | Column proposal + cell fill LLM calls |
| `DATABASE_URL` | SQLite path; in compose this is `sqlite+aiosqlite:////db/arbitrator.db` (shared volume) |
| `REDIS_URL` | Pub/sub channel for SSE wake-ups |
| `CELERY_BROKER_URL` | Celery broker for the `cells` queue |

### Execution settings (optional)

| Variable | Default | Purpose |
|----------|---------|---------|
| `WORKER_SLOTS` | `4` | Thread slots per worker process; compose passes it to `--concurrency` |
| `LEASE_SECONDS` | `60` | Cell lease length, set at claim |
| `REAPER_INTERVAL` | `10` | Seconds between reaper passes |
| `MAX_ATTEMPTS` | `3` | Lease expiries before a cell is failed |
| `PENDING_REQUEUE_SECONDS` | `600` | Pending cells sent longer ago than this are re-sent, even if the queue is busy |
| `LLM_TPM_LIMIT` | `2000000` | Gateway token budget, tokens per minute |
| `LLM_MAX_RETRIES` | `5` | Gateway retries on 429 / 5xx / timeouts / connection errors |
| `LLM_TIMEOUT` | `120` | Per-request timeout, seconds |
| `BROKER_VISIBILITY_TIMEOUT` | `3600` | Redis transport visibility timeout, seconds |

---

## Tests

```bash
# Backend
cd backend && poetry install --with dev && poetry run pytest

# Frontend
cd frontend && npm install && npm run test:run
```
