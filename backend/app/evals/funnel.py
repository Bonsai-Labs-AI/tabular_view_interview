"""Recall funnel over the golden question set.

Each golden question ("In how many cases has X ...?") lists the cases that count.
The funnel follows those cases through the pipeline:

  1. search  — one semantic_search with the question, top k: is the case in the results?
  2. agent   — across every search/read the cell agent made: did it see the case?
  3. answer  — is the case cited in the final answer, and is the count right?

A case is "found" at a stage when any chunk of its document is there (--detailed
also scores the exact paragraph). Stage 1 costs only query embeddings; stages 2-3
run the real agent (~100k input tokens per question on gpt-6.1-terra), so the agent
stage defaults to a handful of questions.

    python -m app.evals.funnel                          # stage 1 only, all questions
    python -m app.evals.funnel --stage agent            # stages 1-3, first 6 questions
    python -m app.evals.funnel --stage agent --limit 0  # stages 1-3, every question
    python -m app.evals.funnel --arbitrator arb_1 --k 50 --detailed

Each run is saved to data/evals/runs/ with per-question results and, for the agent
stage, every query and read the agent made.
"""
from __future__ import annotations

import argparse
import asyncio
import contextvars
import json
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from types import SimpleNamespace

from .. import llm
from ..config import settings
from ..rag.search import semantic_search
from ..workers import cell_worker as cw

DATA = Path(__file__).resolve().parent.parent.parent.parent / "data"
GOLDEN = DATA / "evals" / "golden.json"
RUNS = DATA / "evals" / "runs"
DOCS = DATA / "documents"

RESEARCH_GOAL = "Profile this arbitrator's track record on procedural and merits issues for arbitrator selection."


# ---------------------------------------------------------------- matching

def _doc_hit(case: dict, results: list[dict]) -> bool:
    return any(r["filename"] == case["filename"] for r in results)


def _para_hit(case: dict, results: list[dict]) -> bool:
    for r in results:
        if r["filename"] != case["filename"]:
            continue
        if case.get("paragraph") is not None:
            if case["paragraph"] in (r.get("paragraphs") or []):
                return True
        elif r.get("page_start") is not None and r["page_start"] <= case["page"] <= (r.get("page_end") or r["page_start"]):
            return True
    return False


def _first_int(text: str) -> int | None:
    words = {"zero": 0, "no": 0, "none": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
    m = re.search(r"\b(\d+|" + "|".join(words) + r")\b", text.lower())
    if not m:
        return None
    return int(m.group(1)) if m.group(1).isdigit() else words[m.group(1)]


# ---------------------------------------------------------------- stage 1

async def run_search(q: dict, k: int) -> dict:
    results = await semantic_search(q["arbitrator_id"], q["question"], k=k)
    return {"search": [{"filename": r["filename"], "paragraphs": r.get("paragraphs"), "page_start": r.get("page_start"),
                        "page_end": r.get("page_end")} for r in results]}


# ---------------------------------------------------------------- stages 2-3

# Per-question trace of what the agent did (queries, reads), set by run_agent.
_trace: contextvars.ContextVar[dict] = contextvars.ContextVar("trace")


async def _traced_search(arbitrator_id: str, query: str, k: int = 5, **kw: Any) -> list[dict]:
    _trace.get()["queries"].append({"query": query, "k": k})
    return await semantic_search(arbitrator_id, query, k=k, **kw)


async def _read_from_disk(arbitrator_id: str, filename: str | None = None, doc_type: str | None = None):
    """read_document without the app DB: look the file up in data/documents."""
    _trace.get()["reads"].append({"filename": filename, "doc_type": doc_type})
    for d in DOCS.glob(f"{arbitrator_id}_*"):
        name = filename or (f"{doc_type}.md" if doc_type else None)
        if name and (d / name).is_file():
            return name, (d / name).read_text(encoding="utf-8")
    return None


class _Usage:
    calls = tokens_in = tokens_out = 0


def _metered(client: llm.GatewayClient, usage: _Usage) -> SimpleNamespace:
    """A view of the shared gateway client whose chat calls are counted into `usage`."""
    async def create(*a, **kw):
        r = await client.chat.completions.create(*a, **kw)
        usage.calls += 1
        if getattr(r, "usage", None):
            usage.tokens_in += r.usage.prompt_tokens
            usage.tokens_out += r.usage.completion_tokens
        return r

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


async def run_agent(q: dict, usage: _Usage) -> dict:
    trace = {"queries": [], "reads": []}
    _trace.set(trace)
    client = _metered(llm.client(), usage)
    retrieved: dict[str, dict] = {}
    findings = await cw._run_doc_subagent(
        client, arbitrator_id=q["arbitrator_id"], arbitrator_name=q["arbitrator_name"],
        column_name="Golden question", column_description=q["question"], output_type="text",
        research_goal=RESEARCH_GOAL, retrieved=retrieved,
    )
    result = await cw._run_synthesis(
        client, doc_findings=findings, retrieved=retrieved, arbitrator_name=q["arbitrator_name"],
        column_name="Golden question", column_description=q["question"], output_type="text",
    )
    slim = lambda h: {k: h.get(k) for k in ("chunk_id", "filename", "paragraphs", "page_start", "page_end")}  # noqa: E731
    return {
        "agent": [slim(h) for h in retrieved.values()],
        "answer": [slim(c) for c in result["citations"]],
        "answer_text": result["answer"],
        "answer_count": _first_int(result["answer"]),
        "trace": trace,
    }


# ---------------------------------------------------------------- report

def _score(questions: list[dict], rows: dict[str, dict], stages: list[str]) -> list[dict]:
    """Per-question, per-case found flags for each stage (case-level and paragraph-level)."""
    scored = []
    for q in questions:
        r = rows.get(q["question_id"])
        if r is None:
            continue
        cases = [{**c, **{s: _doc_hit(c, r[s]) for s in stages}, **{f"{s}_para": _para_hit(c, r[s]) for s in stages}}
                 for c in q["cases"]]
        distractors = [{**d, **{s: _doc_hit(d, r[s]) for s in stages}} for d in q.get("distractors", [])]
        scored.append({"question_id": q["question_id"], "count": q["count"], "cases": cases,
                       "distractors": distractors, **{k: v for k, v in r.items() if k not in stages}})
    return scored


def _pct(n: int, t: int) -> str:
    return f"{n:4d}/{t:<4d} {n / t:4.0%}" if t else "   -"


def report(scored: list[dict], stages: list[str], *, k: int, detailed: bool, usage: _Usage | None) -> None:
    cases = [c for q in scored for c in q["cases"]]
    labels = {"search": f"1. search (top {k})", "agent": "2. agent saw it", "answer": "3. cited in answer"}
    print(f"\n{len(scored)} questions, {len(cases)} cases to find\n")
    for s in stages:
        print(f"  {labels[s]:22s} {_pct(sum(c[s] for c in cases), len(cases))}")
    if "answer" in stages:
        ok = sum(r["answer_count"] is not None and r["count"]["min"] <= r["answer_count"] <= r["count"]["max"]
                 for r in scored)
        print(f"  {'   count right':22s} {_pct(ok, len(scored))}")
    if usage is not None:
        print(f"\n  agent: {usage.calls} LLM calls, {usage.tokens_in:,} input / {usage.tokens_out:,} output tokens "
              f"(~{usage.tokens_in // max(1, len(scored)):,} input per question)")
    if not detailed:
        return

    print("\n  exact paragraph:")
    for s in stages:
        print(f"  {labels[s]:22s} {_pct(sum(c[f'{s}_para'] for c in cases), len(cases))}")
    tags = sorted({c["tag"] for c in cases if "tag" in c})
    if tags:
        print("\n  by tag (case-level): " + "  ".join(f"{s:>16s}" for s in stages))
        for t in tags:
            sub = [c for c in cases if c.get("tag") == t]
            print(f"  {t:20s} " + "  ".join(f"{_pct(sum(c[s] for c in sub), len(sub)):>16s}" for s in stages))
    ds = [d for q in scored for d in q["distractors"]]
    if ds:
        print("\n  distractor documents (may be cited to explain an exclusion): "
              + "  ".join(f"{s}={sum(d[s] for d in ds)}/{len(ds)}" for s in stages))
    print("\n  per question:")
    for q in scored:
        last = stages[-1]
        missed = [c["case"] for c in q["cases"] if not c[last]]
        count = f" | answer {q['answer_count']} (expected {q['count']['min']}" + (
            f"–{q['count']['max']})" if q["count"]["max"] != q["count"]["min"] else ")") if "answer_count" in q else ""
        print(f"  {q['question_id']}: {len(q['cases']) - len(missed)}/{len(q['cases'])} at {last}{count}")
        for m in missed:
            print(f"      missed: {m}")


# ---------------------------------------------------------------- main

async def main(args: argparse.Namespace) -> None:
    golden = json.loads(Path(args.golden).read_text(encoding="utf-8"))["questions"]
    if args.arbitrator:
        golden = [q for q in golden if q["arbitrator_id"] == args.arbitrator]
    stages = ["search"] if args.stage == "search" else ["search", "agent", "answer"]
    limit = args.limit if args.limit is not None else (0 if args.stage == "search" else 6)
    if limit:
        golden = golden[:limit]

    if args.model:
        settings.agent_model = args.model
    usage = _Usage() if args.stage == "agent" else None
    if usage is not None:
        cw.semantic_search = _traced_search  # record the agent's queries
        cw._read_document = _read_from_disk  # read documents from disk, not the app DB
        print(f"Running the agent ({settings.agent_model}) on {len(golden)} questions — this calls the LLM.")

    sem = asyncio.Semaphore(args.concurrency)
    rows: dict[str, dict] = {}

    async def one(q: dict) -> None:
        async with sem:
            t0 = time.monotonic()
            try:
                row = await run_search(q, args.k)
                if usage is not None:
                    row |= await run_agent(q, usage)
            except Exception as e:  # keep going; report the failure
                print(f"  ! {q['question_id']}: {e!r}")
                return
            rows[q["question_id"]] = row | {"seconds": round(time.monotonic() - t0, 1)}
            if usage is not None:
                print(f"  {q['question_id']} done ({time.monotonic() - t0:.0f}s)")

    await asyncio.gather(*[one(q) for q in golden])
    scored = _score(golden, rows, stages)
    report(scored, stages, k=args.k, detailed=args.detailed, usage=usage)

    RUNS.mkdir(parents=True, exist_ok=True)
    name = f"{datetime.now():%Y%m%d-%H%M%S}_{args.stage}" + (f"_{settings.agent_model}" if usage else "") + ".json"
    run = {"stage": args.stage, "k": args.k, "model": settings.agent_model if usage else None, "questions": scored}
    (RUNS / name).write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  saved -> {RUNS / name}")


def cli() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["search", "agent"], default="search",
                    help="search = stage 1 only (cheap); agent = stages 1-3 (runs the LLM agent)")
    ap.add_argument("--arbitrator", help="only this arbitrator's questions, e.g. arb_1")
    ap.add_argument("--limit", type=int, help="max questions (default: all for search, 6 for agent; 0 = all)")
    ap.add_argument("--k", type=int, default=20, help="results for the stage-1 search")
    ap.add_argument("--golden", default=str(GOLDEN), help="golden question file")
    ap.add_argument("--detailed", action="store_true", help="exact-paragraph scores and per-question misses")
    ap.add_argument("--model", help="agent model for stages 2-3 (default: settings.agent_model)")
    ap.add_argument("--concurrency", type=int, default=4)
    asyncio.run(main(ap.parse_args()))


if __name__ == "__main__":
    cli()
