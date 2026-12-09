"""Tests for the cell worker pipeline.

Covers:
- fill_cell happy path: doc subagent -> synthesis -> resolved citations
  persisted on the cell and recorded in the cell_done event
- fill_cell tags every LLM call with the cell id
- fill_cell is a no-op when the cell is leased, done or failed
- fill_cell records a short error when the agent raises
- fill_cell marks failed when row/table/column are missing
- _run_subagent gives up after MAX_SUBAGENT_TURNS turns of non-submit tool calls
- _run_synthesis raises RuntimeError when the model returns no tool_calls
- citation validation: unknown chunk_ids dropped, quotes resolved to the
  verbatim chunk text (or cleared), excerpts capped around the quote
- semantic_search results are rendered with chunk_ids and citations; k is capped
- read_document: filename + page/paragraph ranges, output cap with a
  continuation note, legacy doc_type lookup, covered chunks made citable
"""
from __future__ import annotations

import json
import time

import pytest
from sqlalchemy import select

from app import config as app_config
from app.models import Cell, Document, Event, Row, Table, TableColumn
from app.rag import index as index_module
from app.rag.chunker import chunk_document, parse_document
from app.rag.index import ArbitratorIndex, ChunkMeta
from app.workers import cell_worker
from app.workers.cell_worker import _ChunkRef, _SubagentFindings
from tests.conftest import (
    _ScriptedOpenAI,
    make_response,
    make_submit_answer_response,
    make_submit_findings_response,
    make_tool_call,
)


@pytest.fixture(autouse=True)
def isolated_rag_index(tmp_path, monkeypatch):
    """Point the RAG index at an empty dir so load_index raises IndexNotBuilt
    unless a test installs its own index."""
    monkeypatch.setattr(app_config.settings, "rag_index_dir", str(tmp_path / "rag_index"))
    index_module.reset_cache()
    yield
    index_module.reset_cache()


async def _seed_table_with_one_cell(session_factory) -> tuple[str, str, str, str]:
    """Insert one table, one row, one column, one pending cell.

    Returns (table_id, row_id, column_id, cell_id).
    """
    async with session_factory() as db:
        table = Table(id="t1", research_goal="goal", status="draft")
        row = Row(id="r1", table_id="t1", arbitrator_id="arb_1", name="Vance")
        col = TableColumn(
            id="c1",
            table_id="t1",
            name="Background",
            description="academic background",
            output_type="short_text",
            required_evidence=False,
        )
        cell = Cell(
            id="cell1",
            table_id="t1",
            row_id="r1",
            column_id="c1",
            status="pending",
        )
        db.add_all([table, row, col, cell])
        await db.commit()
    return "t1", "r1", "c1", "cell1"


_AWARD_CHUNK = (
    "45. The Tribunal awards compound interest at   LIBOR plus 2%, "
    "compounded annually.\n\n46. Costs follow the event."
)


def _hit(chunk_id: str = "final_award_x.md#3", chunk: str = _AWARD_CHUNK, **over) -> dict:
    """A semantic_search hit with full citation metadata."""
    hit = {
        "chunk_id": chunk_id,
        "filename": "final_award_x.md",
        "doc_type": "final_award",
        "title": "Final Award — X v Y",
        "date": "2021-11-14",
        "section_path": ["V. INTEREST"],
        "page_start": 12,
        "page_end": 12,
        "paragraphs": [45, 46],
        "citation": "final_award_x.md · V. INTEREST · p. 12 · ¶¶ 45–46",
        "chunk": chunk,
        "score": 0.0325,
    }
    hit.update(over)
    return hit


@pytest.fixture
def fake_search(monkeypatch):
    """Replace semantic_search with one that returns `_hit()`."""
    calls: list[dict] = []

    async def search(arbitrator_id, query, k):
        calls.append({"arb": arbitrator_id, "query": query, "k": k})
        return [_hit()]

    monkeypatch.setattr(cell_worker, "semantic_search", search)
    return calls


def _happy_path_responses() -> list:
    """A canonical scripted sequence for a single fill_cell run.

    Order matches the coordinator pipeline:
      1. doc subagent: semantic_search
      2. doc subagent: submit_findings with evidence
      3. synthesis: submit_answer with citations
    """
    return [
        make_response(tool_calls=[make_tool_call("semantic_search", {"query": "interest"})]),
        make_submit_findings_response(
            "Awarded compound interest [final_award_x.md#3].",
            evidence=[{"chunk_id": "final_award_x.md#3", "quote": "compound interest"}],
        ),
        make_submit_answer_response(
            answer="Final answer",
            confidence="high",
            reasoning="combined evidence",
            citations=[{
                "chunk_id": "final_award_x.md#3",
                "quote": "awards compound interest at LIBOR plus 2%",
            }],
        ),
    ]


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


async def _events(session_factory, table_id: str = "t1") -> list[Event]:
    async with session_factory() as db:
        result = await db.execute(select(Event).where(Event.table_id == table_id).order_by(Event.seq))
        return list(result.scalars())


@pytest.mark.asyncio
async def test_fill_cell_happy_path(session_factory, scripted_openai_factory, fake_search):
    _, _, _, cell_id = await _seed_table_with_one_cell(session_factory)
    fake = scripted_openai_factory(_happy_path_responses())

    await cell_worker.fill_cell(cell_id)

    async with session_factory() as db:
        cell = await db.get(Cell, cell_id)
        assert cell.status == "done"
        assert cell.attempt == 1
        assert cell.error is None
        assert cell.value == "Final answer"
        assert cell.confidence == "high"
        assert cell.reasoning == "combined evidence"
        assert cell.citations == [{
            "chunk_id": "final_award_x.md#3",
            "filename": "final_award_x.md",
            "title": "Final Award — X v Y",
            "doc_type": "final_award",
            "date": "2021-11-14",
            "section_path": ["V. INTEREST"],
            "page_start": 12,
            "page_end": 12,
            "paragraphs": [45, 46],
            "citation": "final_award_x.md · V. INTEREST · p. 12 · ¶¶ 45–46",
            # Resolved to the verbatim span, including the original spacing.
            "quote": "awards compound interest at   LIBOR plus 2%",
            "excerpt": _AWARD_CHUNK,
        }]
        table = await db.get(Table, "t1")
        assert table.status == "done"

    evs = await _events(session_factory)
    assert [(e.seq, e.type) for e in evs] == [(1, "cell_working"), (2, "cell_done"), (3, "table_status")]
    assert evs[0].payload == {"cellId": cell_id, "rowId": "r1", "columnId": "c1", "attempt": 1}
    done = evs[1].payload
    assert (done["cellId"], done["rowId"], done["columnId"]) == (cell_id, "r1", "c1")
    assert done["citations"] == cell.citations
    assert done["reasoning"] == "combined evidence"
    assert "sources" not in done
    assert evs[2].payload == {"status": "done"}

    # Every tool-using call keeps reasoning off; no web tools are offered.
    assert len(fake.calls) == 3
    for call in fake.calls:
        assert call["reasoning_effort"] == "none"
        names = {t["function"]["name"] for t in call["tools"]}
        assert "web_search" not in names
        assert call["extra_headers"]["X-Tabular-Cell"] == cell_id

    # Synthesis sees the server-side citation string for the evidence chunk.
    synthesis_prompt = fake.calls[-1]["messages"][-1]["content"]
    assert "chunk_id=final_award_x.md#3 final_award_x.md · V. INTEREST · p. 12 · ¶¶ 45–46" in synthesis_prompt


@pytest.mark.asyncio
async def test_fill_cell_publishes_wakeups_after_commit(
    session_factory, scripted_openai_factory, fake_search, monkeypatch
):
    _, _, _, cell_id = await _seed_table_with_one_cell(session_factory)
    scripted_openai_factory(_happy_path_responses())
    published: list[tuple[str, dict]] = []

    async def capture(table_id, message):
        published.append((table_id, message))

    monkeypatch.setattr(cell_worker.cells.events.sse, "publish", capture)

    await cell_worker.fill_cell(cell_id)

    # Wake-ups carry only the newest seq; clients read the events from the DB.
    assert published == [("t1", {"seq": 1}), ("t1", {"seq": 3})]


# ---------------------------------------------------------------------------
# Claim guard: leased / finished cells are left alone
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("existing_status", ["working", "done", "failed"])
@pytest.mark.asyncio
async def test_fill_cell_skips_cells_it_cannot_claim(
    session_factory, scripted_openai_factory, existing_status
):
    _, _, _, cell_id = await _seed_table_with_one_cell(session_factory)
    async with session_factory() as db:
        cell = await db.get(Cell, cell_id)
        cell.status = existing_status
        cell.attempt = 1
        cell.lease_owner = "other-host:1"
        cell.lease_expires_at = time.time() + 60
        await db.commit()

    fake = scripted_openai_factory([])  # no responses queued: would fail if called

    await cell_worker.fill_cell(cell_id)

    async with session_factory() as db:
        cell = await db.get(Cell, cell_id)
        assert cell.status == existing_status
        assert cell.attempt == 1

    assert fake.calls == [], "Worker must not call the LLM for a cell it did not claim"
    assert await _events(session_factory) == []


@pytest.mark.asyncio
async def test_fill_cell_takes_over_an_expired_lease(
    session_factory, scripted_openai_factory, fake_search
):
    _, _, _, cell_id = await _seed_table_with_one_cell(session_factory)
    async with session_factory() as db:
        cell = await db.get(Cell, cell_id)
        cell.status = "working"
        cell.attempt = 1
        cell.lease_owner = "dead-host:1"
        cell.lease_expires_at = time.time() - 1
        await db.commit()

    scripted_openai_factory(_happy_path_responses())
    await cell_worker.fill_cell(cell_id)

    async with session_factory() as db:
        cell = await db.get(Cell, cell_id)
        assert cell.status == "done"
        assert cell.attempt == 2
        assert cell.lease_failures == 1


# ---------------------------------------------------------------------------
# Agent errors -> failed with a short error
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fill_cell_records_agent_error(session_factory, scripted_openai_factory):
    _, _, _, cell_id = await _seed_table_with_one_cell(session_factory)

    def always_fail(**_kwargs):
        raise RuntimeError("hard failure\nwith a long traceback-ish tail")

    fake = scripted_openai_factory(handler=always_fail)

    await cell_worker.fill_cell(cell_id)

    async with session_factory() as db:
        cell = await db.get(Cell, cell_id)
        assert cell.status == "failed"
        assert cell.error == "RuntimeError: hard failure"
        assert (await db.get(Table, "t1")).status == "done"

    # Non-API errors are not retried.
    assert len(fake.calls) == 1
    evs = await _events(session_factory)
    assert [e.type for e in evs] == ["cell_working", "cell_failed", "table_status"]
    assert evs[1].payload["error"] == "RuntimeError: hard failure"


def test_describe_error_is_capped():
    err = cell_worker.cells.describe_error(ValueError("x" * 1000))
    assert err.startswith("ValueError: xxx")
    assert len(err) == cell_worker.cells.ERROR_MAX_CHARS


# ---------------------------------------------------------------------------
# Missing row/table/column refs -> mark failed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fill_cell_marks_failed_when_refs_missing(session_factory):
    """Cell exists but row/table/column rows are missing -> failed."""
    async with session_factory() as db:
        # NOTE: we add a cell pointing at non-existent row/column/table IDs.
        cell = Cell(
            id="orphan",
            table_id="missing-table",
            row_id="missing-row",
            column_id="missing-column",
            status="pending",
        )
        db.add(cell)
        await db.commit()

    await cell_worker.fill_cell("orphan")

    async with session_factory() as db:
        cell = await db.get(Cell, "orphan")
        assert cell.status == "failed"
        assert "missing" in cell.error


# ---------------------------------------------------------------------------
# _run_subagent turn-budget exit
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_subagent_exits_when_turn_budget_exhausted(monkeypatch):
    """Model keeps emitting an unknown tool call -> subagent returns the
    'exceeded turn budget' findings instead of looping forever.
    """
    monkeypatch.setattr(cell_worker, "MAX_SUBAGENT_TURNS", 3)

    def handler(**_kwargs):
        return make_response(
            tool_calls=[make_tool_call("not_a_real_tool", {"foo": "bar"})]
        )

    fake = _ScriptedOpenAI(handler=handler)
    result = await cell_worker._run_subagent(
        fake,
        system="sys",
        user="user",
        arbitrator_id="arb_1",
        tools=cell_worker._DOC_SUBAGENT_TOOLS,
    )
    assert "exceeded turn budget" in result.summary.lower()
    assert result.evidence == []
    assert len(fake.calls) == 3


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------


async def _synthesize(fake, retrieved: dict, evidence: list | None = None) -> dict:
    return await cell_worker._run_synthesis(
        fake,
        doc_findings=_SubagentFindings(summary="d", evidence=evidence or []),
        retrieved=retrieved,
        arbitrator_name="Vance",
        column_name="Background",
        column_description="background",
        output_type="short_text",
    )


@pytest.mark.asyncio
async def test_run_synthesis_raises_when_no_tool_calls():
    """Synthesis model returning content but no tool_calls -> RuntimeError."""
    fake = _ScriptedOpenAI([make_response(content="just text")])

    with pytest.raises(RuntimeError, match="submit_answer"):
        await _synthesize(fake, retrieved={})


@pytest.mark.asyncio
async def test_run_synthesis_drops_citations_to_unretrieved_chunks(caplog):
    fake = _ScriptedOpenAI([make_submit_answer_response(citations=[
        {"chunk_id": "final_award_x.md#3", "quote": "Costs follow the event."},
        {"chunk_id": "made_up.md#0", "quote": "anything"},
    ])])

    result = await _synthesize(fake, retrieved={"final_award_x.md#3": _hit()})

    assert [c["chunk_id"] for c in result["citations"]] == ["final_award_x.md#3"]
    assert result["citations"][0]["quote"] == "Costs follow the event."
    assert "made_up.md#0" in caplog.text


@pytest.mark.asyncio
async def test_run_synthesis_allows_an_answer_without_citations():
    fake = _ScriptedOpenAI([make_submit_answer_response(
        answer="Not found in the documents.", confidence="low", citations=[],
    )])
    result = await _synthesize(fake, retrieved={})
    assert result["citations"] == []
    assert result["confidence"] == "low"


@pytest.mark.asyncio
async def test_run_synthesis_lists_only_retrieved_evidence():
    fake = _ScriptedOpenAI([make_submit_answer_response()])
    await _synthesize(
        fake,
        retrieved={"final_award_x.md#3": _hit()},
        evidence=[
            _ChunkRef(chunk_id="final_award_x.md#3", quote="compound interest"),
            _ChunkRef(chunk_id="ghost.md#1", quote="never retrieved"),
        ],
    )
    prompt = fake.calls[0]["messages"][-1]["content"]
    assert 'chunk_id=final_award_x.md#3 final_award_x.md · V. INTEREST' in prompt
    assert '"compound interest"' in prompt
    assert "ghost.md#1" not in prompt
    assert fake.calls[0]["reasoning_effort"] == "none"


# ---------------------------------------------------------------------------
# Citation resolution
# ---------------------------------------------------------------------------


def test_locate_quote_returns_verbatim_span():
    text = "The **Tribunal** finds that\nthe Claimant’s case\n\nfails."
    assert cell_worker._locate_quote(text, "the tribunal finds that the claimant's case") == (
        "The **Tribunal** finds that\nthe Claimant’s case"
    )
    assert cell_worker._locate_quote(text, "…case fails...") == "case\n\nfails"
    assert cell_worker._locate_quote(text, "the Respondent's case") is None
    assert cell_worker._locate_quote(text, "  ") is None


def test_resolve_citations_clears_unmatched_quotes_and_dedupes():
    retrieved = {"final_award_x.md#3": _hit()}
    out = cell_worker._resolve_citations(
        [
            _ChunkRef(chunk_id="final_award_x.md#3", quote="simple interest at 5%"),
            _ChunkRef(chunk_id="final_award_x.md#3", quote="simple interest at 5%"),
            _ChunkRef(chunk_id="", quote="no id"),
        ],
        retrieved,
    )
    assert len(out) == 1
    assert out[0]["quote"] == ""
    assert out[0]["excerpt"] == _AWARD_CHUNK


def test_resolve_citations_caps_quote_and_centres_excerpt_on_it():
    long_chunk = ("Background sentence. " * 100) + "KEY " + ("x" * 400) + (" Tail sentence." * 100)
    quote = "KEY " + "x" * 400
    out = cell_worker._resolve_citations(
        [_ChunkRef(chunk_id="c#1", quote=quote)],
        {"c#1": _hit("c#1", chunk=long_chunk)},
    )
    (c,) = out
    assert len(c["quote"]) <= cell_worker.QUOTE_MAX_CHARS
    assert c["quote"].startswith("KEY xxx")
    assert c["quote"] in c["excerpt"]
    assert c["excerpt"].startswith("… ") and c["excerpt"].endswith(" …")
    assert len(c["excerpt"]) <= cell_worker.EXCERPT_MAX_CHARS + 4


# ---------------------------------------------------------------------------
# semantic_search tool routing in the subagent loop
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_subagent_routes_semantic_search_tool_call(monkeypatch):
    """When the model calls semantic_search, the subagent should call the
    semantic_search function, feed results back as the tool result, record
    the hits as citable, then accept the model's submit_findings.
    """
    captured: dict = {}

    async def fake_search(arbitrator_id, query, k):
        captured.update({"arb": arbitrator_id, "query": query, "k": k})
        return [
            _hit("cv.md#0", "Yale 1991", filename="cv.md", doc_type="cv", citation="cv.md"),
            _hit("news.md#2", "Chair of ICC tribunal", filename="news.md", doc_type="news"),
        ]

    monkeypatch.setattr(cell_worker, "semantic_search", fake_search)

    responses = iter([
        make_response(tool_calls=[make_tool_call(
            "semantic_search",
            {"query": "education background", "k": 3},
            call_id="call_1",
        )]),
        make_response(tool_calls=[make_tool_call(
            "submit_findings",
            {"summary": "Yale '91; ICC chair", "evidence": [{"chunk_id": "cv.md#0", "quote": "Yale 1991"}]},
            call_id="call_2",
        )]),
    ])

    fake = _ScriptedOpenAI(handler=lambda **_: next(responses))
    retrieved: dict = {}
    result = await cell_worker._run_subagent(
        fake,
        system="sys",
        user="user",
        arbitrator_id="arb_42",
        tools=cell_worker._DOC_SUBAGENT_TOOLS,
        retrieved=retrieved,
    )

    assert captured == {"arb": "arb_42", "query": "education background", "k": 3}
    assert "Yale" in result.summary
    assert result.evidence == [_ChunkRef(chunk_id="cv.md#0", quote="Yale 1991")]
    assert set(retrieved) == {"cv.md#0", "news.md#2"}
    assert len(fake.calls) == 2


def _tool_messages(fake: _ScriptedOpenAI) -> list[str]:
    return [
        m["content"] for m in fake.calls[-1]["messages"]
        if isinstance(m, dict) and m.get("role") == "tool"
    ]


async def _run_doc_tool_call(
    tool_name: str,
    args: dict,
    arbitrator_id: str = "arb_1",
    retrieved: dict | None = None,
) -> str:
    """Drive one tool call through _run_subagent and return the tool result."""
    responses = iter([
        make_response(tool_calls=[make_tool_call(tool_name, args, call_id="call_1")]),
        make_submit_findings_response("done"),
    ])
    fake = _ScriptedOpenAI(handler=lambda **_: next(responses))
    await cell_worker._run_subagent(
        fake, system="sys", user="user", arbitrator_id=arbitrator_id,
        tools=cell_worker._DOC_SUBAGENT_TOOLS, retrieved=retrieved,
    )
    (content,) = _tool_messages(fake)
    return content


@pytest.mark.asyncio
async def test_semantic_search_results_show_citations_and_cap_k(monkeypatch):
    captured: dict = {}

    async def fake_search(arbitrator_id, query, k):
        captured["k"] = k
        return [_hit(
            "award_icc_25118.md#7",
            "45. Compound interest is awarded.",
            citation="award_icc_25118.md · V. INTEREST · p. 12 · ¶ 45",
        )]

    monkeypatch.setattr(cell_worker, "semantic_search", fake_search)
    content = await _run_doc_tool_call("semantic_search", {"query": "interest", "k": 50})

    assert captured["k"] == 20
    assert (
        "[1] chunk_id=award_icc_25118.md#7 "
        "**award_icc_25118.md · V. INTEREST · p. 12 · ¶ 45** (score=0.033)"
    ) in content
    assert "45. Compound interest is awarded." in content


_LONG_AWARD = "\n".join(
    ["---", "doc_id: x", "title: Final Award", "doc_type: award", "date: 2021-11-14", "---", ""]
    + [
        f"<!-- page {p} -->\n*Final Award*\n\n"
        + "\n\n".join(
            f"{n}. Paragraph {n} discusses interest. " + "Filler sentence here. " * 40
            for n in range(p * 3 - 2, p * 3 + 1)
        )
        + f"\n\n*Final Award — Page {p} of 30*\n"
        for p in range(1, 31)
    ]
)


async def _seed_documents(session_factory) -> None:
    async with session_factory() as db:
        db.add_all([
            Document(arbitrator_id="arb_1", doc_type="award_icc_25118",
                     filename="award_icc_25118.md", content=_LONG_AWARD),
            Document(arbitrator_id="arb_1", doc_type="cv", filename="cv.md",
                     content="# CV\n\nEducated at Yale."),
        ])
        await db.commit()


@pytest.mark.asyncio
async def test_read_document_by_filename_and_page_range(session_factory):
    await _seed_documents(session_factory)
    content = await _run_doc_tool_call(
        "read_document", {"filename": "award_icc_25118.md", "page_start": 4, "page_end": 5},
    )
    assert content.startswith("# Final Award — award_icc_25118.md (award, 2021-11-14) — 30 pages")
    assert "[Page 4]" in content and "[Page 5]" in content
    assert "10. Paragraph 10" in content and "15. Paragraph 15" in content
    assert "9. Paragraph 9 " not in content and "16. Paragraph 16" not in content
    assert "Page 4 of 30" not in content  # running footer stripped


@pytest.mark.asyncio
async def test_read_document_by_paragraph_range(session_factory):
    await _seed_documents(session_factory)
    content = await _run_doc_tool_call(
        "read_document", {"filename": "award_icc_25118.md", "para_start": 20, "para_end": 21},
    )
    assert "20. Paragraph 20" in content and "21. Paragraph 21" in content
    assert "22. Paragraph 22" not in content


@pytest.mark.asyncio
async def test_read_document_caps_output_and_explains_how_to_continue(session_factory):
    await _seed_documents(session_factory)
    content = await _run_doc_tool_call("read_document", {"filename": "award_icc_25118.md"})

    from app.rag.chunker import count_tokens
    from app.rag.reader import READ_MAX_TOKENS

    assert count_tokens(content) <= READ_MAX_TOKENS + 100
    assert "[Truncated" in content
    assert 'call read_document with filename="award_icc_25118.md", para_start=' in content


@pytest.mark.asyncio
async def test_read_document_accepts_legacy_doc_type(session_factory):
    await _seed_documents(session_factory)
    content = await _run_doc_tool_call("read_document", {"doc_type": "cv"})
    assert "Educated at Yale." in content


@pytest.mark.asyncio
async def test_read_document_unknown_filename(session_factory):
    await _seed_documents(session_factory)
    content = await _run_doc_tool_call("read_document", {"filename": "nope.md"})
    assert "No document 'nope.md' available" in content


@pytest.mark.asyncio
async def test_read_document_without_index_lists_no_chunks(session_factory):
    await _seed_documents(session_factory)
    retrieved: dict = {}
    content = await _run_doc_tool_call(
        "read_document", {"filename": "award_icc_25118.md", "para_start": 20, "para_end": 21},
        retrieved=retrieved,
    )
    assert "Chunks in this excerpt" not in content
    assert retrieved == {}


def _install_index(arbitrator_id: str, filename: str, content: str) -> list[ChunkMeta]:
    """Index `content` with the real chunker and install it in the index cache."""
    meta = parse_document(content, filename).meta
    chunks = [
        ChunkMeta(
            arbitrator_id=arbitrator_id, filename=filename, doc_type=meta.doc_type,
            chunk_index=i, text=c.text, chunk_id=f"{filename}#{i}", title=meta.title,
            date=meta.date, section_path=tuple(c.section_path), page_start=c.page_start,
            page_end=c.page_end, paragraphs=tuple(c.paragraphs),
        )
        for i, c in enumerate(chunk_document(content, filename=filename))
    ]
    index_module._cache[arbitrator_id] = ArbitratorIndex(arbitrator_id, chunks, index=None)
    return chunks


@pytest.mark.asyncio
async def test_read_document_lists_covered_chunks_and_makes_them_citable(session_factory):
    await _seed_documents(session_factory)
    chunks = _install_index("arb_1", "award_icc_25118.md", _LONG_AWARD)
    expected = [c for c in chunks if {20, 21} & set(c.paragraphs)]
    assert expected

    retrieved: dict = {}
    content = await _run_doc_tool_call(
        "read_document", {"filename": "award_icc_25118.md", "para_start": 20, "para_end": 21},
        retrieved=retrieved,
    )

    assert "Chunks in this excerpt (cite by chunk_id):" in content
    for c in expected:
        assert f"chunk_id={c.chunk_id} {c.citation}" in content
    assert set(retrieved) == {c.chunk_id for c in expected}
    hit = retrieved[expected[0].chunk_id]
    assert hit["title"] == "Final Award"
    assert hit["chunk"] == expected[0].text
    # Chunks of the document that were not shown stay uncitable.
    assert chunks[0].chunk_id not in retrieved
