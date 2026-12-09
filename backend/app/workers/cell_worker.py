import json
import logging
import re
from typing import Any, Literal

from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from sqlalchemy import select

from .. import cells, llm
from ..config import settings
from ..database import async_session
from ..models import Document
from ..rag.index import ChunkMeta, IndexNotBuilt, load_index
from ..rag.reader import read_excerpt
from ..rag.search import chunk_to_hit, semantic_search

MAX_SUBAGENT_TURNS = 12
QUOTE_MAX_CHARS = 300
EXCERPT_MAX_CHARS = 1500
# Shorter chunk pieces (headings, "Yes.") are too generic to prove a
# read_document excerpt actually covers the chunk.
_MIN_MATCH_CHARS = 40

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class _ChunkRef(BaseModel):
    """A model-supplied pointer to a retrieved chunk. Validated server-side."""
    chunk_id: str = ""
    quote: str = ""


class _AnswerPayload(BaseModel):
    answer: str = Field(..., min_length=1)
    confidence: Literal["low", "medium", "high"]
    reasoning: str = Field(..., min_length=1)
    citations: list[_ChunkRef] = Field(default_factory=list)


class _SubagentFindings(BaseModel):
    summary: str = Field(..., min_length=1)
    evidence: list[_ChunkRef] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Tool primitives
# ---------------------------------------------------------------------------

async def _read_document(
    arbitrator_id: str,
    filename: str | None = None,
    doc_type: str | None = None,
) -> tuple[str, str] | None:
    """Return (filename, content) by filename, or by legacy doc_type."""
    if filename:
        condition = Document.filename == filename
    elif doc_type:
        condition = Document.doc_type == doc_type
    else:
        return None
    async with async_session() as db:
        result = await db.execute(
            select(Document).where(Document.arbitrator_id == arbitrator_id, condition)
        )
        doc = result.scalars().first()
        return (doc.filename, doc.content) if doc else None


def _int_arg(args: dict, key: str) -> int | None:
    value = args.get(key)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _chunks_in_excerpt(arbitrator_id: str, filename: str, excerpt: str) -> list[ChunkMeta]:
    """Indexed chunks of `filename` whose content appears in a read_document excerpt.

    The reader and the chunker share `parse_document`, so a rendered block's
    text is byte-identical to the corresponding piece of a chunk. A chunk
    counts as covered when one of its substantive non-heading pieces is
    present. Returns [] when the index is missing or stale.
    """
    try:
        index = load_index(arbitrator_id)
    except IndexNotBuilt:
        return []
    covered: list[ChunkMeta] = []
    for meta in index.chunks:
        if meta.filename != filename:
            continue
        pieces = [
            p for p in meta.text.split("\n\n")
            if len(p.strip()) >= _MIN_MATCH_CHARS and not p.startswith(("#", "[^"))
        ]
        if any(p in excerpt for p in pieces):
            covered.append(meta)
    return covered


# ---------------------------------------------------------------------------
# Citation validation
# ---------------------------------------------------------------------------

_QUOTE_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
_ELLIPSIS_ENDS = re.compile(r"^(?:\.\.\.|…)\s*|\s*(?:\.\.\.|…)$")


def _locate_quote(text: str, quote: str) -> str | None:
    """Return the exact span of `text` that `quote` refers to, or None.

    Matching ignores case, whitespace runs, markdown emphasis (* and _),
    curly-vs-straight quotes and leading/trailing ellipses, so a model that
    copied a passage slightly loosely still resolves to the verbatim text.
    """
    norm: list[str] = []
    positions: list[int] = []
    prev_space = True
    for i, ch in enumerate(text.translate(_QUOTE_CHARS)):
        if ch in "*_":
            continue
        if ch.isspace():
            if prev_space:
                continue
            ch, prev_space = " ", True
        else:
            ch, prev_space = ch.lower(), False
        norm.append(ch)
        positions.append(i)

    needle = quote.translate(_QUOTE_CHARS).replace("*", "").replace("_", "")
    needle = _ELLIPSIS_ENDS.sub("", " ".join(needle.split())).lower()
    if not needle:
        return None
    start = "".join(norm).find(needle)
    if start < 0:
        return None
    return text[positions[start] : positions[start + len(needle) - 1] + 1]


def _excerpt_around(text: str, quote: str) -> str:
    """Cap chunk text at EXCERPT_MAX_CHARS, keeping the quote in view."""
    if len(text) <= EXCERPT_MAX_CHARS:
        return text
    pos = text.find(quote) if quote else -1
    if pos < 0:
        return text[:EXCERPT_MAX_CHARS].rstrip() + " …"
    start = pos - (EXCERPT_MAX_CHARS - len(quote)) // 2
    start = max(0, min(start, len(text) - EXCERPT_MAX_CHARS))
    end = start + EXCERPT_MAX_CHARS
    return ("… " if start > 0 else "") + text[start:end] + (" …" if end < len(text) else "")


def _resolve_citations(refs: list[_ChunkRef], retrieved: dict[str, dict]) -> list[dict]:
    """Keep citations to chunks retrieved in this run, enriched for the UI.

    Unknown chunk_ids are dropped. A quote that cannot be found in its chunk
    is cleared rather than shown as verbatim text it isn't.
    """
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for ref in refs:
        hit = retrieved.get(ref.chunk_id)
        if hit is None:
            _log.warning("Dropping citation to chunk %r: not retrieved in this run", ref.chunk_id)
            continue
        quote = _locate_quote(hit["chunk"], ref.quote) if ref.quote.strip() else None
        if ref.quote.strip() and quote is None:
            _log.warning("Quote not found in chunk %s; keeping citation without it", ref.chunk_id)
        quote = (quote or "")[:QUOTE_MAX_CHARS].rstrip()
        if (ref.chunk_id, quote) in seen:
            continue
        seen.add((ref.chunk_id, quote))
        out.append({
            "chunk_id": ref.chunk_id,
            "filename": hit["filename"],
            "title": hit.get("title") or hit["filename"],
            "doc_type": hit["doc_type"],
            "date": hit.get("date"),
            "section_path": list(hit.get("section_path") or []),
            "page_start": hit.get("page_start"),
            "page_end": hit.get("page_end"),
            "paragraphs": list(hit.get("paragraphs") or []),
            "citation": hit.get("citation") or hit["filename"],
            "quote": quote,
            "excerpt": _excerpt_around(hit["chunk"], quote),
        })
    return out


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

_CHUNK_REF_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "chunk_id": {
            "type": "string",
            "description": "chunk_id exactly as shown in a semantic_search or read_document result.",
        },
        "quote": {
            "type": "string",
            "description": f"Short verbatim excerpt (max {QUOTE_MAX_CHARS} chars) copied from that chunk.",
        },
    },
    "required": ["chunk_id", "quote"],
}

_READ_DOCUMENT_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "read_document",
        "description": (
            "Read a document from the arbitrator's corpus, optionally limited to a "
            "page range or a numbered-paragraph range. Output is capped (~6k tokens); "
            "if truncated, the result says how to continue. Prefer narrow ranges "
            "around the pages/paragraphs cited by semantic_search. The result ends "
            "with the chunk_ids the excerpt covers, for citing."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Filename as shown in semantic_search citations, e.g. award_icc_25118.md.",
                },
                "page_start": {"type": "integer"},
                "page_end": {"type": "integer"},
                "para_start": {"type": "integer", "description": "First numbered paragraph (¶) to read."},
                "para_end": {"type": "integer", "description": "Last numbered paragraph (¶) to read."},
            },
            "required": ["filename"],
        },
    },
}

_SUBMIT_FINDINGS_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "submit_findings",
        "description": "Submit your research findings with the evidence supporting them",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "evidence": {"type": "array", "items": _CHUNK_REF_SCHEMA},
            },
            "required": ["summary", "evidence"],
        },
    },
}

_SUBMIT_ANSWER_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "submit_answer",
        "description": "Submit the final researched answer for this cell",
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "confidence": {
                    "type": "string",
                    "enum": ["low", "medium", "high"],
                },
                "reasoning": {"type": "string"},
                "citations": {"type": "array", "items": _CHUNK_REF_SCHEMA},
            },
            "required": ["answer", "confidence", "reasoning", "citations"],
        },
    },
}

_SEMANTIC_SEARCH_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "semantic_search",
        "description": (
            "Hybrid (semantic + keyword) search over the arbitrator's document corpus. "
            "Returns the top-k most relevant passages across all of their documents "
            "(awards, dissents, procedural orders, hearing transcripts, CVs, articles, "
            "news, and any other files in the corpus). Each passage comes with a "
            "chunk_id and a citation: filename, section, page(s) and numbered "
            "paragraph(s) (¶), or speaker for transcripts. Cite passages by chunk_id."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k": {
                    "type": "integer",
                    "description": "Number of passages to return (default 5, max 20).",
                },
            },
            "required": ["query"],
        },
    },
}

_DOC_SUBAGENT_TOOLS: list[Any] = [
    _SEMANTIC_SEARCH_TOOL,
    _READ_DOCUMENT_TOOL,
    _SUBMIT_FINDINGS_TOOL,
]


# ---------------------------------------------------------------------------
# Shared subagent loop runner
# ---------------------------------------------------------------------------

async def _run_subagent(
    client: AsyncOpenAI,
    system: str,
    user: str,
    arbitrator_id: str,
    *,
    tools: list[Any],
    retrieved: dict[str, dict] | None = None,
) -> _SubagentFindings:
    """Run a tool loop until submit_findings.

    Every chunk shown to the model (search hits and chunks covered by
    read_document excerpts) is recorded in `retrieved`, keyed by chunk_id,
    so citations can later be validated against what was actually read.
    """
    retrieved = retrieved if retrieved is not None else {}
    messages: list[Any] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    for _turn in range(MAX_SUBAGENT_TURNS):
        response = await client.chat.completions.create(
            model=settings.agent_model,
            # Chat Completions only allows function tools on this model with reasoning off.
            reasoning_effort="none",
            messages=messages,
            tools=tools,
        )
        msg = response.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            content = msg.content or "No findings."
            return _SubagentFindings(summary=content)

        tool_results: list[Any] = []
        submitted: _SubagentFindings | None = None
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)

            if tc.function.name == "submit_findings":
                submitted = _SubagentFindings.model_validate(args)
                break

            if tc.function.name == "semantic_search":
                k = max(1, min(int(args.get("k", 5)), 20))
                hits = await semantic_search(arbitrator_id, args["query"], k=k)
                if not hits:
                    content = "No matching chunks found in the corpus."
                else:
                    for h in hits:
                        if h.get("chunk_id"):
                            retrieved[h["chunk_id"]] = h
                    content = "\n\n---\n\n".join(
                        f"[{i}] chunk_id={h.get('chunk_id', '?')} "
                        f"**{h.get('citation') or h['filename']}** "
                        f"(score={h['score']:.3f})\n{h['chunk']}"
                        for i, h in enumerate(hits, start=1)
                    )
                tool_results.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": content}
                )
            elif tc.function.name == "read_document":
                requested = args.get("filename") or args.get("doc_type")
                doc = await _read_document(
                    arbitrator_id,
                    filename=args.get("filename"),
                    doc_type=args.get("doc_type"),
                )
                if doc is None:
                    content = (
                        f"No document '{requested}' available. Use a filename "
                        "from a semantic_search citation."
                    )
                else:
                    content = read_excerpt(
                        doc[1],
                        doc[0],
                        page_start=_int_arg(args, "page_start"),
                        page_end=_int_arg(args, "page_end"),
                        para_start=_int_arg(args, "para_start"),
                        para_end=_int_arg(args, "para_end"),
                    )
                    covered = _chunks_in_excerpt(arbitrator_id, doc[0], content)
                    if covered:
                        for meta in covered:
                            retrieved[meta.chunk_id] = chunk_to_hit(meta)
                        content += "\n\nChunks in this excerpt (cite by chunk_id):\n" + "\n".join(
                            f"- chunk_id={m.chunk_id} {m.citation}" for m in covered
                        )
                tool_results.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": content}
                )
            else:
                tool_results.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": "Unknown tool."}
                )

        if submitted is not None:
            return submitted

        messages.extend(tool_results)

    return _SubagentFindings(
        summary="Subagent exceeded turn budget without submitting findings.",
    )


# ---------------------------------------------------------------------------
# Document analysis subagent
# ---------------------------------------------------------------------------

async def _run_doc_subagent(
    client: AsyncOpenAI,
    arbitrator_id: str,
    arbitrator_name: str,
    column_name: str,
    column_description: str,
    output_type: str,
    research_goal: str,
    retrieved: dict[str, dict],
) -> _SubagentFindings:
    system = (
        "You are a document analysis specialist. Find information about the arbitrator "
        "from their indexed document corpus. Report only what the documents support."
    )
    user = (
        f"Research goal: {research_goal}\n"
        f"Arbitrator: {arbitrator_name}\n"
        f"Column: {column_name} ({output_type}) - {column_description}\n\n"
        "Use semantic_search to find relevant passages across the corpus; try "
        "several phrasings (names, case names, legal terms) if the first query "
        "misses. If a passage looks promising and you want more context, use "
        "read_document with its filename and a page or paragraph range around the "
        "citation. Then call submit_findings with a summary and, as evidence, the "
        "chunk_id of each passage supporting a finding plus a short quote "
        f"(max {QUOTE_MAX_CHARS} chars) copied verbatim from that passage."
    )
    return await _run_subagent(
        client, system, user, arbitrator_id,
        tools=_DOC_SUBAGENT_TOOLS, retrieved=retrieved,
    )


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------

def _format_evidence(findings: _SubagentFindings, retrieved: dict[str, dict]) -> str:
    """Render the subagent's evidence with server-side citation strings."""
    lines: list[str] = []
    for ev in findings.evidence:
        hit = retrieved.get(ev.chunk_id)
        if hit is None:
            continue
        line = f"- chunk_id={ev.chunk_id} {hit.get('citation') or hit['filename']}"
        if ev.quote:
            line += f'\n  "{ev.quote}"'
        lines.append(line)
    return "\n".join(lines) or "(no citable evidence)"


async def _run_synthesis(
    client: AsyncOpenAI,
    doc_findings: _SubagentFindings,
    retrieved: dict[str, dict],
    arbitrator_name: str,
    column_name: str,
    column_description: str,
    output_type: str,
) -> dict:
    response = await client.chat.completions.create(
        model=settings.agent_model,
        # Chat Completions only allows function tools on this model with reasoning off.
        reasoning_effort="none",
        messages=[
            {
                "role": "system",
                "content": (
                    "You synthesize research findings into a final answer for a "
                    "comparison table cell. Every factual claim must be backed by a "
                    "citation to one of the listed evidence chunks."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Arbitrator: {arbitrator_name}\n"
                    f"Column: {column_name} ({output_type}) - {column_description}\n\n"
                    f"Document findings: {doc_findings.summary}\n\n"
                    f"Evidence:\n{_format_evidence(doc_findings, retrieved)}\n\n"
                    "Call submit_answer with the final answer. For citations, use "
                    "chunk_ids from the evidence list only, each with a short quote "
                    f"(max {QUOTE_MAX_CHARS} chars) copied verbatim from the evidence. "
                    "If the documents do not answer the question, say so with low "
                    "confidence and no citations."
                ),
            },
        ],
        tools=[_SUBMIT_ANSWER_TOOL],
        tool_choice={"type": "function", "function": {"name": "submit_answer"}},
    )
    tool_calls = response.choices[0].message.tool_calls or []
    if not tool_calls:
        raise RuntimeError("Synthesis model did not call submit_answer.")
    payload = _AnswerPayload.model_validate(json.loads(tool_calls[0].function.arguments))
    return {
        "answer": payload.answer,
        "confidence": payload.confidence,
        "reasoning": payload.reasoning,
        "citations": _resolve_citations(payload.citations, retrieved),
    }


# ---------------------------------------------------------------------------
# Coordinator
# ---------------------------------------------------------------------------

async def _run_agent(
    arbitrator_id: str,
    row_name: str,
    column_name: str,
    column_description: str,
    output_type: str,
    research_goal: str,
) -> dict:
    client = llm.client()
    retrieved: dict[str, dict] = {}

    doc_findings = await _run_doc_subagent(
        client,
        arbitrator_id=arbitrator_id,
        arbitrator_name=row_name,
        column_name=column_name,
        column_description=column_description,
        output_type=output_type,
        research_goal=research_goal,
        retrieved=retrieved,
    )

    return await _run_synthesis(
        client,
        doc_findings=doc_findings,
        retrieved=retrieved,
        arbitrator_name=row_name,
        column_name=column_name,
        column_description=column_description,
        output_type=output_type,
    )


# ---------------------------------------------------------------------------
# Public entry-point - called once per delivery of a cells.fill task
# ---------------------------------------------------------------------------

async def fill_cell(cell_id: str) -> None:
    """Claim the cell, run the agent and record the outcome.

    A delivery that finds the cell already claimed, finished or failed is a
    no-op. Transient LLM errors are retried inside the gateway; anything that
    still escapes fails the cell with a short error message.
    """
    claim = await cells.claim(cell_id, cells.worker_id())
    if claim is None:
        return

    token = llm.current_cell.set(cell_id)
    try:
        result = await _run_agent(
            arbitrator_id=claim.arbitrator_id,
            row_name=claim.row_name,
            column_name=claim.column_name,
            column_description=claim.column_description,
            output_type=claim.output_type,
            research_goal=claim.research_goal,
        )
    except Exception as exc:
        _log.error("Cell %s failed: %r", cell_id, exc)
        await cells.fail(claim, cells.describe_error(exc))
        return
    finally:
        llm.current_cell.reset(token)

    await cells.complete(claim, result)
