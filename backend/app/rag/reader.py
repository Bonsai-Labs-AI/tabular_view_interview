"""Bounded document excerpts for the doc subagent's read_document tool.

Long awards and transcripts (30k+ words) do not fit in a tool result, so
the reader selects a page or paragraph range, renders it with page
markers and running headers/footers stripped, and truncates at a token
budget with a note telling the model how to continue.
"""
from __future__ import annotations

from typing import Optional

from .chunker import FOOTNOTE_DEF, Block, ParsedDocument, count_tokens, para_key, parse_document

READ_MAX_TOKENS = 6000


def read_excerpt(
    content: str,
    filename: str,
    *,
    page_start: Optional[int] = None,
    page_end: Optional[int] = None,
    para_start: Optional[int] = None,
    para_end: Optional[int] = None,
    max_tokens: int = READ_MAX_TOKENS,
) -> str:
    parsed = parse_document(content, filename)
    selected = _select(parsed, page_start, page_end, para_start, para_end)
    header = _header(parsed, filename)
    if not selected:
        return f"{header}\n\nNo content in the requested range."

    out: list[str] = [header]
    used = count_tokens(header)
    current_page: Optional[int] = None
    for i, block in enumerate(selected):
        page_label = ""
        if block.page_start is not None and block.page_start != current_page:
            current_page = block.page_start
            page_label = f"[Page {current_page}]\n"
        piece = page_label + block.text
        n = count_tokens(piece)
        if used + n > max_tokens and i > 0:
            out.append(_truncation_note(filename, block, page_end, para_end))
            break
        out.append(piece)
        used += n
    return "\n\n".join(out)


def _select(
    parsed: ParsedDocument,
    page_start: Optional[int],
    page_end: Optional[int],
    para_start: Optional[int],
    para_end: Optional[int],
) -> list[Block]:
    blocks = parsed.blocks
    if para_start is not None or para_end is not None:
        lo = para_start if para_start is not None else 0
        hi = para_end if para_end is not None else float("inf")
        hits = [i for i, b in enumerate(blocks) if b.para is not None and lo <= para_key(b.para) <= hi]
        if not hits:
            return []
        last = len(blocks)
        if para_end is not None:
            last = hits[-1] + 1
            # Keep the footnote definitions that close the last selected page.
            while last < len(blocks) and blocks[last].kind == FOOTNOTE_DEF:
                last += 1
        blocks = blocks[hits[0] : last]
    if (page_start is not None or page_end is not None) and parsed.num_pages is not None:
        lo = page_start if page_start is not None else 1
        hi = page_end if page_end is not None else parsed.num_pages
        blocks = [
            b for b in blocks
            if b.page_start is not None and b.page_start <= hi and (b.page_end or b.page_start) >= lo
        ]
    return blocks


def _header(parsed: ParsedDocument, filename: str) -> str:
    meta = parsed.meta
    label = ", ".join(x for x in (meta.doc_type, meta.date) if x)
    header = f"# {meta.title} — {filename} ({label})"
    if parsed.num_pages is not None:
        header += f" — {parsed.num_pages} pages"
    return header


def _truncation_note(
    filename: str,
    next_block: Block,
    page_end: Optional[int],
    para_end: Optional[int],
) -> str:
    # Resume by paragraph when possible: it always moves forward, even
    # inside a single very dense page.
    if next_block.para is not None:
        resume = [f"para_start={para_key(next_block.para)}"]
        if para_end is not None:
            resume.append(f"para_end={para_end}")
    elif next_block.page_start is not None:
        resume = [f"page_start={next_block.page_start}"]
    else:
        return (
            "[Truncated: output limit reached. Use semantic_search to locate "
            "the specific passage you need in this document.]"
        )
    if page_end is not None:
        resume.append(f"page_end={page_end}")
    return (
        "[Truncated: output limit reached. To continue, call read_document "
        f'with filename="{filename}", {", ".join(resume)}.]'
    )
