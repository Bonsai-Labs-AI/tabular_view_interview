"""Structure-aware chunking with citation metadata.

Documents are Markdown, optionally with a small front-matter header and
`<!-- page N -->` markers (see data/documents). Chunking happens in two
stages:

1. `parse_document` reads the front matter, strips running headers and
   footers, and turns the body into typed `Block`s (heading,
   numbered_para, para, list, table, footnote_def, speaker_turn). Every
   block knows its page range, section path and paragraph number, and
   carries the text of any footnotes it references.
2. `chunk_blocks` packs blocks into token-budgeted `Chunk`s. Numbered
   paragraphs are atomic (only a paragraph that alone exceeds the hard
   max is split, at sentence boundaries), chunks never straddle an H1/H2
   section, and a short trailing block is carried over as overlap.

Each chunk can render a citation such as
`award.md · II. APPLICABLE LAW > B. Interest · p. 12–13 · ¶¶ 45–47`.
Legacy documents (no front matter, no page markers) still work: their
metadata comes from the filename and their pages are None.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import PurePath
from typing import Iterable, Optional, Union

import tiktoken

# Bump CHUNKER_VERSION whenever chunk boundaries or chunk text change, so
# that `app.rag.build` knows existing indexes are stale.
CHUNKER_VERSION = "2.0"
TOKENIZER = "cl100k_base"
TARGET_TOKENS = 350
MAX_TOKENS = 600
OVERLAP_MAX_TOKENS = 80

HEADING = "heading"
NUMBERED_PARA = "numbered_para"
PARA = "para"
LIST = "list"
TABLE = "table"
FOOTNOTE_DEF = "footnote_def"
SPEAKER_TURN = "speaker_turn"

ParaNum = Union[int, str]

_FRONT_MATTER_KEY = re.compile(r"^([A-Za-z_][\w-]*)\s*:\s*(.*)$")
_PAGE_MARKER = re.compile(r"^\s*<!--\s*page\s+(\d+)\s*-->\s*$", re.IGNORECASE)
_HTML_COMMENT = re.compile(r"^<!--.*-->$")
_HORIZONTAL_RULE = re.compile(r"^(?:-{3,}|\*{3,}|_{3,})$")
_PAGE_FOOTER = re.compile(r"\bpage\s+\d+(?:\s+of\s+\d+)?$", re.IGNORECASE)
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_FOOTNOTE_DEF = re.compile(r"^\[\^([^\]\s]+)\]:\s*")
_FOOTNOTE_REF = re.compile(r"\[\^([^\]\s]+)\](?!:)")
# "45. Text" or sub-numbered "45.1 Text" / "45.1. Text".
_NUMBERED = re.compile(r"^(?:(\d{1,4}(?:\.\d{1,3})+)\.?|(\d{1,4})\.)\s+\S")
_LIST_ITEM = re.compile(r"^(?:[-*+•]|\([A-Za-z0-9]{1,5}\)|[A-Za-z0-9]{1,4}\)|[a-z]\.)\s+")
_SPEAKER = re.compile(r"^\*\*([^*\n]{1,80}?)\s*:\s*\*\*|^\*\*([^*\n]{1,80}?)\*\*\s*:")
_STAGE_DIRECTION = re.compile(r"^[(\[].*[)\]]$")
_SENTENCE_BREAK = re.compile(
    r"(?<!\bNo\.)(?<!\bArt\.)(?<!\bpara\.)(?<!\bpp\.)(?<!\bp\.)(?<!\bv\.)"
    r"(?<!\bMr\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\be\.g\.)(?<!\bi\.e\.)"
    r"(?<=[.!?;])\s+(?=[\"'“‘(\[]?[A-Z0-9])"
)
_MAX_BOILERPLATE_CHARS = 200  # running headers/footers are short lines


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DocumentMeta:
    doc_id: str
    title: str
    doc_type: str
    date: Optional[str] = None
    source: Optional[str] = None


@dataclass
class Block:
    kind: str
    text: str
    page_start: Optional[int]
    page_end: Optional[int]
    section_path: tuple[str, ...]
    para: Optional[ParaNum] = None
    level: int = 0                     # headings only
    is_title: bool = False             # the document's lone H1
    speaker: Optional[str] = None      # speaker turns only
    footnote_id: Optional[str] = None  # footnote definitions only
    attached: bool = False             # footnote def already appended to a block
    footnotes: list[str] = field(default_factory=list)


@dataclass
class ParsedDocument:
    meta: DocumentMeta
    blocks: list[Block]

    @property
    def num_pages(self) -> Optional[int]:
        pages = [b.page_end for b in self.blocks if b.page_end is not None]
        return max(pages) if pages else None


@dataclass
class Chunk:
    text: str
    section_path: list[str]
    page_start: Optional[int]
    page_end: Optional[int]
    paragraphs: list[ParaNum]
    speakers: list[str] = field(default_factory=list)
    token_count: int = 0

    def citation(self, filename: Optional[str] = None) -> str:
        return format_citation(
            filename, self.section_path, self.page_start, self.page_end,
            self.paragraphs, self.speakers,
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_document(text: str, filename: Optional[str] = None) -> ParsedDocument:
    """Parse front matter + body into document metadata and typed blocks."""
    text = text.replace("\r\n", "\n").lstrip("﻿")
    front, body = _split_front_matter(text)
    pages = _split_pages(body)
    if pages[0][0] is not None:
        pages = _strip_boilerplate(pages)

    meta = _document_meta(front, pages, filename)
    transcript = "transcript" in meta.doc_type
    raw = [
        (page_no, block)
        for page_no, lines in pages
        for block in _raw_blocks(lines, transcript=transcript)
    ]
    blocks = _classify_blocks(raw, transcript=transcript)
    _attach_footnotes(blocks)
    return ParsedDocument(meta=meta, blocks=blocks)


def chunk_document(
    text: str,
    *,
    filename: Optional[str] = None,
    target_tokens: int = TARGET_TOKENS,
    max_tokens: int = MAX_TOKENS,
    overlap_max_tokens: int = OVERLAP_MAX_TOKENS,
) -> list[Chunk]:
    return chunk_blocks(
        parse_document(text, filename).blocks,
        target_tokens=target_tokens,
        max_tokens=max_tokens,
        overlap_max_tokens=overlap_max_tokens,
    )


def chunk_blocks(
    blocks: list[Block],
    *,
    target_tokens: int = TARGET_TOKENS,
    max_tokens: int = MAX_TOKENS,
    overlap_max_tokens: int = OVERLAP_MAX_TOKENS,
) -> list[Chunk]:
    """Greedily pack blocks into chunks of roughly `target_tokens`."""
    units: list[tuple[Block, int]] = []
    for b in blocks:
        if b.kind == FOOTNOTE_DEF and b.attached:
            continue
        n = _block_tokens(b)
        if n > max_tokens:
            units.extend(_split_oversized(b, target_tokens))
        else:
            units.append((b, n))

    chunks: list[Chunk] = []
    current: list[tuple[Block, int]] = []
    current_tokens = 0
    for b, n in units:
        if _starts_top_section(b):
            _emit(chunks, current)
            current = []
        elif current and (
            current_tokens + n > max_tokens
            or (current_tokens + n > target_tokens and current_tokens >= target_tokens // 2)
        ):
            # Headings stick to the content they introduce.
            carry: list[tuple[Block, int]] = []
            while current and current[-1][0].kind == HEADING:
                carry.insert(0, current.pop())
            if current:
                _emit(chunks, current)
                last, last_n = current[-1]
                if (
                    not carry
                    and last_n <= overlap_max_tokens
                    and last.section_path == b.section_path
                    and last_n + n <= max_tokens
                ):
                    carry = [current[-1]]
            current = carry
        current.append((b, n))
        current_tokens = sum(t for _, t in current)
    _emit(chunks, current)
    return chunks


def build_embed_text(meta: DocumentMeta, chunk: Chunk) -> str:
    """Contextual header + chunk text. Used for embeddings and BM25 only."""
    label = ", ".join(x for x in (meta.doc_type, meta.date) if x)
    header = f"{meta.title} ({label})"
    if chunk.section_path:
        header += "\nSection: " + " > ".join(chunk.section_path)
    return f"{header}\n\n{chunk.text}"


def format_citation(
    filename: Optional[str],
    section_path: Iterable[str],
    page_start: Optional[int],
    page_end: Optional[int],
    paragraphs: Iterable[ParaNum],
    speakers: Iterable[str] = (),
) -> str:
    parts: list[str] = []
    if filename:
        parts.append(filename)
    section_path = list(section_path)
    if section_path:
        parts.append(" > ".join(section_path))
    if page_start is not None:
        if page_end is None or page_end == page_start:
            parts.append(f"p. {page_start}")
        else:
            parts.append(f"p. {page_start}–{page_end}")
    paragraphs = list(paragraphs)
    if paragraphs:
        parts.append(_format_paragraphs(paragraphs))
    speakers = list(speakers)
    if speakers:
        parts.append(", ".join(speakers))
    return " · ".join(parts)


def count_tokens(text: str) -> int:
    return len(_encoding().encode(text, disallowed_special=()))


def para_key(para: ParaNum) -> int:
    """Leading integer of a paragraph number (45 for 45 and for "45.1")."""
    return para if isinstance(para, int) else int(str(para).split(".", 1)[0])


# ---------------------------------------------------------------------------
# Front matter, pages, boilerplate
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(TOKENIZER)


def _split_front_matter(text: str) -> tuple[dict[str, str], str]:
    lines = text.split("\n")
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    if start >= len(lines) or lines[start].strip() != "---":
        return {}, text
    for end in range(start + 1, min(len(lines), start + 50)):
        if lines[end].strip() != "---":
            continue
        meta: dict[str, str] = {}
        for raw in lines[start + 1 : end]:
            if not raw.strip():
                continue
            m = _FRONT_MATTER_KEY.match(raw.strip())
            if m is None:
                return {}, text  # a horizontal rule, not front matter
            meta[m.group(1).lower()] = m.group(2).strip().strip("\"'")
        return meta, "\n".join(lines[end + 1 :])
    return {}, text


def _split_pages(body: str) -> list[tuple[Optional[int], list[str]]]:
    """Split on page markers. Unpaged documents yield one (None, lines) page."""
    pages: list[tuple[Optional[int], list[str]]] = []
    page_no: Optional[int] = None
    lines: list[str] = []
    for line in body.split("\n"):
        m = _PAGE_MARKER.match(line)
        if m is None:
            lines.append(line)
            continue
        if page_no is not None or any(l.strip() for l in lines):
            pages.append((page_no, lines))
        page_no, lines = int(m.group(1)), []
    pages.append((page_no, lines))
    # Content before the first marker belongs to the first page.
    if len(pages) > 1 and pages[0][0] is None:
        pages[0] = (pages[1][0], pages[0][1])
    return pages


def _normalise_line(line: str) -> str:
    return re.sub(r"\d+", "#", " ".join(line.split()).lower())


def _edge_indexes(lines: list[str]) -> list[int]:
    """Indexes of the first and last non-empty lines: the header/footer slots."""
    non_empty = [i for i, l in enumerate(lines) if l.strip()]
    if not non_empty:
        return []
    return [
        i for i in sorted({non_empty[0], non_empty[-1]})
        if len(lines[i].strip()) <= _MAX_BOILERPLATE_CHARS
    ]


def _unstyled(line: str) -> str:
    return line.strip().strip("*_ ")


def _footer_stem(line: str) -> str:
    """"*ICC Case 1 — Award — Page 3 of 9*" -> normalised "icc case # — award"."""
    return _normalise_line(_PAGE_FOOTER.sub("", _unstyled(line)).rstrip(" —–-|·,:"))


def _strip_boilerplate(
    pages: list[tuple[Optional[int], list[str]]],
) -> list[tuple[Optional[int], list[str]]]:
    """Drop running headers/footers from the top and bottom of each page.

    A header/footer line is one that (after normalising digits) recurs at
    the page edges of >= 50% of pages (min 3), looks like "Page N of M",
    or repeats a page footer minus its page number (which catches running
    headers in documents too short for the frequency rule).
    """
    counts: Counter[str] = Counter()
    footer_stems: set[str] = set()
    for _, lines in pages:
        edges = _edge_indexes(lines)
        counts.update({_normalise_line(lines[i]) for i in edges})
        footer_stems.update(
            _footer_stem(lines[i]) for i in edges if _PAGE_FOOTER.search(_unstyled(lines[i]))
        )
    footer_stems.discard("")
    threshold = max(3, math.ceil(len(pages) / 2))
    repeated = {line for line, c in counts.items() if c >= threshold}

    out: list[tuple[Optional[int], list[str]]] = []
    for page_no, lines in pages:
        drop = {
            i for i in _edge_indexes(lines)
            if _normalise_line(lines[i]) in repeated
            or _PAGE_FOOTER.search(_unstyled(lines[i]))
            or _normalise_line(_unstyled(lines[i])) in footer_stems
        }
        out.append((page_no, [l for i, l in enumerate(lines) if i not in drop]))
    return out


def _document_meta(
    front: dict[str, str],
    pages: list[tuple[Optional[int], list[str]]],
    filename: Optional[str],
) -> DocumentMeta:
    stem = PurePath(filename).stem if filename else ""
    title = front.get("title") or _first_heading(pages) or stem or "Untitled"
    return DocumentMeta(
        doc_id=front.get("doc_id") or stem or title,
        title=title,
        doc_type=front.get("doc_type") or stem or "other",
        date=front.get("date") or None,
        source=front.get("source") or None,
    )


def _first_heading(pages: list[tuple[Optional[int], list[str]]]) -> Optional[str]:
    for _, lines in pages:
        for line in lines:
            m = _HEADING.match(line.strip())
            if m:
                return _clean_inline(m.group(2))
    return None


def _clean_inline(text: str) -> str:
    return re.sub(r"(\*\*|\*)(.+?)\1", r"\2", text).strip()


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------

def _raw_blocks(lines: list[str], *, transcript: bool) -> list[str]:
    """Group a page's lines into blank-line-separated blocks.

    Headings, footnote definitions and (in transcripts) speaker labels
    always start a new block even without a blank line before them.
    """
    blocks: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            blocks.append("\n".join(current).strip())
            current.clear()

    for line in lines:
        s = line.strip()
        if not s or _HTML_COMMENT.match(s) or _HORIZONTAL_RULE.match(s):
            flush()
            continue
        if _HEADING.match(s):
            flush()
            blocks.append(s)
            continue
        if _FOOTNOTE_DEF.match(s) or (transcript and _SPEAKER.match(s)):
            flush()
        current.append(line.rstrip())
    flush()
    return blocks


def _classify_blocks(
    raw: list[tuple[Optional[int], str]],
    *,
    transcript: bool,
) -> list[Block]:
    """Type each raw block, track the section path and merge continuations."""
    lone_h1 = sum(1 for _, t in raw if _heading_level(t) == 1) == 1
    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []
    prev: Optional[Block] = None       # last non-footnote block
    last_para: Optional[int] = None
    inline_list: Optional[int] = None  # "1. 2. 3." list inside a numbered para

    for page, text in raw:
        first = text.split("\n", 1)[0]
        path = tuple(t for _, t in stack)

        hm = _HEADING.match(first)
        if hm:
            level = len(hm.group(1))
            title = _clean_inline(hm.group(2))
            is_title = level == 1 and lone_h1
            if not is_title:
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
            prev = Block(HEADING, text, page, page, tuple(t for _, t in stack),
                         level=level, is_title=is_title)
            blocks.append(prev)
            continue

        fm = _FOOTNOTE_DEF.match(first)
        if fm:
            blocks.append(Block(FOOTNOTE_DEF, text, page, page, path, footnote_id=fm.group(1)))
            continue

        if transcript:
            sm = _SPEAKER.match(first)
            if sm:
                speaker = (sm.group(1) or sm.group(2)).strip()
                prev = Block(SPEAKER_TURN, text, page, page, path, speaker=speaker)
                blocks.append(prev)
                continue
            if prev is not None and prev.kind == SPEAKER_TURN and not _STAGE_DIRECTION.match(text):
                _merge_into(prev, text, page)
                continue

        nm = _NUMBERED.match(first)
        if nm:
            para: ParaNum = nm.group(1) or int(nm.group(2))
            key = para_key(para)
            if prev is not None and prev.kind == NUMBERED_PARA and last_para is not None:
                # A numbering restart right after a numbered paragraph is an
                # ordered list inside that paragraph, not new paragraphs.
                if (key == 1 and last_para > 1) or (inline_list is not None and key == inline_list + 1):
                    inline_list = key
                    _merge_into(prev, text, page)
                    continue
            inline_list = None
            last_para = key
            prev = Block(NUMBERED_PARA, text, page, page, path, para=para)
            blocks.append(prev)
            continue

        if first.startswith("|"):
            kind = TABLE
        elif _LIST_ITEM.match(first) or first.startswith(">"):
            kind = LIST
            if prev is not None and prev.kind in (NUMBERED_PARA, PARA, LIST, SPEAKER_TURN):
                _merge_into(prev, text, page)
                continue
        else:
            kind = PARA
        prev = Block(kind, text, page, page, path)
        blocks.append(prev)
    return blocks


def _heading_level(text: str) -> int:
    m = _HEADING.match(text)
    return len(m.group(1)) if m else 0


def _merge_into(prev: Block, text: str, page: Optional[int]) -> None:
    prev.text += "\n\n" + text
    if page is not None:
        prev.page_end = max(prev.page_end or page, page)


def _attach_footnotes(blocks: list[Block]) -> None:
    """Append each referenced footnote's text to the block that cites it.

    Footnote numbering may restart per page, so a definition on the same
    page as the reference wins; otherwise fall back to any definition with
    that id.
    """
    by_page: dict[tuple[Optional[int], str], Block] = {}
    by_id: dict[str, Block] = {}
    for b in blocks:
        if b.kind == FOOTNOTE_DEF and b.footnote_id is not None:
            by_page[(b.page_start, b.footnote_id)] = b
            by_id.setdefault(b.footnote_id, b)
    if not by_id:
        return
    for b in blocks:
        if b.kind == FOOTNOTE_DEF:
            continue
        for ref in dict.fromkeys(_FOOTNOTE_REF.findall(b.text)):
            fn = by_page.get((b.page_start, ref)) or by_page.get((b.page_end, ref)) or by_id.get(ref)
            if fn is not None:
                b.footnotes.append(fn.text)
                fn.attached = True


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------

def _block_tokens(b: Block) -> int:
    return count_tokens(b.text) + sum(count_tokens(f) for f in b.footnotes)


def _starts_top_section(b: Block) -> bool:
    return b.kind == HEADING and b.level <= 2 and not b.is_title


def _emit(chunks: list[Chunk], current: list[tuple[Block, int]]) -> None:
    if not current:
        return
    blocks = [b for b, _ in current]
    text = "\n\n".join(b.text for b in blocks)
    footnotes = list(dict.fromkeys(f for b in blocks for f in b.footnotes))
    if footnotes:
        text += "\n\n" + "\n".join(footnotes)
    pages = [p for b in blocks for p in (b.page_start, b.page_end) if p is not None]
    # Section = deepest section shared by the content; the headings that
    # introduce it (e.g. a leading "## V." before "### B.") don't count.
    content = [b for b in blocks if b.kind != HEADING] or blocks
    chunks.append(Chunk(
        text=text,
        section_path=list(_common_prefix([b.section_path for b in content])),
        page_start=min(pages) if pages else None,
        page_end=max(pages) if pages else None,
        paragraphs=list(dict.fromkeys(b.para for b in blocks if b.para is not None)),
        speakers=list(dict.fromkeys(b.speaker for b in blocks if b.speaker)),
        token_count=sum(n for _, n in current),
    ))


def _common_prefix(paths: list[tuple[str, ...]]) -> tuple[str, ...]:
    prefix = paths[0]
    for p in paths[1:]:
        i = 0
        while i < min(len(prefix), len(p)) and prefix[i] == p[i]:
            i += 1
        prefix = prefix[:i]
    return prefix


def _split_oversized(b: Block, target_tokens: int) -> list[tuple[Block, int]]:
    """Split one over-long block into ~target-sized pieces.

    Lines (list items, table rows, transcript lines) are the first split
    unit, then sentences, then raw token windows. Every piece keeps the
    block's para number, page range and section path; footnotes follow
    the piece that references them.
    """
    lines = b.text.split("\n")
    header: list[str] = []
    if b.kind == TABLE and len(lines) > 2:
        header, lines = lines[:2], lines[2:]

    units: list[tuple[str, str]] = []  # (text, separator before it)
    for line in lines:
        sep = "\n"
        for sentence in _split_long(line, target_tokens):
            units.append((sentence, sep))
            sep = " "

    pieces: list[str] = []
    current, current_tokens = "", 0
    for text, sep in units:
        n = count_tokens(text)
        if current and current_tokens + n > target_tokens:
            pieces.append(current)
            current, current_tokens = "", 0
        current = f"{current}{sep}{text}" if current else text
        current_tokens += n
    if current:
        pieces.append(current)

    out: list[tuple[Block, int]] = []
    for i, piece in enumerate(pieces):
        piece = piece.strip("\n")
        if i > 0 and header:
            piece = "\n".join(header + [piece])
        if i > 0 and b.speaker:
            piece = f"**{b.speaker} (cont.):** {piece}"
        part = replace(b, text=piece, footnotes=[
            f for f in b.footnotes
            if f"[^{_FOOTNOTE_DEF.match(f).group(1)}]" in piece
        ])
        out.append((part, _block_tokens(part)))
    return out


def _split_long(line: str, target_tokens: int) -> list[str]:
    if count_tokens(line) <= target_tokens:
        return [line]
    out: list[str] = []
    enc = _encoding()
    for sentence in _SENTENCE_BREAK.split(line):
        tokens = enc.encode(sentence, disallowed_special=())
        if len(tokens) <= target_tokens:
            out.append(sentence)
        else:
            out.extend(
                enc.decode(tokens[i : i + target_tokens])
                for i in range(0, len(tokens), target_tokens)
            )
    return out


def _format_paragraphs(paragraphs: list[ParaNum]) -> str:
    """[45, 46, 47, 52] -> "¶¶ 45–47, 52"; [45] -> "¶ 45"."""
    labels: list[str] = []
    run: Optional[list[int]] = None

    def close_run() -> None:
        if run:
            labels.append(str(run[0]) if run[0] == run[1] else f"{run[0]}–{run[1]}")

    for p in paragraphs:
        if isinstance(p, int) and run is not None and p == run[1] + 1:
            run[1] = p
            continue
        close_run()
        if isinstance(p, int):
            run = [p, p]
        else:
            run = None
            labels.append(str(p))
    close_run()
    mark = "¶" if len(paragraphs) == 1 else "¶¶"
    return f"{mark} {', '.join(labels)}"
