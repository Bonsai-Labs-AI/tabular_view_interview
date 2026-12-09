"""Tests for app.rag.chunker (structure-aware chunking + citations)."""
from __future__ import annotations

import time

from app.rag.chunker import (
    FOOTNOTE_DEF,
    HEADING,
    LIST,
    NUMBERED_PARA,
    SPEAKER_TURN,
    TABLE,
    Chunk,
    DocumentMeta,
    build_embed_text,
    chunk_document,
    count_tokens,
    format_citation,
    parse_document,
)


def _sentence(i: int) -> str:
    return (
        f"Sentence {i} explains that the Tribunal considered the parties' "
        "submissions on interest and costs in some detail."
    )


def _para(n: int, sentences: int = 3, extra: str = "") -> str:
    body = " ".join(_sentence(i) for i in range(sentences))
    return f"{n}. {body}{extra}"


def _paged(pages: list[str], *, title: str = "Final Award", doc_type: str = "award") -> str:
    """Assemble a contract-format document with running headers/footers."""
    out = [
        "---",
        "doc_id: arb_1-award-icc-25118",
        f"title: {title}",
        f"doc_type: {doc_type}",
        "date: 2021-11-14",
        "---",
        "",
    ]
    total = len(pages)
    for i, body in enumerate(pages, start=1):
        out.append(f"<!-- page {i} -->")
        if i > 1:
            out += ["*ICC Case No. 25118/MHM — Final Award*", ""]
        out += [body, "", f"*ICC Case No. 25118/MHM — Final Award — Page {i} of {total}*", ""]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Front matter + legacy fallback
# ---------------------------------------------------------------------------


def test_front_matter_is_parsed_and_not_chunked():
    doc = parse_document(_paged(["# FINAL AWARD", "1. Text."]), "award_icc_25118.md")
    assert doc.meta == DocumentMeta(
        doc_id="arb_1-award-icc-25118",
        title="Final Award",
        doc_type="award",
        date="2021-11-14",
    )
    assert all("doc_id" not in b.text for b in doc.blocks)


def test_front_matter_values_may_be_quoted():
    text = '---\ndoc_id: x\ntitle: "Quoted: Title"\ndoc_type: news\n---\n\nBody.'
    meta = parse_document(text, "n.md").meta
    assert meta.title == "Quoted: Title"
    assert meta.date is None


def test_legacy_document_falls_back_to_filename_and_first_heading():
    text = "# Curriculum Vitae\n\n## Education\n\n- Yale Law School, J.D."
    doc = parse_document(text, "cv.md")
    assert doc.meta.doc_type == "cv"
    assert doc.meta.doc_id == "cv"
    assert doc.meta.title == "Curriculum Vitae"
    assert doc.num_pages is None

    chunks = chunk_document(text, filename="cv.md")
    assert chunks and all(c.page_start is None and c.page_end is None for c in chunks)


def test_legacy_document_without_heading_uses_filename_as_title():
    assert parse_document("Just text.", "news_article.md").meta.title == "news_article"


def test_leading_horizontal_rule_is_not_front_matter():
    text = "---\n\nSome text that is not front matter.\n\n---\n\nMore."
    doc = parse_document(text, "x.md")
    assert doc.meta.doc_type == "x"
    assert "Some text" in chunk_document(text, filename="x.md")[0].text


def test_empty_text_returns_no_chunks():
    assert chunk_document("") == []
    assert chunk_document("\n\n\n") == []


# ---------------------------------------------------------------------------
# Pages + boilerplate
# ---------------------------------------------------------------------------


def test_pages_are_tracked_across_markers():
    text = _paged(["# FINAL AWARD", _para(1), _para(2), _para(3)])
    doc = parse_document(text, "a.md")
    pages = {b.para: b.page_start for b in doc.blocks if b.kind == NUMBERED_PARA}
    assert pages == {1: 2, 2: 3, 3: 4}
    assert doc.num_pages == 4


def test_running_headers_and_footers_are_stripped():
    text = _paged(["# FINAL AWARD"] + [_para(i) for i in range(1, 6)])
    chunks = chunk_document(text, filename="a.md")
    joined = "\n".join(c.text for c in chunks)
    assert "ICC Case No. 25118/MHM — Final Award" not in joined
    assert "Page 3 of" not in joined
    assert "Sentence 0" in joined


def test_page_footer_regex_applies_even_to_short_documents():
    text = "<!-- page 1 -->\n1. Only paragraph.\n\nPage 1 of 1\n"
    chunks = chunk_document(text, filename="po.md")
    assert chunks[0].text == "1. Only paragraph."
    assert chunks[0].page_start == chunks[0].page_end == 1


def test_body_lines_repeated_mid_page_are_kept():
    # "Held." appears on every page, but never at a page edge.
    pages = [f"{i}. First.\n\nHeld.\n\n{i}.1 Sub paragraph text." for i in range(1, 5)]
    pages = [f"## Section {i}\n\n{p}\n\nClosing remark {i}." for i, p in enumerate(pages)]
    joined = "\n".join(c.text for c in chunk_document(_paged(pages), filename="a.md"))
    assert joined.count("Held.") == 4


def test_chunk_spanning_pages_reports_page_range():
    text = _paged(["## I. INTRODUCTION\n\n" + _para(1, 1), _para(2, 1), _para(3, 1)])
    chunks = chunk_document(text, filename="a.md")
    assert len(chunks) == 1
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 3)
    assert chunks[0].paragraphs == [1, 2, 3]


# ---------------------------------------------------------------------------
# Numbered paragraphs
# ---------------------------------------------------------------------------


def test_numbered_paragraphs_are_atomic():
    text = "## I. FACTS\n\n" + "\n\n".join(_para(n, sentences=4) for n in range(1, 30))
    chunks = chunk_document(text, filename="a.md", target_tokens=200, max_tokens=400)
    assert len(chunks) > 3
    for c in chunks:
        for n in c.paragraphs:
            # The whole paragraph is in the chunk, not a fragment of it.
            assert _para(n, sentences=4) in c.text
        assert c.token_count <= 400


def test_oversized_paragraph_is_split_at_sentences_keeping_para_number():
    big = _para(45, sentences=60)
    text = "## II. INTEREST\n\n" + _para(44) + "\n\n" + big + "\n\n" + _para(46)
    chunks = chunk_document(text, filename="a.md", target_tokens=150, max_tokens=300)
    with_45 = [c for c in chunks if 45 in c.paragraphs]
    assert len(with_45) >= 3
    for c in with_45:
        assert c.token_count <= 300
        # Pieces end on sentence boundaries.
        assert c.text.rstrip().endswith(".")
    # Every sentence of the paragraph survives the split.
    joined = " ".join(c.text for c in with_45)
    for i in range(60):
        assert _sentence(i) in joined


def test_sub_numbered_paragraphs_are_recognised():
    text = "45. Main paragraph.\n\n45.1 First sub-paragraph.\n\n45.2. Second sub-paragraph."
    doc = parse_document(text, "a.md")
    assert [b.para for b in doc.blocks] == [45, "45.1", "45.2"]
    assert chunk_document(text, filename="a.md")[0].citation("a.md") == "a.md · ¶¶ 45, 45.1, 45.2"


def test_list_following_numbered_paragraph_belongs_to_it():
    text = (
        "12. The Tribunal orders that:\n\n"
        "(a) Respondent shall pay damages;\n\n"
        "(b) Respondent shall pay interest.\n\n"
        "13. Next paragraph."
    )
    doc = parse_document(text, "a.md")
    assert [b.kind for b in doc.blocks] == [NUMBERED_PARA, NUMBERED_PARA]
    assert "(b) Respondent shall pay interest." in doc.blocks[0].text
    assert doc.blocks[1].para == 13


def test_ordered_list_inside_numbered_paragraph_is_not_new_paragraphs():
    text = (
        "44. Earlier paragraph.\n\n"
        "45. The Claimant seeks:\n\n"
        "1. damages;\n\n"
        "2. interest.\n\n"
        "46. Later paragraph."
    )
    doc = parse_document(text, "a.md")
    assert [b.para for b in doc.blocks] == [44, 45, 46]
    assert "2. interest." in doc.blocks[1].text


def test_standalone_list_and_table_blocks():
    text = (
        "## Damages\n\n"
        "Intro paragraph.\n\n"
        "| Head | Amount |\n|---|---|\n| Lost profits | 10 |\n\n"
        "### Items\n\n"
        "- one\n- two"
    )
    kinds = [b.kind for b in parse_document(text, "a.md").blocks]
    assert kinds == [HEADING, "para", TABLE, HEADING, LIST]


def test_table_is_kept_whole():
    table = "| Year | Rate |\n|---|---|\n" + "\n".join(f"| {2000 + i} | {i}% |" for i in range(20))
    text = "## Interest\n\n" + _para(1) + "\n\n" + table + "\n\n" + _para(2)
    chunks = chunk_document(text, filename="a.md", target_tokens=120, max_tokens=600)
    assert sum(table in c.text for c in chunks) == 1


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def test_section_path_tracks_heading_hierarchy():
    text = (
        "# FINAL AWARD\n\n"
        "## I. INTRODUCTION\n\n1. Intro.\n\n"
        "## II. APPLICABLE LAW\n\n### A. Governing Law\n\n2. Law.\n\n"
        "### B. Interest\n\n#### 1. Rate\n\n3. Rate.\n\n"
        "### C. Costs\n\n4. Costs."
    )
    doc = parse_document(text, "a.md")
    paths = {b.para: b.section_path for b in doc.blocks if b.para is not None}
    # The lone H1 is the document title, not a section.
    assert paths[1] == ("I. INTRODUCTION",)
    assert paths[2] == ("II. APPLICABLE LAW", "A. Governing Law")
    assert paths[3] == ("II. APPLICABLE LAW", "B. Interest", "1. Rate")
    assert paths[4] == ("II. APPLICABLE LAW", "C. Costs")


def test_chunks_flush_at_h2_and_do_not_mix_top_level_sections():
    text = "## I. FACTS\n\n1. Short.\n\n## II. LAW\n\n2. Short.\n\n### A. Sub\n\n3. Short."
    chunks = chunk_document(text, filename="a.md")
    assert [c.paragraphs for c in chunks] == [[1], [2, 3]]
    assert chunks[0].section_path == ["I. FACTS"]
    # A chunk spanning subsections gets their common prefix.
    assert chunks[1].section_path == ["II. LAW"]


def test_multiple_h1_headings_are_sections():
    text = "# Part One\n\n1. A.\n\n# Part Two\n\n2. B."
    chunks = chunk_document(text, filename="a.md")
    assert [c.section_path for c in chunks] == [["Part One"], ["Part Two"]]


def test_heading_is_not_left_dangling_at_end_of_chunk():
    text = "## I. LAW\n\n" + _para(1, 6) + "\n\n### A. Interest\n\n" + _para(2, 6)
    chunks = chunk_document(text, filename="a.md", target_tokens=150, max_tokens=300)
    assert len(chunks) == 2
    assert chunks[1].text.startswith("### A. Interest")
    assert chunks[1].section_path == ["I. LAW", "A. Interest"]


def test_small_trailing_block_is_carried_as_overlap_within_section():
    text = "## I. LAW\n\n" + _para(1, 6) + "\n\n2. Short.\n\n" + _para(3, 6)
    chunks = chunk_document(text, filename="a.md", target_tokens=150, max_tokens=300)
    assert len(chunks) == 2
    assert chunks[0].paragraphs == [1, 2]
    assert chunks[1].paragraphs == [2, 3]


def test_no_overlap_carried_across_sections():
    text = "## I. LAW\n\n" + _para(1, 6) + "\n\n2. Short.\n\n## II. COSTS\n\n" + _para(3, 6)
    chunks = chunk_document(text, filename="a.md", target_tokens=150, max_tokens=300)
    assert [c.paragraphs for c in chunks] == [[1, 2], [3]]


# ---------------------------------------------------------------------------
# Footnotes
# ---------------------------------------------------------------------------


def test_footnotes_are_attached_to_the_referencing_chunk():
    text = _paged([
        "## I. INTEREST\n\n1. Compound interest is awarded[^1].\n\n[^1]: See Art. 1283 Civil Code.",
        "2. Simple interest on costs[^1].\n\n[^1]: Footnote numbering restarts per page.",
    ])
    doc = parse_document(text, "a.md")
    assert sum(b.kind == FOOTNOTE_DEF for b in doc.blocks) == 2
    chunks = chunk_document(text, filename="a.md")
    assert len(chunks) == 1
    text_out = chunks[0].text
    # Footnote text is appended after the body, not left inline as a block.
    assert text_out.index("2. Simple interest") < text_out.index("[^1]: See Art. 1283")
    assert "[^1]: Footnote numbering restarts per page." in text_out


def test_footnote_follows_split_piece_that_references_it():
    big = " ".join(_sentence(i) for i in range(40)) + " Final sentence with a ref[^7]."
    text = f"9. {big}\n\n[^7]: The footnote."
    chunks = chunk_document(text, filename="a.md", target_tokens=150, max_tokens=300)
    with_fn = [c for c in chunks if "[^7]: The footnote." in c.text]
    assert len(with_fn) == 1
    assert "Final sentence with a ref[^7]." in with_fn[0].text


def test_unreferenced_footnote_is_kept_as_content():
    chunks = chunk_document("1. Text.\n\n[^9]: Orphan note.", filename="a.md")
    assert "[^9]: Orphan note." in chunks[0].text


# ---------------------------------------------------------------------------
# Transcripts
# ---------------------------------------------------------------------------


def test_transcript_speaker_turns_keep_labels_and_pages():
    text = _paged(
        [
            "# Hearing Transcript — Day 2\n\n"
            "**THE PRESIDENT:** Good morning. Ms. Kaur, please proceed.\n"
            "**MS. KAUR:** Thank you, Madam President.\n\n"
            "I would like to begin with interest.",
            "(Short recess.)\n\n**THE PRESIDENT:** We resume.",
        ],
        title="Hearing Transcript Day 2",
        doc_type="transcript",
    )
    doc = parse_document(text, "transcript_day2.md")
    turns = [b for b in doc.blocks if b.kind == SPEAKER_TURN]
    assert [t.speaker for t in turns] == ["THE PRESIDENT", "MS. KAUR", "THE PRESIDENT"]
    # A continuation paragraph stays with its speaker.
    assert "begin with interest" in turns[1].text
    assert turns[1].text.startswith("**MS. KAUR:**")
    assert [t.page_start for t in turns] == [1, 1, 2]

    chunks = chunk_document(text, filename="transcript_day2.md")
    assert chunks[0].paragraphs == []
    assert chunks[0].citation("transcript_day2.md") == (
        "transcript_day2.md · p. 1–2 · THE PRESIDENT, MS. KAUR"
    )


def test_long_speaker_turn_split_keeps_speaker_label():
    turn = "**MR. OSEI:** " + " ".join(_sentence(i) for i in range(40))
    text = f"---\ndoc_type: transcript\n---\n\n{turn}"
    chunks = chunk_document(text, filename="t.md", target_tokens=150, max_tokens=300)
    assert len(chunks) > 1
    assert chunks[0].text.startswith("**MR. OSEI:**")
    assert all(c.text.startswith("**MR. OSEI") for c in chunks)
    assert all(c.speakers == ["MR. OSEI"] for c in chunks)


def test_bold_labels_are_not_speakers_outside_transcripts():
    doc = parse_document("**Sole Arbitrator:** Prof. Vance", "award.md")
    assert doc.blocks[0].kind == "para"


# ---------------------------------------------------------------------------
# Citations + embed text
# ---------------------------------------------------------------------------


def test_format_citation():
    assert format_citation(
        "award_icc_25118.md", ["II. APPLICABLE LAW", "B. Interest"], 12, 13, [45, 46, 47],
    ) == "award_icc_25118.md · II. APPLICABLE LAW > B. Interest · p. 12–13 · ¶¶ 45–47"
    assert format_citation("a.md", [], 4, 4, [7]) == "a.md · p. 4 · ¶ 7"
    assert format_citation("a.md", [], None, None, [1, 2, 5, 7, 8]) == "a.md · ¶¶ 1–2, 5, 7–8"
    assert format_citation("cv.md", [], None, None, []) == "cv.md"


def test_chunk_citation_helper():
    c = Chunk(text="t", section_path=["V. COSTS"], page_start=3, page_end=3, paragraphs=[9])
    assert c.citation("a.md") == "a.md · V. COSTS · p. 3 · ¶ 9"
    assert c.citation() == "V. COSTS · p. 3 · ¶ 9"


def test_build_embed_text_prefixes_context_header():
    meta = DocumentMeta(doc_id="x", title="Final Award", doc_type="award", date="2021-11-14")
    chunk = Chunk(text="45. Body.", section_path=["II. LAW", "B. Interest"],
                  page_start=1, page_end=1, paragraphs=[45])
    assert build_embed_text(meta, chunk) == (
        "Final Award (award, 2021-11-14)\nSection: II. LAW > B. Interest\n\n45. Body."
    )
    legacy = DocumentMeta(doc_id="cv", title="cv", doc_type="cv")
    bare = Chunk(text="Body.", section_path=[], page_start=None, page_end=None, paragraphs=[])
    assert build_embed_text(legacy, bare) == "cv (cv)\n\nBody."


# ---------------------------------------------------------------------------
# Scale
# ---------------------------------------------------------------------------


def test_long_document_chunks_quickly_and_within_budget():
    pages = []
    n = 1
    for p in range(60):
        body = [f"## Section {p // 10}"] if p % 10 == 0 else []
        for _ in range(5):
            body.append(_para(n, sentences=5))
            n += 1
        pages.append("\n\n".join(body))
    text = _paged(pages)
    assert len(text.split()) > 25_000

    start = time.perf_counter()
    chunks = chunk_document(text, filename="a.md")
    elapsed = time.perf_counter() - start

    assert elapsed < 5.0
    assert all(count_tokens(c.text) <= 650 for c in chunks)
    covered = {p for c in chunks for p in c.paragraphs}
    assert covered == set(range(1, n))
