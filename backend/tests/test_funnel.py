"""Tests for the eval funnel's matching, count parsing and scoring (no LLM)."""
from __future__ import annotations

from app.evals import funnel

CASE = {"case": "A v. B", "filename": "final_award_a_v_b.md", "paragraph": 12, "page": 3}


def _hit(filename: str, paragraphs=None, page_start=None, page_end=None) -> dict:
    return {"filename": filename, "paragraphs": paragraphs or [], "page_start": page_start, "page_end": page_end}


def test_doc_hit_matches_any_chunk_of_the_case_document():
    assert funnel._doc_hit(CASE, [_hit("other.md"), _hit("final_award_a_v_b.md", [40])])
    assert not funnel._doc_hit(CASE, [_hit("other.md", [12])])


def test_para_hit_needs_the_exact_paragraph():
    assert funnel._para_hit(CASE, [_hit("final_award_a_v_b.md", [11, 12, 13])])
    assert not funnel._para_hit(CASE, [_hit("final_award_a_v_b.md", [40])])


def test_para_hit_falls_back_to_page_for_unnumbered_documents():
    case = {**CASE, "paragraph": None, "page": 5}
    assert funnel._para_hit(case, [_hit("final_award_a_v_b.md", page_start=4, page_end=6)])
    assert not funnel._para_hit(case, [_hit("final_award_a_v_b.md", page_start=7, page_end=8)])


def test_first_int_reads_digits_and_words():
    assert funnel._first_int("**7 cases** in the indexed awards") == 7
    assert funnel._first_int("Seven cases, counting ...") == 7
    assert funnel._first_int("No cases were identified") == 0
    assert funnel._first_int("The documents do not say.") is None


def test_score_flags_each_stage_per_case():
    q = {"question_id": "q1", "count": {"min": 1, "max": 2}, "cases": [CASE, {**CASE, "filename": "missing.md"}]}
    row = {
        "search": [_hit("final_award_a_v_b.md", [40])],
        "agent": [_hit("final_award_a_v_b.md", [12])],
        "answer": [],
        "answer_count": 1,
    }
    [scored] = funnel._score([q], {"q1": row}, ["search", "agent", "answer"])
    first, second = scored["cases"]
    assert (first["search"], first["search_para"]) == (True, False)
    assert (first["agent"], first["agent_para"]) == (True, True)
    assert first["answer"] is False
    assert not any(second[s] for s in ("search", "agent", "answer"))
    assert scored["answer_count"] == 1


def test_score_skips_questions_without_a_result():
    q = {"question_id": "q1", "count": {"min": 0, "max": 0}, "cases": [CASE]}
    assert funnel._score([q], {}, ["search"]) == []
