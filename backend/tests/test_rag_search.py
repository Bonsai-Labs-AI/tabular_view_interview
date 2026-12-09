"""Tests for app.rag.search.semantic_search against a built index."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from app import config as app_config
from app.rag import build as build_module
from app.rag import embeddings as embeddings_module
from app.rag import index as index_module
from app.rag import search as search_module
from app.rag.index import IndexNotBuilt


def _deterministic_embed(texts: list[str]) -> np.ndarray:
    vectors = []
    for t in texts:
        h = hashlib.sha256(t.encode("utf-8")).digest()
        v = np.frombuffer(h[:32], dtype="uint8").astype("float32")[:8] + 1.0
        vectors.append(v)
    arr = np.array(vectors, dtype="float32")
    import faiss
    faiss.normalize_L2(arr)
    return arr


@pytest.fixture(autouse=True)
def patch_embeddings_and_paths(tmp_path, monkeypatch):
    async def fake_embed(texts):
        return _deterministic_embed(list(texts))

    monkeypatch.setattr(embeddings_module, "embed_texts", fake_embed)
    monkeypatch.setattr(build_module, "embed_texts", fake_embed)
    monkeypatch.setattr(search_module, "embed_texts", fake_embed)
    monkeypatch.setattr(app_config.settings, "rag_index_dir", str(tmp_path / "rag_index"))
    monkeypatch.setattr(build_module, "_CORPUS_ROOT", tmp_path / "documents")

    index_module.reset_cache()
    yield
    index_module.reset_cache()


def _seed(tmp_path: Path, name: str, files: dict[str, str]) -> Path:
    p = tmp_path / "documents" / name
    p.mkdir(parents=True)
    for fname, content in files.items():
        (p / fname).write_text(content, encoding="utf-8")
    return p


@pytest.mark.asyncio
async def test_semantic_search_returns_hits(tmp_path):
    _seed(tmp_path, "arb_1_alpha", {
        "cv.md": "Educated at Yale and Oxford.\n\nSpecializes in commercial arbitration.",
    })
    await build_module.build_index_for("arb_1", tmp_path / "documents" / "arb_1_alpha", force=False)

    hits = await search_module.semantic_search(
        "arb_1",
        "Educated at Yale and Oxford.\n\nSpecializes in commercial arbitration.",
        k=3,
    )
    assert len(hits) >= 1
    assert hits[0]["filename"] == "cv.md"
    assert hits[0]["doc_type"] == "cv"
    assert "Yale" in hits[0]["chunk"]
    assert isinstance(hits[0]["score"], float)


@pytest.mark.asyncio
async def test_semantic_search_raises_when_index_missing():
    with pytest.raises(IndexNotBuilt):
        await search_module.semantic_search("arb_missing", "anything", k=5)


@pytest.mark.asyncio
async def test_semantic_search_respects_k(tmp_path):
    files = {f"doc_{i}.md": f"Unique content number {i}" for i in range(8)}
    _seed(tmp_path, "arb_1_alpha", files)
    await build_module.build_index_for("arb_1", tmp_path / "documents" / "arb_1_alpha", force=False)

    hits = await search_module.semantic_search("arb_1", "Unique content number 3", k=3)
    assert len(hits) == 3


# ---------------------------------------------------------------------------
# Citation metadata on hits
# ---------------------------------------------------------------------------

_AWARD = """---
doc_id: arb_1-award-icc-25118
title: Final Award — ICC Case No. 25118/MHM
doc_type: award
date: 2021-11-14
---

<!-- page 12 -->
*ICC Case No. 25118/MHM — Final Award*

## II. APPLICABLE LAW

### B. Interest

45. The Tribunal awards compound interest, compounded annually.

46. The rate is LIBOR plus two percent.

*ICC Case No. 25118/MHM — Final Award — Page 12 of 64*

<!-- page 13 -->
*ICC Case No. 25118/MHM — Final Award*

47. Interest runs from the date of breach until payment.

*ICC Case No. 25118/MHM — Final Award — Page 13 of 64*
"""


@pytest.mark.asyncio
async def test_hits_carry_citation_metadata(tmp_path):
    _seed(tmp_path, "arb_1_alpha", {
        "award_icc_25118.md": _AWARD,
        "news.md": "# Law360\n\nAn unrelated story about costs.",
    })
    await build_module.build_index_for("arb_1", tmp_path / "documents" / "arb_1_alpha", force=False)

    hits = await search_module.semantic_search("arb_1", "compound interest compounded annually", k=2)
    top = hits[0]
    assert top["filename"] == "award_icc_25118.md"
    assert top["doc_type"] == "award"
    assert top["title"] == "Final Award — ICC Case No. 25118/MHM"
    assert top["date"] == "2021-11-14"
    assert top["section_path"] == ["II. APPLICABLE LAW", "B. Interest"]
    assert (top["page_start"], top["page_end"]) == (12, 13)
    assert top["paragraphs"] == [45, 46, 47]
    assert top["chunk_id"].startswith("award_icc_25118.md#")
    assert top["citation"] == (
        "award_icc_25118.md · II. APPLICABLE LAW > B. Interest · p. 12–13 · ¶¶ 45–47"
    )
    # The agent sees the raw chunk text, not the embedding header.
    assert top["chunk"].startswith("## II. APPLICABLE LAW")
    assert "Page 12 of 64" not in top["chunk"]


# ---------------------------------------------------------------------------
# Hybrid retrieval + RRF
# ---------------------------------------------------------------------------


def test_rrf_rewards_agreement_between_rankers():
    dense = [(1, 0.9), (2, 0.8), (3, 0.7)]
    lexical = [(3, 12.0), (4, 9.0), (1, 1.0)]
    fused = search_module.reciprocal_rank_fusion([dense, lexical], k=60)
    ids = [i for i, _ in fused]
    # 1 and 3 appear in both lists and outrank single-list hits.
    assert set(ids[:2]) == {1, 3}
    assert ids[0] == 1  # same fused score as 3; ties keep first-seen (dense) order
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 63)
    assert dict(fused)[4] == pytest.approx(1 / 62)
    assert set(ids) == {1, 2, 3, 4}


def test_rrf_ignores_raw_score_scale():
    a = search_module.reciprocal_rank_fusion([[(7, 1000.0), (8, 999.0)]])
    b = search_module.reciprocal_rank_fusion([[(7, 0.2), (8, 0.1)]])
    assert a == b


@pytest.mark.asyncio
async def test_hybrid_surfaces_keyword_match_dense_misses(tmp_path):
    # Test embeddings are hash-based, i.e. semantically meaningless, so the
    # exact-term chunk can only win through the BM25 side of the fusion.
    files = {f"doc_{i}.md": f"Generic filler document number {i} about procedure." for i in range(30)}
    files["gemplus.md"] = "The tribunal relied on Gemplus v. Mexico for compound interest."
    _seed(tmp_path, "arb_1_alpha", files)
    await build_module.build_index_for("arb_1", tmp_path / "documents" / "arb_1_alpha", force=False)

    hybrid = await search_module.semantic_search("arb_1", "Gemplus", k=3)
    assert hybrid[0]["filename"] == "gemplus.md"
    assert hybrid[0]["score"] <= 2 / (search_module.RRF_K + 1)

    lexical = await search_module.semantic_search("arb_1", "Gemplus", k=3, mode="bm25")
    assert [h["filename"] for h in lexical] == ["gemplus.md"]


@pytest.mark.asyncio
async def test_bm25_mode_does_not_call_embeddings(tmp_path, monkeypatch):
    _seed(tmp_path, "arb_1_alpha", {"cv.md": "Educated at Yale."})
    await build_module.build_index_for("arb_1", tmp_path / "documents" / "arb_1_alpha", force=False)

    async def boom(_texts):
        raise AssertionError("bm25 mode must not embed the query")

    monkeypatch.setattr(search_module, "embed_texts", boom)
    hits = await search_module.semantic_search("arb_1", "yale", k=5, mode="bm25")
    assert [h["filename"] for h in hits] == ["cv.md"]


@pytest.mark.asyncio
async def test_dense_mode_returns_cosine_scores(tmp_path):
    _seed(tmp_path, "arb_1_alpha", {"a.md": "Alpha text.", "b.md": "Beta text."})
    await build_module.build_index_for("arb_1", tmp_path / "documents" / "arb_1_alpha", force=False)

    index = index_module.load_index("arb_1")
    target = next(c for c in index.chunks if c.filename == "b.md")
    hits = await search_module.semantic_search("arb_1", target.embed_text, k=2, mode="dense")
    assert hits[0]["filename"] == "b.md"
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-5)


@pytest.mark.asyncio
async def test_unknown_mode_raises(tmp_path):
    with pytest.raises(ValueError):
        await search_module.semantic_search("arb_1", "q", mode="reranked")
