"""Tests for the disk-based RAG index: build pipeline + load + search + cache."""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from openai import RateLimitError

from app import config as app_config
from app.rag import build as build_module
from app.rag import embeddings as embeddings_module
from app.rag import index as index_module
from app.rag.index import (
    ArbitratorIndex,
    BM25Index,
    ChunkMeta,
    IndexNotBuilt,
    bm25_tokenize,
    load_index,
)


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
    """Point the index dir at a tmp_path and stub OpenAI embeddings."""
    async def fake_embed(texts):
        return _deterministic_embed(list(texts))

    monkeypatch.setattr(embeddings_module, "embed_texts", fake_embed)
    monkeypatch.setattr(build_module, "embed_texts", fake_embed)

    # Redirect the index_dir to tmp.
    monkeypatch.setattr(app_config.settings, "rag_index_dir", str(tmp_path / "rag_index"))

    # Redirect the corpus root to tmp too, so build sees the test fixtures.
    monkeypatch.setattr(build_module, "_CORPUS_ROOT", tmp_path / "documents")

    index_module.reset_cache()
    yield
    index_module.reset_cache()


def _seed_corpus(tmp_path: Path, arb_dir_name: str, files: dict[str, str]) -> Path:
    arb_dir = tmp_path / "documents" / arb_dir_name
    arb_dir.mkdir(parents=True)
    for fname, content in files.items():
        (arb_dir / fname).write_text(content, encoding="utf-8")
    return arb_dir


@pytest.mark.asyncio
async def test_build_writes_index_chunks_and_manifest(tmp_path):
    _seed_corpus(tmp_path, "arb_1_alpha", {
        "cv.md": "Educated at Yale.\n\nSpecialty in commercial arbitration.",
        "news.md": "Appointed chair of a tribunal in 2024.",
    })

    await build_module.build_index_for("arb_1", tmp_path / "documents" / "arb_1_alpha", force=False)

    out_dir = Path(app_config.settings.rag_index_dir) / "arb_1"
    assert (out_dir / "index.faiss").exists()
    assert (out_dir / "chunks.jsonl").exists()
    assert (out_dir / "manifest.json").exists()

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["arbitrator_id"] == "arb_1"
    assert manifest["num_chunks"] >= 2
    assert manifest["num_documents"] == 2
    assert "built_at" in manifest


@pytest.mark.asyncio
async def test_build_skip_when_manifest_exists(tmp_path):
    _seed_corpus(tmp_path, "arb_1_alpha", {"cv.md": "content"})
    await build_module.build_index_for("arb_1", tmp_path / "documents" / "arb_1_alpha", force=False)
    manifest_path = Path(app_config.settings.rag_index_dir) / "arb_1" / "manifest.json"
    first_mtime = manifest_path.stat().st_mtime

    # Re-run without --force; should be a no-op (skip).
    await build_module.build_index_for("arb_1", tmp_path / "documents" / "arb_1_alpha", force=False)
    assert manifest_path.stat().st_mtime == first_mtime


@pytest.mark.asyncio
async def test_build_force_rebuilds(tmp_path):
    _seed_corpus(tmp_path, "arb_1_alpha", {"cv.md": "original content"})
    await build_module.build_index_for("arb_1", tmp_path / "documents" / "arb_1_alpha", force=False)

    # Modify corpus and rebuild with force.
    (tmp_path / "documents" / "arb_1_alpha" / "cv.md").write_text("new content")
    await build_module.build_index_for("arb_1", tmp_path / "documents" / "arb_1_alpha", force=True)

    out_dir = Path(app_config.settings.rag_index_dir) / "arb_1"
    chunks = [json.loads(l) for l in (out_dir / "chunks.jsonl").read_text().splitlines()]
    assert any("new content" in c["text"] for c in chunks)


@pytest.mark.asyncio
async def test_load_index_then_search(tmp_path):
    _seed_corpus(tmp_path, "arb_1_alpha", {
        "doc1.md": "The cat sat on the mat.",
        "doc2.md": "Hello world, this is a test document.",
        "doc3.md": "A completely unrelated chunk about astronomy.",
    })
    await build_module.build_index_for("arb_1", tmp_path / "documents" / "arb_1_alpha", force=False)

    idx = load_index("arb_1")
    assert idx.arbitrator_id == "arb_1"
    assert len(idx.chunks) == 3

    # Query that should top out as the "astronomy" chunk. Build embeds the
    # contextual embed_text, not the raw text.
    target = next(c for c in idx.chunks if "astronomy" in c.text)
    q_emb = _deterministic_embed([target.embed_text])[0]
    hits = idx.search(q_emb, k=3)
    assert len(hits) == 3
    assert hits[0][0].text == target.text
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.asyncio
async def test_load_index_missing_raises(tmp_path):
    with pytest.raises(IndexNotBuilt):
        load_index("arb_99")


@pytest.mark.asyncio
async def test_load_index_caches_in_process(tmp_path):
    _seed_corpus(tmp_path, "arb_1_alpha", {"cv.md": "content"})
    await build_module.build_index_for("arb_1", tmp_path / "documents" / "arb_1_alpha", force=False)

    a = load_index("arb_1")
    b = load_index("arb_1")
    assert a is b


@pytest.mark.asyncio
async def test_reset_cache_drops_loaded_index(tmp_path):
    _seed_corpus(tmp_path, "arb_1_alpha", {"cv.md": "content"})
    await build_module.build_index_for("arb_1", tmp_path / "documents" / "arb_1_alpha", force=False)

    a = load_index("arb_1")
    index_module.reset_cache()
    b = load_index("arb_1")
    assert a is not b


@pytest.mark.asyncio
async def test_build_main_walks_corpus_root(tmp_path):
    """`build.main` discovers all arb_* subdirs under _CORPUS_ROOT."""
    _seed_corpus(tmp_path, "arb_1_alpha", {"cv.md": "alpha"})
    _seed_corpus(tmp_path, "arb_2_beta", {"cv.md": "beta"})
    (tmp_path / "documents" / "not_an_arb").mkdir()

    import argparse
    args = argparse.Namespace(arbitrator=None, force=False)
    await build_module.main(args)

    index_root = Path(app_config.settings.rag_index_dir)
    assert (index_root / "arb_1" / "manifest.json").exists()
    assert (index_root / "arb_2" / "manifest.json").exists()
    assert not (index_root / "not_an_arb").exists()


# ---------------------------------------------------------------------------
# Chunk schema + manifest
# ---------------------------------------------------------------------------

_AWARD = """---
doc_id: arb_1-award-icc-25118
title: Final Award — ICC Case No. 25118/MHM
doc_type: award
date: 2021-11-14
---

<!-- page 1 -->
# FINAL AWARD

## V. INTEREST

### B. Compounding

45. The Tribunal awards compound interest at LIBOR plus 2%[^1].

46. Interest shall compound annually.

[^1]: See Gemplus v. Mexico.

*ICC Case No. 25118/MHM — Final Award — Page 1 of 2*

<!-- page 2 -->
*ICC Case No. 25118/MHM — Final Award*

47. Costs follow the event.

*ICC Case No. 25118/MHM — Final Award — Page 2 of 2*
"""


@pytest.mark.asyncio
async def test_build_writes_citation_metadata(tmp_path):
    _seed_corpus(tmp_path, "arb_1_alpha", {"award_icc_25118.md": _AWARD})
    await build_module.build_index_for("arb_1", tmp_path / "documents" / "arb_1_alpha", force=False)

    out_dir = Path(app_config.settings.rag_index_dir) / "arb_1"
    lines = (out_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    rec = next(r for r in map(json.loads, lines) if 45 in r["paragraphs"])
    assert rec["chunk_id"] == f"award_icc_25118.md#{rec['chunk_index']}"
    assert rec["filename"] == "award_icc_25118.md"
    assert rec["doc_id"] == "arb_1-award-icc-25118"
    assert rec["doc_type"] == "award"
    assert rec["title"] == "Final Award — ICC Case No. 25118/MHM"
    assert rec["date"] == "2021-11-14"
    assert rec["section_path"] == ["V. INTEREST", "B. Compounding"]
    assert (rec["page_start"], rec["page_end"]) == (1, 2)
    assert rec["paragraphs"] == [45, 46, 47]
    assert "[^1]: See Gemplus v. Mexico." in rec["text"]
    assert "Page 1 of 2" not in rec["text"]
    assert rec["embed_text"] == (
        "Final Award — ICC Case No. 25118/MHM (award, 2021-11-14)\n"
        "Section: V. INTEREST > B. Compounding\n\n" + rec["text"]
    )

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["chunker"] == build_module.CHUNKER_PARAMS
    assert manifest["chunker"]["tokenizer"] == "cl100k_base"


@pytest.mark.asyncio
async def test_build_embeds_embed_text_not_raw_text(tmp_path, monkeypatch):
    seen: list[str] = []

    async def capture(texts):
        seen.extend(texts)
        return _deterministic_embed(list(texts))

    monkeypatch.setattr(build_module, "embed_texts", capture)
    _seed_corpus(tmp_path, "arb_1_alpha", {"award_icc_25118.md": _AWARD})
    await build_module.build_index_for("arb_1", tmp_path / "documents" / "arb_1_alpha", force=False)
    assert seen
    assert all(t.startswith("Final Award — ICC Case No. 25118/MHM (award") for t in seen)


@pytest.mark.asyncio
async def test_build_rebuilds_when_chunker_params_change(tmp_path, monkeypatch):
    _seed_corpus(tmp_path, "arb_1_alpha", {"cv.md": "original"})
    arb_dir = tmp_path / "documents" / "arb_1_alpha"
    await build_module.build_index_for("arb_1", arb_dir, force=False)

    (arb_dir / "cv.md").write_text("updated")
    monkeypatch.setitem(build_module.CHUNKER_PARAMS, "version", "999")
    await build_module.build_index_for("arb_1", arb_dir, force=False)

    out_dir = Path(app_config.settings.rag_index_dir) / "arb_1"
    assert "updated" in (out_dir / "chunks.jsonl").read_text()


# ---------------------------------------------------------------------------
# Embedding concurrency + retries
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_embed_in_batches_bounds_concurrency_and_keeps_order(monkeypatch):
    monkeypatch.setattr(build_module, "EMBED_BATCH_SIZE", 3)
    in_flight = 0
    peak = 0

    async def slow_embed(texts):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return _deterministic_embed(list(texts))

    monkeypatch.setattr(build_module, "embed_texts", slow_embed)
    texts = [f"text {i}" for i in range(40)]
    out = await build_module._embed_in_batches(texts)

    np.testing.assert_allclose(out, _deterministic_embed(texts))
    assert 1 < peak <= build_module.EMBED_CONCURRENCY


@pytest.mark.asyncio
async def test_embed_batch_retries_rate_limits(monkeypatch):
    monkeypatch.setattr(build_module, "EMBED_BACKOFF_CAP", 0.0)
    monkeypatch.setattr(build_module, "random", SimpleNamespace(uniform=lambda a, b: 0.0))
    calls = 0

    async def flaky(texts):
        nonlocal calls
        calls += 1
        if calls < 3:
            response = httpx.Response(429, request=httpx.Request("POST", "https://api.test"))
            raise RateLimitError("rate limited", response=response, body=None)
        return _deterministic_embed(list(texts))

    monkeypatch.setattr(build_module, "embed_texts", flaky)
    out = await build_module._embed_in_batches(["a", "b"])
    assert out.shape == (2, 8)
    assert calls == 3


@pytest.mark.asyncio
async def test_embed_batch_gives_up_after_max_attempts(monkeypatch):
    monkeypatch.setattr(build_module, "EMBED_BACKOFF_CAP", 0.0)
    monkeypatch.setattr(build_module, "EMBED_MAX_ATTEMPTS", 2)
    monkeypatch.setattr(build_module, "random", SimpleNamespace(uniform=lambda a, b: 0.0))

    async def always_limited(texts):
        response = httpx.Response(429, request=httpx.Request("POST", "https://api.test"))
        raise RateLimitError("rate limited", response=response, body=None)

    monkeypatch.setattr(build_module, "embed_texts", always_limited)
    with pytest.raises(RateLimitError):
        await build_module._embed_in_batches(["a"])


# ---------------------------------------------------------------------------
# Back-compat with chunks.jsonl written by the old chunker
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_load_index_tolerates_legacy_chunk_records(tmp_path):
    import faiss

    out_dir = Path(app_config.settings.rag_index_dir) / "arb_1"
    out_dir.mkdir(parents=True)
    index = faiss.IndexFlatIP(8)
    index.add(_deterministic_embed(["Educated at Yale."]))
    faiss.write_index(index, str(out_dir / "index.faiss"))
    record = {"filename": "cv.md", "doc_type": "cv", "chunk_index": 0, "text": "Educated at Yale."}
    (out_dir / "chunks.jsonl").write_text(json.dumps(record) + "\n")
    (out_dir / "manifest.json").write_text("{}")

    idx = load_index("arb_1")
    chunk = idx.chunks[0]
    assert chunk.chunk_id == "cv.md#0"
    assert chunk.doc_id == "cv"
    assert chunk.title == "cv.md"
    assert chunk.embed_text == "Educated at Yale."
    assert chunk.section_path == ()
    assert chunk.page_start is None
    assert chunk.paragraphs == ()
    assert chunk.citation == "cv.md"
    assert [i for i, _ in idx.bm25_search("yale", 5)] == [0]


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------


def test_bm25_tokenize_lowercases_and_drops_stopwords():
    assert bm25_tokenize("The Tribunal awards COMPOUND interest of 5 % in ICC 25118.") == [
        "tribunal", "awards", "compound", "interest", "5", "icc", "25118",
    ]


def test_bm25_ranks_exact_term_matches_first():
    docs = [
        "The tribunal awarded simple interest on the principal sum.",
        "The tribunal awarded compound interest, compounded annually.",
        "Costs were apportioned equally between the parties.",
        "Compound interest compound interest compound interest.",
    ]
    hits = BM25Index(docs).search("compound interest", k=10)
    ids = [i for i, _ in hits]
    assert ids[:2] == [3, 1]
    assert 2 not in ids  # no query term -> zero score -> not returned
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


def test_bm25_rare_terms_outweigh_common_ones():
    docs = ["tribunal tribunal tribunal"] * 5 + ["tribunal gemplus"]
    assert BM25Index(docs).search("tribunal gemplus", k=3)[0][0] == 5


def test_bm25_respects_k_and_handles_no_matches():
    bm25 = BM25Index([f"interest doc {i}" for i in range(20)])
    assert len(bm25.search("interest", k=5)) == 5
    assert bm25.search("astronomy", k=5) == []
    assert BM25Index([]).search("anything", k=5) == []


def test_bm25_query_over_10k_chunks_is_fast():
    import random
    import time

    rng = random.Random(0)
    vocab = [f"term{i}" for i in range(5000)]
    docs = [" ".join(rng.choices(vocab, k=300)) for _ in range(10_000)]
    bm25 = BM25Index(docs)
    start = time.perf_counter()
    for _ in range(20):
        bm25.search("term1 term2 term3 term42 term999", k=50)
    assert (time.perf_counter() - start) / 20 < 0.05


def test_arbitrator_index_builds_bm25_from_embed_text():
    chunks = [
        ChunkMeta(
            arbitrator_id="arb_1", filename="a.md", doc_type="award", chunk_index=0,
            text="45. Interest is awarded.",
            embed_text="Final Award (award)\n\n45. Interest is awarded.",
        ),
        ChunkMeta(
            arbitrator_id="arb_1", filename="b.md", doc_type="news", chunk_index=0,
            text="Unrelated news.", embed_text="Law360 (news)\n\nUnrelated news.",
        ),
    ]
    idx = ArbitratorIndex("arb_1", chunks, index=None)
    # "final" only appears in the contextual header, not the raw text.
    assert [i for i, _ in idx.bm25_search("final", 5)] == [0]
    assert idx.dense_search(np.ones(8, dtype="float32"), 5) == []
