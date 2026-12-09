"""Top-level hybrid search entry point used by the doc subagent.

Dense (FAISS cosine) and lexical (BM25) candidate lists are fused with
Reciprocal Rank Fusion. BM25 catches exact terms embeddings blur — case
numbers, party names, "compound interest" — while dense retrieval catches
paraphrases.
"""
from __future__ import annotations

from typing import Optional

from .embeddings import embed_texts
from .index import ChunkMeta, IndexNotBuilt, load_index

DENSE_CANDIDATES = 50
BM25_CANDIDATES = 50
RRF_K = 60
SEARCH_MODES = ("hybrid", "dense", "bm25")


def reciprocal_rank_fusion(
    rankings: list[list[tuple[int, float]]],
    *,
    k: int = RRF_K,
) -> list[tuple[int, float]]:
    """Fuse ranked [(id, score), ...] lists: score(id) = sum 1 / (k + rank).

    Raw scores are ignored, only ranks matter. Ties keep first-seen order.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (doc, _score) in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)


async def semantic_search(
    arbitrator_id: str,
    query: str,
    k: int = 5,
    *,
    mode: str = "hybrid",
) -> list[dict]:
    """Return the top-k chunks across the arbitrator's documents.

    Each result is a dict with `filename`, `doc_type`, `chunk`, `score`,
    plus citation metadata: `chunk_id`, `title`, `date`, `section_path`,
    `page_start`, `page_end`, `paragraphs` and a human-readable `citation`.

    `score` depends on `mode`: the RRF score for "hybrid" (default; at most
    2 / (RRF_K + 1) ≈ 0.033), cosine similarity for "dense", raw BM25 for
    "bm25".

    Raises `IndexNotBuilt` if the RAG index for this arbitrator has not
    been built — the operator must run the offline pipeline first.
    """
    if mode not in SEARCH_MODES:
        raise ValueError(f"Unknown search mode {mode!r}; expected one of {SEARCH_MODES}")
    index = load_index(arbitrator_id)
    if not index.chunks or k <= 0:
        return []

    if mode == "bm25":
        ranked = index.bm25_search(query, k)
    else:
        query_emb = await embed_texts([query])
        if mode == "dense":
            ranked = index.dense_search(query_emb[0], k)
        else:
            dense = index.dense_search(query_emb[0], max(k, DENSE_CANDIDATES))
            lexical = index.bm25_search(query, max(k, BM25_CANDIDATES))
            ranked = reciprocal_rank_fusion([dense, lexical])[:k]

    return [chunk_to_hit(index.chunks[i], score) for i, score in ranked]


def chunk_to_hit(meta: ChunkMeta, score: Optional[float] = None) -> dict:
    """Render chunk metadata in the semantic_search hit shape."""
    return {
        "filename": meta.filename,
        "doc_type": meta.doc_type,
        "chunk": meta.text,
        "score": score,
        "chunk_id": meta.chunk_id,
        "title": meta.title,
        "date": meta.date,
        "section_path": list(meta.section_path),
        "page_start": meta.page_start,
        "page_end": meta.page_end,
        "paragraphs": list(meta.paragraphs),
        "citation": meta.citation,
    }
