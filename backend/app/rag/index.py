"""Per-arbitrator FAISS index loaded from disk, plus an in-memory BM25 index.

Indexes are built offline by `app.rag.build` and persisted under
<rag_index_dir>/<arbitrator_id>/. At query time we load index.faiss +
chunks.jsonl, build a BM25 inverted index over each chunk's embed_text,
then cache both in memory per worker process for subsequent calls.
"""
from __future__ import annotations

import json
import re
import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Optional

import faiss
import numpy as np

from ..config import settings
from .chunker import ParaNum, format_citation


@dataclass(frozen=True)
class ChunkMeta:
    arbitrator_id: str
    filename: str
    doc_type: str
    chunk_index: int
    text: str
    chunk_id: str = ""
    doc_id: str = ""
    title: str = ""
    date: Optional[str] = None
    section_path: tuple[str, ...] = ()
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    paragraphs: tuple[ParaNum, ...] = ()
    speakers: tuple[str, ...] = ()
    embed_text: str = ""

    @property
    def citation(self) -> str:
        return format_citation(
            self.filename, self.section_path, self.page_start, self.page_end,
            self.paragraphs, self.speakers,
        )


class IndexNotBuilt(RuntimeError):
    """Raised when a query hits an arbitrator whose index has not been built."""


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------

_BM25_TOKEN = re.compile(r"[^\W_]+")
_STOPWORDS = frozenset(
    "a an and are as at be been by for from had has have he her his i if in "
    "into is it its not of on or our she so such than that the their them "
    "then there these they this to was we were which who will with would you".split()
)


def _is_index_term(token: str) -> bool:
    return token not in _STOPWORDS and (len(token) > 1 or token.isdigit())


def bm25_tokenize(text: str) -> list[str]:
    return [t for t in _BM25_TOKEN.findall(text.lower()) if _is_index_term(t)]


class BM25Index:
    """Okapi BM25 over a CSR inverted index with precomputed weights.

    Postings for term t live in `_doc_ids[_offsets[t]:_offsets[t + 1]]`
    with matching BM25 weights in `_weights`, so a query is one vectorised
    scatter-add per query term rather than a pass over every document.
    The build is vectorised too: only regex tokenisation is per-token Python.
    """

    def __init__(self, docs: list[str], *, k1: float = 1.5, b: float = 0.75):
        self.num_docs = n = len(docs)
        # Map raw tokens to ids at C speed (new token -> next id), then drop
        # stopwords with a vocabulary-level mask instead of per token.
        vocab: defaultdict[str, int] = defaultdict()
        vocab.default_factory = vocab.__len__
        per_doc = [
            np.fromiter(map(vocab.__getitem__, _BM25_TOKEN.findall(d.lower())), dtype="int64")
            for d in docs
        ]
        self._vocab = dict(vocab)
        if not self._vocab:
            self._offsets = np.zeros(1, dtype="int64")
            self._doc_ids = np.zeros(0, dtype="int32")
            self._weights = np.zeros(0, dtype="float32")
            return

        keep = np.fromiter(map(_is_index_term, self._vocab), dtype=bool, count=len(self._vocab))
        terms = np.concatenate(per_doc)
        doc_of_token = np.repeat(np.arange(n, dtype="int64"), [len(ids) for ids in per_doc])
        mask = keep[terms]
        terms, doc_of_token = terms[mask], doc_of_token[mask]
        doc_len = np.bincount(doc_of_token, minlength=n).astype("float32")

        # One (term, doc) key per token; unique keys sorted by term then doc
        # give the postings, and their counts are the term frequencies.
        keys, tf = np.unique(terms * n + doc_of_token, return_counts=True)
        posting_terms = keys // n
        self._doc_ids = (keys % n).astype("int32")

        df = np.bincount(posting_terms, minlength=len(self._vocab))
        self._offsets = np.concatenate(([0], np.cumsum(df)))
        idf = np.log1p((n - df + 0.5) / (df + 0.5))
        avgdl = float(doc_len.mean()) or 1.0
        norm = k1 * (1.0 - b + b * doc_len / avgdl)
        tf = tf.astype("float32")
        self._weights = (
            idf[posting_terms] * tf * (k1 + 1.0) / (tf + norm[self._doc_ids])
        ).astype("float32")

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return [(doc_position, score), ...] for the top-k docs with score > 0."""
        if self.num_docs == 0 or k <= 0:
            return []
        scores = np.zeros(self.num_docs, dtype="float32")
        matched = False
        for term in set(bm25_tokenize(query)):
            t = self._vocab.get(term)
            if t is not None:
                lo, hi = self._offsets[t], self._offsets[t + 1]
                scores[self._doc_ids[lo:hi]] += self._weights[lo:hi]  # unique docs per term
                matched = True
        if not matched:
            return []
        candidates = np.flatnonzero(scores > 0)
        if len(candidates) > k:
            candidates = candidates[np.argpartition(-scores[candidates], k - 1)[:k]]
        ranked = candidates[np.argsort(-scores[candidates], kind="stable")]
        return [(int(i), float(scores[i])) for i in ranked]


# ---------------------------------------------------------------------------
# Per-arbitrator index
# ---------------------------------------------------------------------------

class ArbitratorIndex:
    """A FAISS index, a BM25 index and parallel chunk metadata for one arbitrator."""

    def __init__(
        self,
        arbitrator_id: str,
        chunks: list[ChunkMeta],
        index: Optional[faiss.Index],
        bm25: Optional[BM25Index] = None,
    ):
        self.arbitrator_id = arbitrator_id
        self.chunks = chunks
        self.index = index
        self.bm25 = bm25 if bm25 is not None else BM25Index([c.embed_text for c in chunks])

    def dense_search(self, query_embedding: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Return [(chunk_position, cosine), ...] best first."""
        if self.index is None or len(self.chunks) == 0:
            return []
        k = min(k, len(self.chunks))
        D, I = self.index.search(query_embedding[None, :], k)
        return [(int(i), float(d)) for i, d in zip(I[0], D[0]) if i >= 0]

    def bm25_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return [(chunk_position, bm25_score), ...] best first."""
        return self.bm25.search(query, k)

    def search(self, query_embedding: np.ndarray, k: int) -> list[tuple[ChunkMeta, float]]:
        return [(self.chunks[i], s) for i, s in self.dense_search(query_embedding, k)]


_cache: dict[str, ArbitratorIndex] = {}
_cache_lock = threading.Lock()


def _index_dir(arbitrator_id: str) -> Path:
    return Path(settings.rag_index_dir) / arbitrator_id


def _chunk_from_record(arbitrator_id: str, obj: dict) -> ChunkMeta:
    """Build ChunkMeta from a chunks.jsonl record.

    Records written before the structure-aware chunker only carry
    filename/doc_type/chunk_index/text; everything else gets a default.
    """
    filename = obj["filename"]
    text = obj["text"]
    return ChunkMeta(
        arbitrator_id=arbitrator_id,
        filename=filename,
        doc_type=obj["doc_type"],
        chunk_index=obj["chunk_index"],
        text=text,
        chunk_id=obj.get("chunk_id") or f"{filename}#{obj['chunk_index']}",
        doc_id=obj.get("doc_id") or PurePath(filename).stem,
        title=obj.get("title") or filename,
        date=obj.get("date"),
        section_path=tuple(obj.get("section_path") or ()),
        page_start=obj.get("page_start"),
        page_end=obj.get("page_end"),
        paragraphs=tuple(obj.get("paragraphs") or ()),
        speakers=tuple(obj.get("speakers") or ()),
        embed_text=obj.get("embed_text") or text,
    )


def load_index(arbitrator_id: str) -> ArbitratorIndex:
    """Load a built index from disk; cached in process for subsequent calls.

    Raises IndexNotBuilt if no manifest exists for this arbitrator — the
    operator must run `python -m app.rag.build` first.
    """
    if arbitrator_id in _cache:
        return _cache[arbitrator_id]

    with _cache_lock:
        if arbitrator_id in _cache:
            return _cache[arbitrator_id]

        d = _index_dir(arbitrator_id)
        manifest_path = d / "manifest.json"
        index_path = d / "index.faiss"
        chunks_path = d / "chunks.jsonl"

        if not manifest_path.exists():
            raise IndexNotBuilt(
                f"No RAG index found for {arbitrator_id} at {d}. "
                "Run `python -m app.rag.build` to build it."
            )

        faiss_index = faiss.read_index(str(index_path))
        with chunks_path.open(encoding="utf-8") as f:
            chunks = [_chunk_from_record(arbitrator_id, json.loads(line)) for line in f if line.strip()]

        arb_idx = ArbitratorIndex(arbitrator_id, chunks, faiss_index)
        _cache[arbitrator_id] = arb_idx
        return arb_idx


def reset_cache() -> None:
    """Drop all cached indexes. Tests use this between cases."""
    _cache.clear()
