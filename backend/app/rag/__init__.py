"""Retrieval-augmented generation utilities.

Structure-aware chunking with citation metadata (page, section, ¶) and
hybrid retrieval: per-arbitrator FAISS dense search fused with an
in-memory BM25 index via Reciprocal Rank Fusion. Each Celery worker
process loads and caches arbitrator indexes lazily on first query.
"""
