"""Offline indexing pipeline.

Reads documents from data/documents/arb_<id>_*/*.md, parses them into
structure-aware chunks (see `chunker`), embeds each chunk's contextual
embed_text with OpenAI, and writes per-arbitrator FAISS indexes plus
chunk metadata to <rag_index_dir>/<arbitrator_id>/.

Run as:
    python -m app.rag.build              # build all arbitrators
    python -m app.rag.build --arbitrator arb_1
    python -m app.rag.build --force      # rebuild even if manifest is current

An existing index is rebuilt automatically when its manifest was written
by a different chunker version or with different chunking parameters.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

from ..config import settings
from .chunker import (
    CHUNKER_VERSION,
    MAX_TOKENS,
    OVERLAP_MAX_TOKENS,
    TARGET_TOKENS,
    TOKENIZER,
    build_embed_text,
    chunk_blocks,
    parse_document,
)
from .embeddings import EMBEDDING_DIM, EMBEDDING_MODEL, embed_texts

_log = logging.getLogger(__name__)

_CORPUS_ROOT = Path(__file__).resolve().parent.parent.parent.parent / "data" / "documents"

EMBED_BATCH_SIZE = 100
EMBED_CONCURRENCY = 4
EMBED_MAX_ATTEMPTS = 6
EMBED_BACKOFF_CAP = 60.0  # seconds
_RETRYABLE = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)

CHUNKER_PARAMS = {
    "version": CHUNKER_VERSION,
    "tokenizer": TOKENIZER,
    "target_tokens": TARGET_TOKENS,
    "max_tokens": MAX_TOKENS,
    "overlap_max_tokens": OVERLAP_MAX_TOKENS,
}


def _index_dir(arbitrator_id: str) -> Path:
    return Path(settings.rag_index_dir) / arbitrator_id


def _list_arbitrators() -> list[tuple[str, Path]]:
    """Return [(arbitrator_id, dir_path), ...] for every arb_* corpus dir."""
    if not _CORPUS_ROOT.is_dir():
        _log.warning("Corpus root does not exist: %s", _CORPUS_ROOT)
        return []
    out: list[tuple[str, Path]] = []
    for d in sorted(_CORPUS_ROOT.iterdir()):
        if not d.is_dir():
            continue
        parts = d.name.split("_", 2)
        if len(parts) < 2 or parts[0] != "arb":
            continue
        arbitrator_id = f"{parts[0]}_{parts[1]}"
        out.append((arbitrator_id, d))
    return out


def _gather_chunks(arb_dir: Path) -> tuple[list[dict], list[str]]:
    """Return (metadata, embed_texts) for every chunk across every .md in the dir."""
    metadata: list[dict] = []
    texts: list[str] = []
    for md_file in sorted(arb_dir.glob("*.md")):
        parsed = parse_document(md_file.read_text(encoding="utf-8"), filename=md_file.name)
        meta = parsed.meta
        for i, chunk in enumerate(chunk_blocks(parsed.blocks)):
            embed_text = build_embed_text(meta, chunk)
            metadata.append({
                "chunk_id": f"{md_file.name}#{i}",
                "filename": md_file.name,
                "chunk_index": i,
                "doc_id": meta.doc_id,
                "doc_type": meta.doc_type,
                "title": meta.title,
                "date": meta.date,
                "section_path": chunk.section_path,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "paragraphs": chunk.paragraphs,
                "speakers": chunk.speakers,
                "text": chunk.text,
                "embed_text": embed_text,
            })
            texts.append(embed_text)
    return metadata, texts


async def _embed_batch(batch: list[str], semaphore: asyncio.Semaphore) -> np.ndarray:
    """Embed one batch, retrying transient/rate-limit errors with jittered backoff."""
    async with semaphore:
        for attempt in range(1, EMBED_MAX_ATTEMPTS + 1):
            try:
                return await embed_texts(batch)
            except _RETRYABLE as exc:
                if attempt == EMBED_MAX_ATTEMPTS:
                    raise
                delay = min(EMBED_BACKOFF_CAP, 2.0 ** attempt) + random.uniform(0, 1)
                _log.warning(
                    "Embedding batch failed (%s), attempt %d/%d; retrying in %.1fs",
                    type(exc).__name__, attempt, EMBED_MAX_ATTEMPTS, delay,
                )
                await asyncio.sleep(delay)
    raise AssertionError("unreachable")


async def _embed_in_batches(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, EMBEDDING_DIM), dtype="float32")
    semaphore = asyncio.Semaphore(EMBED_CONCURRENCY)
    batches = [
        texts[start : start + EMBED_BATCH_SIZE]
        for start in range(0, len(texts), EMBED_BATCH_SIZE)
    ]
    # gather preserves order, so rows stay aligned with chunk metadata.
    pieces = await asyncio.gather(*(_embed_batch(b, semaphore) for b in batches))
    return np.vstack(pieces)


def _manifest_is_current(manifest_path: Path) -> bool:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return manifest.get("chunker") == CHUNKER_PARAMS


async def build_index_for(arbitrator_id: str, arb_dir: Path, *, force: bool) -> None:
    out_dir = _index_dir(arbitrator_id)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not force:
        if _manifest_is_current(manifest_path):
            _log.info("Skipping %s — manifest exists (--force to rebuild)", arbitrator_id)
            return
        _log.info("Rebuilding %s — index was built with a different chunker", arbitrator_id)

    metadata, texts = _gather_chunks(arb_dir)
    if not texts:
        _log.info("No .md files for %s, skipping", arbitrator_id)
        return

    _log.info("Embedding %d chunks for %s …", len(texts), arbitrator_id)
    embeddings = await _embed_in_batches(texts)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_dir / "index.faiss"))
    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for m in metadata:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    manifest = {
        "arbitrator_id": arbitrator_id,
        "num_chunks": len(texts),
        "num_documents": len({m["filename"] for m in metadata}),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": embeddings.shape[1],
        "chunker": CHUNKER_PARAMS,
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _log.info(
        "Wrote index for %s — %d chunks, %d docs → %s",
        arbitrator_id, len(texts), manifest["num_documents"], out_dir,
    )


async def main(args: argparse.Namespace) -> None:
    targets = _list_arbitrators()
    if args.arbitrator:
        targets = [t for t in targets if t[0] == args.arbitrator]
        if not targets:
            raise SystemExit(f"No corpus dir matching arbitrator id {args.arbitrator!r}")
    if not targets:
        raise SystemExit("No corpus to build.")
    for arbitrator_id, arb_dir in targets:
        await build_index_for(arbitrator_id, arb_dir, force=args.force)
    _log.info("Done.")


def cli() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    parser = argparse.ArgumentParser(description="Build per-arbitrator FAISS indexes.")
    parser.add_argument("--arbitrator", help="Only build this arbitrator (e.g. arb_1)")
    parser.add_argument("--force", action="store_true", help="Rebuild even if manifest exists")
    args = parser.parse_args()
    asyncio.run(main(args))


if __name__ == "__main__":
    cli()
