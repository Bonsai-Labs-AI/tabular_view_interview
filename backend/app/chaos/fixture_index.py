"""Build small per-arbitrator RAG indexes from the chaos fixtures.

Each directory under app/chaos/fixtures/ (arb_1 … arb_5) holds a couple of
short documents. They go through the regular offline pipeline
(`rag.build.build_index_for`), so chunking, embedding and the on-disk
layout match production; only the corpus is smaller. The output directory
is settings.rag_index_dir (RAG_INDEX_DIR).

    python -m app.chaos.fixture_index
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from ..config import settings
from ..rag.build import build_index_for

FIXTURES = Path(__file__).resolve().parent / "fixtures"

_log = logging.getLogger(__name__)


def fixture_dirs() -> list[tuple[str, Path]]:
    """[(arbitrator_id, dir), ...] for every fixture directory, sorted by id."""
    return [(d.name, d) for d in sorted(FIXTURES.iterdir()) if d.is_dir() and d.name.startswith("arb_")]


async def main() -> None:
    targets = fixture_dirs()
    if not targets:
        raise SystemExit(f"No fixture corpus under {FIXTURES}")
    for arbitrator_id, arb_dir in targets:
        await build_index_for(arbitrator_id, arb_dir, force=True)
    _log.info("Built %d fixture indexes in %s", len(targets), settings.rag_index_dir)


def cli() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
    asyncio.run(main())


if __name__ == "__main__":
    cli()
