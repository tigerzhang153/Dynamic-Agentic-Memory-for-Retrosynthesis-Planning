"""
Build the Tier 1 knowledge store from raw data sources.

Usage:
    python -m retro_mem.ingest.build_tier1 \
        --ord    data/ord/ \
        --uspto  data/uspto_enriched/ \
        --retrorules data/retrorules/ \
        --output data/tier1_store

At least one source must be provided. The output directory will contain
the Qdrant on-disk index ready for KnowledgeStore to load.
"""
from __future__ import annotations
import argparse
import sys
import time

from ..memory.tier1 import KnowledgeStore
from .ord_ingest import iter_ord_records
from .uspto_ingest import iter_uspto_records
from .retrorules_ingest import iter_retrorules_records


def build(
    ord_path: str | None = None,
    uspto_path: str | None = None,
    retrorules_path: str | None = None,
    output_dir: str = "data/tier1_store",
) -> KnowledgeStore:
    store = KnowledgeStore(persist_dir=output_dir)

    if ord_path:
        print(f"[tier1] Ingesting ORD from {ord_path} ...")
        t0 = time.time()
        try:
            n = store.ingest(iter_ord_records(ord_path))
            print(f"[tier1] ORD: {n} reactions ingested in {time.time()-t0:.1f}s")
        except ImportError as e:
            print(f"[tier1] ORD skipped: {e}")

    if uspto_path:
        print(f"[tier1] Ingesting USPTO from {uspto_path} ...")
        t0 = time.time()
        n = store.ingest(iter_uspto_records(uspto_path))
        print(f"[tier1] USPTO: {n} reactions ingested in {time.time()-t0:.1f}s")

    if retrorules_path:
        print(f"[tier1] Ingesting RetroRules from {retrorules_path} ...")
        t0 = time.time()
        n = store.ingest(iter_retrorules_records(retrorules_path))
        print(f"[tier1] RetroRules: {n} templates ingested in {time.time()-t0:.1f}s")

    print(f"[tier1] Store stats: {store.stats()}")
    return store


def main():
    parser = argparse.ArgumentParser(description="Build Tier 1 knowledge store")
    parser.add_argument("--ord", help="Path to ORD data (file or directory)")
    parser.add_argument("--uspto", help="Path to USPTO LLM-enriched data")
    parser.add_argument("--retrorules", help="Path to RetroRules 2026 TEM data")
    parser.add_argument("--output", default="data/tier1_store",
                        help="Output directory for the knowledge store")
    args = parser.parse_args()

    if not any([args.ord, args.uspto, args.retrorules]):
        parser.error("At least one data source (--ord, --uspto, --retrorules) is required")

    build(
        ord_path=args.ord,
        uspto_path=args.uspto,
        retrorules_path=args.retrorules,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
