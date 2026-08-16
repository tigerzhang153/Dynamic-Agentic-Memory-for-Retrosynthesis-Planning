"""
Tag Tier 1 records that reproduce a PaRoutes reference-route reaction.

Sets `in_ref_routes=True` on every knowledge-store record whose
(product, reactant-set) hashes to a reaction in PaRoutes'
ref_routes_reaction_hashes.txt, so KnowledgeStore.retrieve(exclude_ref_routes=True)
can hold the benchmark's own answers out of retrieval.

TAGGING, NOT DELETING — deliberately. Re-ingesting 514k records to drop ~1.3%
of them would make the full-corpus condition unrecoverable without a rebuild;
a payload flag keeps both conditions live in one collection, so
"held-out" (the honest headline) and "full corpus" (an upper bound showing
what perfect retrieval would buy) are a single CLI flag apart.

Run:
    python -m retro_mem.ingest.tag_ref_routes --qdrant-url http://localhost:6333

Idempotent: re-running re-tags the same records and clears the flag from any
that no longer match, so it is safe after a partial run or a fresh ingest.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rdkit import RDLogger

from qdrant_client.models import PayloadSchemaType

from retro_mem.memory.tier1 import COLLECTION, KnowledgeStore
from retro_mem.operators.reaction_hash import (
    load_reference_hashes, reaction_hash, reference_product_keys, inchikey,
)

RDLogger.DisableLog("rdApp.*")

DEFAULT_HASH_PATH = Path("data/paroutes/ref_routes_reaction_hashes.txt")


def ensure_payload_indexes(store: KnowledgeStore) -> None:
    """Index the payload fields retrieval filters on.

    Without these Qdrant scans every point to evaluate a payload filter. At
    514k records that took a filtered count past a 30s client timeout — and
    retrieve() applies exactly such a filter on every call once
    exclude_ref_routes is on, so an unindexed collection would make the
    leakage-controlled condition unusably slow rather than merely slower.
    Indexed, the same count returns in under a second.

    `source` is indexed for the same reason: _expand()'s template search has
    always passed source="retrorules", so that filter was already scanning.
    """
    for field, schema in [("in_ref_routes", PayloadSchemaType.BOOL),
                          ("source", PayloadSchemaType.KEYWORD)]:
        try:
            store._client.create_payload_index(
                collection_name=COLLECTION,
                field_name=field,
                field_schema=schema,
                wait=True,
            )
            print(f"[tag] created payload index on '{field}'")
        except Exception as exc:
            # Already-exists is the common and harmless case.
            print(f"[tag] payload index on '{field}': {str(exc)[:80]}")


def tag(store: KnowledgeStore, hash_path: Path, batch_size: int = 1000,
        dry_run: bool = False) -> dict:
    ref_hashes = load_reference_hashes(hash_path)
    product_keys = reference_product_keys(ref_hashes)
    print(f"[tag] {len(ref_hashes):,} reference reaction hashes "
          f"({len(product_keys):,} distinct products)")

    client = store._client
    scanned = 0
    matched: list[int] = []
    unmatched: list[int] = []
    started = time.time()
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION,
            limit=batch_size,
            offset=offset,
            with_payload=True,
        )
        if not points:
            break

        for point in points:
            payload = point.payload or {}
            product = payload.get("product") or ""
            reactants = payload.get("reactants") or []
            scanned += 1
            if not product or not reactants:
                continue

            # Cheap prefilter: one InChI conversion, not one per species.
            product_key = inchikey(product)
            if product_key is None or product_key not in product_keys:
                if payload.get("in_ref_routes"):
                    unmatched.append(point.id)
                continue

            h = reaction_hash(product, reactants)
            if h is not None and h in ref_hashes:
                matched.append(point.id)
            elif payload.get("in_ref_routes"):
                unmatched.append(point.id)

        if scanned % 25_000 < batch_size:
            rate = scanned / max(1e-9, time.time() - started)
            print(f"[tag] scanned {scanned:,}  matched {len(matched):,}  "
                  f"({rate:,.0f} rec/s)")

        if offset is None:
            break

    print(f"[tag] scan complete: {scanned:,} records, {len(matched):,} matches "
          f"({len(matched)/max(1,scanned):.2%}) in {time.time()-started:,.0f}s")

    if dry_run:
        print("[tag] --dry-run: no payload writes")
    else:
        for i in range(0, len(matched), batch_size):
            client.set_payload(
                collection_name=COLLECTION,
                payload={"in_ref_routes": True},
                points=matched[i:i + batch_size],
            )
        # Idempotency: clear a stale flag from anything that no longer matches.
        for i in range(0, len(unmatched), batch_size):
            client.set_payload(
                collection_name=COLLECTION,
                payload={"in_ref_routes": False},
                points=unmatched[i:i + batch_size],
            )
        print(f"[tag] wrote in_ref_routes=True on {len(matched):,} records"
              + (f", cleared {len(unmatched):,} stale flags" if unmatched else ""))
        ensure_payload_indexes(store)

    return {"scanned": scanned, "matched": len(matched), "cleared": len(unmatched)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--qdrant-url", default="http://localhost:6333")
    p.add_argument("--hash-file", default=str(DEFAULT_HASH_PATH),
                   help="PaRoutes ref_routes_reaction_hashes.txt "
                        "(python -m retro_mem.paroutes.download fetches it)")
    p.add_argument("--batch-size", type=int, default=1000)
    p.add_argument("--dry-run", action="store_true",
                   help="scan and report without writing payloads")
    args = p.parse_args()

    hash_path = Path(args.hash_file)
    if not hash_path.exists():
        raise SystemExit(
            f"[tag] {hash_path} not found — run "
            f"`python -m retro_mem.paroutes.download` first"
        )

    store = KnowledgeStore(url=args.qdrant_url)
    print(f"[tag] connected: {store.stats()}")
    tag(store, hash_path, batch_size=args.batch_size, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
