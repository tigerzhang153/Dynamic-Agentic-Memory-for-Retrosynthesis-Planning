"""One-off migration: copy the existing local on-disk Tier 1 Qdrant store
(embedded/local mode, data/tier1_store — the mode Qdrant itself warns against
above ~20K points) into a real Qdrant server (e.g. the docker-compose.yml
service in the repo root), preserving ids, vectors, and payloads exactly.

Usage (with the docker-compose service running: `docker compose up -d`):
    python retro_mem/ingest/migrate_tier1_to_docker.py \
        --persist-dir data/tier1_store --url http://localhost:6333

After migrating, point KnowledgeStore at the server instead of persist_dir:
    KnowledgeStore(url="http://localhost:6333")
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, PointStruct
from qdrant_client.http.exceptions import ResponseHandlingException

COLLECTION = "tier1_knowledge"

# Default qdrant-client HTTP timeout (5s) is too short for 512-vector upsert
# batches over Docker Desktop's virtualized networking on macOS — a request
# that succeeds server-side can still blow the client's wait and crash the
# whole migration (observed: client timeout, server point count kept
# climbing past the last logged batch). Raise the timeout and retry
# transient timeouts instead of aborting.
_CLIENT_TIMEOUT = 120
_MAX_RETRIES = 5


def _upsert_with_retry(client: QdrantClient, points: list[PointStruct]) -> None:
    for attempt in range(_MAX_RETRIES):
        try:
            client.upsert(collection_name=COLLECTION, points=points)
            return
        except ResponseHandlingException as e:
            if attempt == _MAX_RETRIES - 1:
                raise
            wait = 2 ** attempt
            print(f"[migrate] upsert timed out ({e}), retrying in {wait}s "
                  f"(attempt {attempt + 1}/{_MAX_RETRIES})")
            time.sleep(wait)


def migrate(persist_dir: str, url: str, batch_size: int = 512) -> int:
    src = QdrantClient(path=str(Path(persist_dir) / "qdrant"))
    dst = QdrantClient(url=url, timeout=_CLIENT_TIMEOUT)

    info = src.get_collection(COLLECTION)
    total = info.points_count or 0
    vectors_config = info.config.params.vectors
    print(f"[migrate] source '{persist_dir}' has {total} points in '{COLLECTION}'")

    if dst.collection_exists(COLLECTION):
        existing = dst.get_collection(COLLECTION).points_count or 0
        if existing:
            print(f"[migrate] target already has {existing} points in '{COLLECTION}' — "
                  f"upserts below will overwrite by id, safe to re-run/resume.")
    else:
        dst.create_collection(collection_name=COLLECTION, vectors_config=vectors_config)
        print(f"[migrate] created '{COLLECTION}' on target with matching vector config")

    migrated = 0
    offset = None
    while True:
        points, offset = src.scroll(
            collection_name=COLLECTION,
            limit=batch_size,
            offset=offset,
            with_vectors=True,
            with_payload=True,
        )
        if not points:
            break

        _upsert_with_retry(
            dst,
            [PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points],
        )
        migrated += len(points)
        print(f"[migrate] {migrated}/{total}")

        if offset is None:
            break

    print(f"[migrate] done: {migrated} points migrated to {url}")
    return migrated


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--persist-dir", default="data/tier1_store",
                    help="existing local on-disk Qdrant store to migrate from")
    p.add_argument("--url", default="http://localhost:6333",
                    help="target Qdrant server (docker-compose default)")
    p.add_argument("--batch-size", type=int, default=512)
    args = p.parse_args()
    migrate(args.persist_dir, args.url, args.batch_size)
