"""
Tier 1: Static knowledge store — curated reactions from ORD, USPTO, RetroRules.
- Loaded once at startup from pre-ingested data
- Morgan fingerprint → dense projection for vector similarity (same as Tier 2)
- Read-only during search (no admission/eviction)
- On-disk Qdrant for persistence across runs
- Source-filtered retrieval (query a single source or all)
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue,
)

_FP_DIM = 2048
_PROJ_DIM = 256
_RNG = np.random.default_rng(42)
_PROJ = _RNG.standard_normal((_PROJ_DIM, _FP_DIM)).astype(np.float32)
_PROJ /= np.linalg.norm(_PROJ, axis=1, keepdims=True)

_morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=_FP_DIM)

COLLECTION = "tier1_knowledge"

import re
_ATOM_MAP_RE = re.compile(r":\d+]")
_SMARTS_ATOM_RE = re.compile(r"\[([A-Z][a-z]?)[^]]*\]")


def _smarts_to_smiles(s: str) -> str:
    """Best-effort conversion of SMARTS to SMILES for fingerprinting.
    Strips atom maps, query features, and outer parens."""
    s = _ATOM_MAP_RE.sub("]", s)
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
    s = _SMARTS_ATOM_RE.sub(lambda m: m.group(1), s)
    return s


def _mol_from_any(s: str):
    """Try SMILES, then SMARTS→SMILES conversion, then per-component."""
    mol = Chem.MolFromSmiles(s)
    if mol is not None:
        return mol
    converted = _smarts_to_smiles(s)
    mol = Chem.MolFromSmiles(converted)
    if mol is not None:
        return mol
    parts = converted.split(".")
    if len(parts) > 1:
        parts.sort(key=len, reverse=True)
        for part in parts:
            mol = Chem.MolFromSmiles(part)
            if mol is not None:
                return mol
    return None


def _morgan_fp(smiles: str) -> Optional[np.ndarray]:
    mol = _mol_from_any(smiles)
    if mol is None:
        return None
    try:
        arr = _morgan_gen.GetFingerprintAsNumPy(mol).astype(np.float32)
    except Exception:
        return None
    return (_PROJ @ arr).astype(np.float32)


@dataclass
class ReactionRecord:
    product_smiles: str
    reactant_smiles: list[str]
    source: str                        # "ord" | "uspto" | "retrorules"
    reaction_smiles: str = ""
    template_smarts: str = ""          # RetroRules SMARTS
    reaction_class: str = ""
    conditions: str = ""
    yield_pct: float = -1.0
    metadata: dict = field(default_factory=dict)


class KnowledgeStore:
    def __init__(self, persist_dir: Optional[str] = None):
        if persist_dir:
            self._persist_dir = Path(persist_dir)
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(self._persist_dir / "qdrant"))
        else:
            self._persist_dir = None
            self._client = QdrantClient(":memory:")

        if not self._client.collection_exists(COLLECTION):
            self._client.create_collection(
                collection_name=COLLECTION,
                vectors_config=VectorParams(size=_PROJ_DIM, distance=Distance.COSINE),
            )

        self._next_id = self._current_count()

    def _current_count(self) -> int:
        try:
            info = self._client.get_collection(COLLECTION)
            return info.points_count or 0
        except Exception:
            return 0

    def ingest(self, records: Iterator[ReactionRecord], batch_size: int = 512) -> int:
        """Bulk-load reaction records. Returns number successfully ingested."""
        ingested = 0
        batch: list[PointStruct] = []

        for rec in records:
            vec = _morgan_fp(rec.product_smiles)
            if vec is None:
                continue

            canon_product = Chem.MolToSmiles(Chem.MolFromSmiles(rec.product_smiles)) \
                if Chem.MolFromSmiles(rec.product_smiles) else rec.product_smiles

            canon_reactants = []
            for r in rec.reactant_smiles:
                m = Chem.MolFromSmiles(r)
                canon_reactants.append(Chem.MolToSmiles(m) if m else r)

            payload = {
                "product": canon_product,
                "reactants": canon_reactants,
                "source": rec.source,
                "reaction_smiles": rec.reaction_smiles,
                "template_smarts": rec.template_smarts,
                "reaction_class": rec.reaction_class,
                "conditions": rec.conditions,
                "yield_pct": rec.yield_pct,
                "metadata": rec.metadata,
            }

            batch.append(PointStruct(
                id=self._next_id,
                vector=vec.tolist(),
                payload=payload,
            ))
            self._next_id += 1

            if len(batch) >= batch_size:
                self._client.upsert(collection_name=COLLECTION, points=batch)
                ingested += len(batch)
                batch = []

        if batch:
            self._client.upsert(collection_name=COLLECTION, points=batch)
            ingested += len(batch)

        return ingested

    def retrieve(
        self,
        query_smiles: str,
        top_k: int = 5,
        source: Optional[str] = None,
        min_similarity: float = 0.3,
        rerank_pool: int = 20,
    ) -> list[dict]:
        vec = _morgan_fp(query_smiles)
        if vec is None:
            return []

        query_filter = None
        if source:
            query_filter = Filter(must=[
                FieldCondition(key="source", match=MatchValue(value=source))
            ])

        # Coarse retrieval: fetch a larger pool from Qdrant
        results = self._client.query_points(
            collection_name=COLLECTION,
            query=vec.tolist(),
            query_filter=query_filter,
            limit=rerank_pool,
            with_payload=True,
        ).points

        if not results:
            return []

        # Re-rank by full Tanimoto similarity on unprojected fingerprints
        query_mol = _mol_from_any(query_smiles)
        if query_mol is None:
            return [r.payload for r in results[:top_k]]

        query_fp = _morgan_gen.GetFingerprint(query_mol)

        scored = []
        for r in results:
            hit_mol = _mol_from_any(r.payload.get("product", ""))
            if hit_mol is None:
                continue
            try:
                hit_fp = _morgan_gen.GetFingerprint(hit_mol)
                tanimoto = DataStructs.TanimotoSimilarity(query_fp, hit_fp)
            except Exception:
                continue
            if tanimoto >= min_similarity:
                r.payload["tanimoto"] = round(tanimoto, 3)
                scored.append((tanimoto, r.payload))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [payload for _, payload in scored[:top_k]]

    def stats(self) -> dict:
        info = self._client.get_collection(COLLECTION)
        return {
            "total_records": info.points_count,
            "persist_dir": str(self._persist_dir) if self._persist_dir else None,
        }
