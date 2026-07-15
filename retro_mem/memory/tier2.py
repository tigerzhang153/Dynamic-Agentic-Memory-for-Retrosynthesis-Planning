"""
Tier 2: Episodic memory store.
- Qdrant in-memory collection (no server needed for experiments)
- Morgan fingerprint → dense projection for vector similarity
- Admission gated by RDKit verify_step
- Bounded store with LRU eviction
- Dedup via canonical reaction signature hash
"""
from __future__ import annotations
import hashlib
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, SetPayloadOperation, SetPayload,
    PointIdsList, Filter, FieldCondition, MatchValue,
)

from ..operators.verify import verify_step

# Fixed random projection matrix (seed=42 → reproducible, training-free)
_FP_DIM = 2048
_PROJ_DIM = 256
_RNG = np.random.default_rng(42)
_PROJ = _RNG.standard_normal((_PROJ_DIM, _FP_DIM)).astype(np.float32)
_PROJ /= np.linalg.norm(_PROJ, axis=1, keepdims=True)

_morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=_FP_DIM)


def _morgan_fp(smiles: str) -> Optional[np.ndarray]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    arr = _morgan_gen.GetFingerprintAsNumPy(mol).astype(np.float32)
    return (_PROJ @ arr).astype(np.float32)


def _reaction_signature(product: str, reactants: list[str]) -> str:
    """Canonical dedup key: sorted canonical SMILES of all participants."""
    parts = [Chem.MolToSmiles(Chem.MolFromSmiles(product))]
    for r in reactants:
        m = Chem.MolFromSmiles(r)
        if m:
            parts.append(Chem.MolToSmiles(m))
    return hashlib.md5("|".join(sorted(parts)).encode()).hexdigest()


def _subtree_signature(root: str, steps: list[dict]) -> str:
    """Canonical dedup key for a subtree: root + sorted per-step reaction
    signatures (reuses _reaction_signature per step rather than a new scheme)."""
    root_canon = Chem.MolToSmiles(Chem.MolFromSmiles(root))
    step_sigs = [_reaction_signature(s["product"], s["reactants"]) for s in steps]
    return hashlib.md5(f"{root_canon}|{'|'.join(sorted(step_sigs))}".encode()).hexdigest()


@dataclass
class EpisodicStore:
    max_size: int = 500
    collection_name: str = "episodic"

    def __post_init__(self):
        self._client = QdrantClient(":memory:")
        self._client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=_PROJ_DIM, distance=Distance.COSINE),
        )
        self._signatures: set[str] = set()
        self._insertion_order: list[str] = []
        self._sig_to_id: dict[str, int] = {}
        self._next_id: int = 0
        self.n_admitted = 0
        self.n_rejected_verify = 0
        self.n_rejected_dedup = 0
        self.n_evicted = 0
        self.n_retrievals = 0
        self.n_hits = 0

    def admit(self, product_smiles: str, reactant_smiles: list[str],
              source_target: str = "") -> tuple[bool, str]:
        # 1. RDKit gate
        ok, reason, _ = verify_step(product_smiles, reactant_smiles)
        if not ok:
            self.n_rejected_verify += 1
            return False, f"verify failed: {reason}"

        # 2. Dedup
        sig = _reaction_signature(product_smiles, reactant_smiles)
        if sig in self._signatures:
            self.n_rejected_dedup += 1
            return False, "duplicate"

        # 3. Evict if at capacity
        if len(self._signatures) >= self.max_size:
            self._evict_oldest()

        # 4. Compute embedding
        vec = _morgan_fp(product_smiles)
        if vec is None:
            return False, "embedding failed"

        # 5. Write
        point_id = self._next_id
        self._next_id += 1
        self._client.upsert(
            collection_name=self.collection_name,
            points=[PointStruct(
                id=point_id,
                vector=vec.tolist(),
                payload={
                    "product": Chem.MolToSmiles(Chem.MolFromSmiles(product_smiles)),
                    "reactants": [
                        Chem.MolToSmiles(Chem.MolFromSmiles(r))
                        for r in reactant_smiles
                        if Chem.MolFromSmiles(r)
                    ],
                    "sig": sig,
                    "source_target": source_target,
                    "admitted_at": time.time(),
                    "solved": False,
                }
            )]
        )
        self._signatures.add(sig)
        self._insertion_order.append(sig)
        self._sig_to_id[sig] = point_id
        self.n_admitted += 1
        return True, "admitted"

    def admit_subtree(self, root_smiles: str, steps: list[dict],
                       source_target: str = "") -> tuple[bool, str]:
        """Admit a solved subtree: root molecule + ordered steps (leaves first,
        as returned by AOGraph.extract_subtree/extract_route) down to in-stock
        leaves. Each step is gated by verify_step, same as admit(). Vector is
        the root molecule's fingerprint via the same embedding path as admit()."""
        root_mol = Chem.MolFromSmiles(root_smiles)
        if root_mol is None:
            return False, "invalid root SMILES"
        if not steps:
            return False, "empty subtree"

        canon_steps = []
        for s in steps:
            ok, reason, reactants = verify_step(s["product"], s["reactants"])
            if not ok:
                self.n_rejected_verify += 1
                return False, f"verify failed on step {s['product']}: {reason}"
            canon_steps.append({
                "product": Chem.MolToSmiles(Chem.MolFromSmiles(s["product"])),
                "reactants": [Chem.MolToSmiles(Chem.MolFromSmiles(r)) for r in reactants],
                "reaction_smiles": s.get("reaction_smiles", ""),
            })

        root_canon = Chem.MolToSmiles(root_mol)
        sig = _subtree_signature(root_canon, canon_steps)
        if sig in self._signatures:
            self.n_rejected_dedup += 1
            return False, "duplicate"

        if len(self._signatures) >= self.max_size:
            self._evict_oldest()

        vec = _morgan_fp(root_canon)
        if vec is None:
            return False, "embedding failed"

        leaves = sorted(
            {r for s in canon_steps for r in s["reactants"]}
            - {s["product"] for s in canon_steps}
        )

        point_id = self._next_id
        self._next_id += 1
        self._client.upsert(
            collection_name=self.collection_name,
            points=[PointStruct(
                id=point_id,
                vector=vec.tolist(),
                payload={
                    "root": root_canon,
                    "steps": canon_steps,
                    "leaves": leaves,
                    "depth": len(canon_steps),
                    "sig": sig,
                    "source_target": source_target,
                    "admitted_at": time.time(),
                    "solved": True,
                }
            )]
        )
        self._signatures.add(sig)
        self._insertion_order.append(sig)
        self._sig_to_id[sig] = point_id
        self.n_admitted += 1
        return True, "admitted"

    def _evict_oldest(self):
        if not self._insertion_order:
            return
        oldest_sig = self._insertion_order.pop(0)
        point_id = self._sig_to_id.pop(oldest_sig, None)
        self._signatures.discard(oldest_sig)
        if point_id is not None:
            self._client.delete(
                collection_name=self.collection_name,
                points_selector=[point_id]
            )
        self.n_evicted += 1

    def retrieve(self, query_smiles: str, top_k: int = 3,
                 prefer_solved: bool = True) -> list[dict]:
        self.n_retrievals += 1
        vec = _morgan_fp(query_smiles)
        if vec is None:
            return []

        if prefer_solved:
            solved_filter = Filter(
                must=[FieldCondition(key="solved", match=MatchValue(value=True))]
            )
            results = self._client.query_points(
                collection_name=self.collection_name,
                query=vec.tolist(),
                query_filter=solved_filter,
                limit=top_k,
                with_payload=True,
            ).points
            if results:
                self.n_hits += 1
                return [r.payload for r in results]

        results = self._client.query_points(
            collection_name=self.collection_name,
            query=vec.tolist(),
            limit=top_k,
            with_payload=True,
        ).points
        if results:
            self.n_hits += 1
        return [r.payload for r in results]

    def mark_solved(self, product_smiles: str, reactant_smiles: list[str]) -> bool:
        """Mark a reaction as part of a successful route."""
        prod = Chem.MolFromSmiles(product_smiles)
        if prod is None:
            return False
        sig = _reaction_signature(product_smiles, reactant_smiles)
        point_id = self._sig_to_id.get(sig)
        if point_id is None:
            return False
        self._client.set_payload(
            collection_name=self.collection_name,
            payload={"solved": True},
            points=[point_id],
        )
        return True

    def metrics(self) -> dict:
        return {
            "store_size": len(self._signatures),
            "admitted": self.n_admitted,
            "rejected_verify": self.n_rejected_verify,
            "rejected_dedup": self.n_rejected_dedup,
            "evicted": self.n_evicted,
            "retrievals": self.n_retrievals,
            "hits": self.n_hits,
            "hit_rate": self.n_hits / max(1, self.n_retrievals),
        }