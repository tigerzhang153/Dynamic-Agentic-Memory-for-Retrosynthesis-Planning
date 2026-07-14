"""
Corpus-backed reaction-plausibility gate (check 6 in verify.py).

Three outcomes returned as (admitted: bool, outcome: str):
  "ok:exact"        — proposed reaction matches a stored corpus entry exactly
  "ok:substituted"  — no exact match, but reaction-FP Tanimoto ≥ threshold to
                      at least one corpus entry.  The LLM's own reactants are
                      returned unchanged; the corpus precedent substitutes for
                      the template check as the plausibility signal.
  "rejected:..."    — no corpus precedent at or above threshold

Fingerprint: RDKit structural reaction fingerprint (4096-bit ExplicitBitVect).
Candidate pool: top-`pool` hits from the existing product-Morgan-FP search in
KnowledgeStore, then re-ranked by reaction-FP Tanimoto.

NOTE: True SMARTS-template substitution (applying a corpus template to derive
correct reactants for the target product) is deferred.  "ok:substituted" means
"corpus validates the reaction TYPE; LLM reactants are admitted unchanged."
"""
from __future__ import annotations
from typing import TYPE_CHECKING

from rdkit.Chem import AllChem
from rdkit import DataStructs

if TYPE_CHECKING:
    from ..memory.tier1 import KnowledgeStore

DEFAULT_POOL = 100
DEFAULT_THRESHOLD = 0.3


def _rxn_fp(reactant_smiles: list[str], product_smiles: str):
    """Structural reaction fingerprint (4096-bit ExplicitBitVect) or None."""
    rxn_str = f"{'.'.join(reactant_smiles)}>>{product_smiles}"
    try:
        rxn = AllChem.ReactionFromSmarts(rxn_str, useSmiles=True)
        if rxn is None:
            return None
        return AllChem.CreateStructuralFingerprintForReaction(rxn)
    except Exception:
        return None


def _canon_rxn(reactant_smiles: list[str], product_smiles: str) -> str:
    """Canonical reaction SMILES: sorted reactants>>product."""
    return ".".join(sorted(reactant_smiles)) + ">>" + product_smiles


def corpus_check(
    product_smiles: str,
    reactant_smiles: list[str],
    knowledge: "KnowledgeStore",
    pool: int = DEFAULT_POOL,
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[bool, str]:
    """Check a proposed reaction against the Tier-1 corpus.

    Returns (admitted, outcome):
      (True,  "ok:exact")
      (True,  "ok:substituted (best_sim=X.XXX)")
      (False, "rejected:no_corpus_precedent (best_sim=X.XXX)")
      (False, "rejected:rxn_fp_failed")
    """
    proposed_canon = _canon_rxn(reactant_smiles, product_smiles)

    # Fetch candidate pool by product molecular similarity (existing index).
    # min_similarity=0.0 so we don't pre-filter; rerank_pool=pool for a wide net.
    candidates = knowledge.retrieve(
        product_smiles,
        top_k=pool,
        min_similarity=0.0,
        rerank_pool=pool,
    )

    # --- Step 1: exact reaction SMILES match ---
    for c in candidates:
        stored = c.get("reaction_smiles", "")
        if not stored:
            continue
        parts = stored.split(">>")
        if len(parts) == 2:
            stored_canon = _canon_rxn(parts[0].split("."), parts[1])
        else:
            stored_canon = stored
        if stored_canon == proposed_canon:
            return True, "ok:exact"

    # --- Step 2: reaction-fingerprint similarity ---
    proposed_fp = _rxn_fp(reactant_smiles, product_smiles)
    if proposed_fp is None:
        return False, "rejected:rxn_fp_failed"

    best_sim = 0.0
    for c in candidates:
        stored = c.get("reaction_smiles", "")
        if not stored:
            continue
        parts = stored.split(">>")
        if len(parts) != 2:
            continue
        cand_fp = _rxn_fp(parts[0].split("."), parts[1])
        if cand_fp is None:
            continue
        try:
            sim = DataStructs.TanimotoSimilarity(proposed_fp, cand_fp)
        except Exception:
            continue
        if sim > best_sim:
            best_sim = sim
        if best_sim >= threshold:
            break  # early exit once threshold is cleared

    if best_sim >= threshold:
        return True, f"ok:substituted (best_sim={best_sim:.3f})"
    return False, f"rejected:no_corpus_precedent (best_sim={best_sim:.3f})"
