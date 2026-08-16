"""
Reactant resolver: chemical name → canonical SMILES.

Pipeline (resolve_species):
  1. Direct SMILES (MolFromSmiles succeeds) → canonicalize.
  2. REAGENT_FORMULAS dict (condensed formula lookup).
  3. OPSIN (py2opsin) — offline, fast, needs JRE on PATH.
  4. PubChem (pubchempy) — online fallback.
Always round-trips through MolFromSmiles → MolToSmiles.
"""
from __future__ import annotations
from typing import Optional
from rdkit import Chem

from ..reagents import REAGENT_FORMULAS
from ..operators.sanitize_smiles import sanitize_smiles


def _canonicalize(smiles: str) -> Optional[str]:
    # See tree.node.canonicalize's identical guard: RDKit treats internal
    # whitespace as a "SMILES<space>Name" pair and silently parses only the
    # part before the space — a malformed LLM reactant like
    # "CCCCC COc1ccc(C(=O)O)cc1" would otherwise "resolve" to bare pentane
    # instead of failing, planting a phantom node in the graph.
    if any(c.isspace() for c in smiles):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def _resolve_opsin(name: str) -> Optional[str]:
    """Convert chemical name to SMILES via OPSIN (offline, fast, needs JRE)."""
    import warnings
    try:
        from py2opsin import py2opsin
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = py2opsin(name)
        if result and isinstance(result, str) and result.strip():
            return result.strip()
    except Exception:
        pass
    return None


def _resolve_pubchem(name: str) -> Optional[str]:
    """Convert chemical name to SMILES via PubChem API (online, slower)."""
    try:
        import pubchempy as pcp
        compounds = pcp.get_compounds(name, "name")
        if compounds:
            return compounds[0].connectivity_smiles
    except Exception:
        pass
    return None


def resolve_species(identifier: str) -> Optional[str]:
    """Resolve any chemical identifier to canonical SMILES.

    Tries in order:
      1. Direct SMILES parse.
      2. REAGENT_FORMULAS dict (SOCl2, KF, Br2, …).
      3. OPSIN (IUPAC/common names, offline).
      4. PubChem (online fallback).

    Returns canonical SMILES or None.
    """
    identifier = identifier.strip()
    if not identifier:
        return None

    canon = _canonicalize(identifier)
    if canon is not None:
        return canon

    if identifier in REAGENT_FORMULAS:
        return _canonicalize(REAGENT_FORMULAS[identifier])

    # Same shorthand/bare-hydrogen fixer applied to the product field in
    # loop_mistral._integrate_steps — reactant strings previously skipped it
    # entirely and went straight to OPSIN/PubChem, so formula-style mistakes
    # ('O=CH2', 'O=CHCl', a bare '(H)' branch) that ARE mechanically fixable
    # fell through to an "unresolvable name" lookup that could never succeed.
    # Tried after REAGENT_FORMULAS so that dict's curated entries (e.g. the
    # ionic '[Na+].[OH-]' for NaOH) win over sanitize_smiles's cruder
    # covalent fallback for the same identifier.
    sanitized = sanitize_smiles(identifier)
    if sanitized != identifier:
        canon = _canonicalize(sanitized)
        if canon is not None:
            return canon

    smiles = _resolve_opsin(identifier)
    if smiles is not None:
        return _canonicalize(smiles)

    smiles = _resolve_pubchem(identifier)
    if smiles is not None:
        return _canonicalize(smiles)

    return None


def resolve_reactant(name_or_smiles: str, mode: str = "smiles") -> Optional[str]:
    """Resolve a reactant identifier to canonical SMILES.

    Args:
        name_or_smiles: either a SMILES string or a chemical name,
                        depending on mode.
        mode: "smiles" — input is SMILES, just canonicalize.
              "name"   — input is a chemical name, resolve via OPSIN → PubChem.

    Returns:
        Canonical SMILES string, or None if resolution fails.
        None means the caller should reject this reactant cleanly
        without consuming a retry/iteration.
    """
    name_or_smiles = name_or_smiles.strip()
    if not name_or_smiles:
        return None

    if mode == "smiles":
        return resolve_species(name_or_smiles)

    # Name mode: full pipeline
    return resolve_species(name_or_smiles)


def resolve_reactants(
    reactants: list[str], mode: str = "smiles"
) -> tuple[list[str], list[str]]:
    """Resolve a list of reactant identifiers.

    Returns:
        (resolved, failed) where resolved is canonical SMILES for successes
        and failed is the original strings that couldn't be resolved.
    """
    resolved = []
    failed = []
    for r in reactants:
        canon = resolve_reactant(r, mode=mode)
        if canon is not None:
            resolved.append(canon)
        else:
            failed.append(r)
    return resolved, failed
