"""
Apply RetroRules SMARTS templates directly to a target molecule via RDKit's
reaction engine, instead of only surfacing them as RAG exemplar text.

RetroRules templates are ingested in retrosynthetic direction, i.e. the SMARTS
string reads "product_pattern>>reactants_pattern" (see
retro_mem/ingest/retrorules_ingest.py). Handed to RDKit's ChemicalReaction as
literal reactants>>products SMARTS, the LEFT side is therefore matched against
the target molecule and the RIGHT side generates candidate reactant sets —
exactly the retrosynthetic direction we want, with no direction-flipping
needed.

A template match is real chemistry (atom-mapped substructure rewrite), so the
candidates it produces are atom-balanced by construction. They still go
through the same verify_step() gate as LLM proposals (dedup against corpus,
leaving-group budget, etc.) — this module only generates candidates, it does
not decide whether they're admitted.
"""
from __future__ import annotations
from functools import lru_cache

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

_MAX_CANDIDATE_SETS = 5   # cap combinatorial blowup from symmetric templates
                          # (a template with several equivalent matches on a
                          # symmetric target can otherwise yield many
                          # duplicate-in-substance candidate sets)


@lru_cache(maxsize=4096)
def _compile_template(template_smarts: str):
    """Parse a RetroRules SMARTS string into a cached ChemicalReaction.
    Returns None if the string doesn't parse — callers treat that as
    'no candidates', identical to a template that simply doesn't match."""
    try:
        rxn = AllChem.ReactionFromSmarts(template_smarts)
    except Exception:
        return None
    if rxn is None:
        return None
    try:
        rxn.Initialize()
    except Exception:
        return None
    return rxn


def _mol_to_fragment_smiles(mol) -> list[str] | None:
    """Sanitize a RunReactants output mol, strip atom-map tags, and split it
    into one canonical SMILES per disconnected fragment. Returns None if the
    fragment can't be sanitized (RunReactants can emit chemically invalid
    output for ill-formed templates — treat that as no candidate, not an
    error)."""
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    try:
        smi = Chem.MolToSmiles(mol)
    except Exception:
        return None
    frags = [f for f in smi.split(".") if f]
    out = []
    for f in frags:
        m = Chem.MolFromSmiles(f)
        if m is None:
            return None
        out.append(Chem.MolToSmiles(m))
    return out


def apply_template(template_smarts: str, target_smiles: str) -> list[list[str]]:
    """Run a RetroRules template against a target molecule.

    Returns a list of candidate reactant sets (each a list of canonical
    SMILES), deduplicated and capped at _MAX_CANDIDATE_SETS. Returns [] if
    the template doesn't parse, doesn't match the target, or every match
    produces unsanitizable output.
    """
    rxn = _compile_template(template_smarts)
    if rxn is None:
        return []

    target_mol = Chem.MolFromSmiles(target_smiles)
    if target_mol is None:
        return []

    try:
        outcomes = rxn.RunReactants((target_mol,))
    except Exception:
        return []

    seen: set[frozenset] = set()
    candidates: list[list[str]] = []
    for outcome in outcomes:
        reactant_set: list[str] = []
        ok = True
        for frag_mol in outcome:
            frags = _mol_to_fragment_smiles(frag_mol)
            if frags is None:
                ok = False
                break
            reactant_set.extend(frags)
        if not ok or not reactant_set:
            continue
        key = frozenset(reactant_set)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(reactant_set)
        if len(candidates) >= _MAX_CANDIDATE_SETS:
            break

    return candidates
