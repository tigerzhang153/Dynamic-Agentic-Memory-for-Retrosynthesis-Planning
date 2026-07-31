"""
RDKit verification gate for retrosynthesis step admission.

Checks, in order of cheapness:
  1. Sanitization     — product and all reactants parse as valid molecules
  2. Null reaction    — no reactant is identical to the product
  3. Atom-count floor — reactant heavy-atom total >= product heavy-atom count
  4. Coverage (tiered) — reactant fragments must tile every product heavy atom:
       Tier 1: strict MCS (bond orders + ring membership must match) —
               identical to the original gate; substitutions, acylations,
               hydrolyses pass here.
       Tier 2: ring-relaxed MCS (bond orders must match; acyclic reactant
               atoms may map into product rings) + ring-consistency check —
               admits ring-forming condensations (acetals, ketals, aminals
               from correct precursors) that tier 1 falsely rejected.
       Tier 3: bond-order-relaxed MCS (CompareAny) + ring-consistency +
               per-reactant self-coverage floor — admits pericyclic /
               bond-reorganizing steps (Diels-Alder and friends).
     The ring-consistency check is directional: an atom that is ACYCLIC in
     the reactant may map to a ring atom in the product (ring formation is
     normal retro chemistry), but an atom that is IN A RING in the reactant
     must map to a product atom sharing at least one ring size (forbids
     5-ring -> 6-ring "expansions" and similar connectivity garbage).
  5. Leaving-group budget — excess reactant atoms within plausible bound
  6. Corpus gate      — reaction must have a precedent in the Tier-1
                        KnowledgeStore (ORD/USPTO/RetroRules). Fails open
                        when `knowledge` is omitted.

Returns (admitted: bool, outcome: str, reactants: list[str]).

Rejection-reason strings for checks 1-5 keep their original prefix verbatim
so existing log parsers ("incomplete coverage", "atom count imbalance", ...)
keep working; check 4 appends a best-effort SMILES of the uncovered atoms
after that prefix so the policy sees WHAT is missing, not just a count.
Tier-2/3 admissions are tagged in the outcome when no corpus gate is present
("ok:no_gate(tier2)") and logged otherwise, so relaxed-gate admissions can be
audited after a run.
"""
from __future__ import annotations
from typing import Optional
import logging

from rdkit import Chem
from rdkit.Chem import rdFMCS
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
_log = logging.getLogger("verify")

MAX_LEAVING_GROUP_ATOMS = 8
_MCS_TIMEOUT = 5
_TIER3_MIN_SELF_COVERAGE = 0.6   # reactant must be >=60% consumed by its MCS
                                 # under CompareAny, else treated as spectator

# Bare metals that commonly form organometallics by inserting into a C-X bond
# (R-X + M -> R-M-X: Grignard/organolithium formation, halogen-metal exchange).
# Mirrors the "Metals & metal reagents" entries in reagents.py.
_METAL_INSERTION_ELEMENTS = {"Li", "Na", "K", "Mg", "Ca", "Zn", "Fe", "Cu"}
_HALOGENS = {"F", "Cl", "Br", "I"}


# --------------------------------------------------------------------------- #
# Ring-consistency helper (directional)
# --------------------------------------------------------------------------- #
def _ring_sizes(mol, idx) -> set[int]:
    return {len(r) for r in mol.GetRingInfo().AtomRings() if idx in r}


def _placement_ring_consistent(prod_mol, reactant_mol, patt, prod_match) -> bool:
    """True if some reactant-side embedding of `patt` maps every reactant
    RING atom onto a product atom sharing at least one ring size.
    Acyclic reactant atoms are unconstrained (ring formation allowed)."""
    for r_match in reactant_mol.GetSubstructMatches(patt, uniquify=False):
        ok = True
        for q_idx in range(patt.GetNumAtoms()):
            r_sizes = _ring_sizes(reactant_mol, r_match[q_idx])
            if not r_sizes:
                continue
            if not (r_sizes & _ring_sizes(prod_mol, prod_match[q_idx])):
                ok = False
                break
        if ok:
            return True
    return False


# --------------------------------------------------------------------------- #
# Coverage (MCS tiling) — parameterized over the three tiers
# --------------------------------------------------------------------------- #
def _mcs_result(prod, reactant, bond_compare, ring_only):
    return rdFMCS.FindMCS(
        [prod, reactant],
        timeout=_MCS_TIMEOUT,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=bond_compare,
        ringMatchesRingOnly=ring_only,
        completeRingsOnly=False,
    )


def _disjoint_coverage(
    prod_mol,
    reactant_mols,
    bond_compare=rdFMCS.BondCompare.CompareOrder,
    ring_only: bool = True,
    ring_consistency: bool = False,
    min_self_coverage: float = 0.0,
):
    """Returns (prod_heavy, covered, claimed). covered == -1 signals a spectator
    reactant under the self-coverage floor (hard reject for that tier)."""
    prod_heavy = prod_mol.GetNumHeavyAtoms()
    claimed: set[int] = set()
    ordered = sorted(reactant_mols, key=lambda m: -m.GetNumHeavyAtoms())
    for r in ordered:
        res = _mcs_result(prod_mol, r, bond_compare, ring_only)
        if not res.smartsString:
            continue
        if min_self_coverage:
            self_cov = res.numAtoms / max(r.GetNumHeavyAtoms(), 1)
            if self_cov < min_self_coverage:
                return prod_heavy, -1, claimed
        patt = Chem.MolFromSmarts(res.smartsString)
        if patt is None:
            continue
        best_novel: set[int] = set()
        for match in prod_mol.GetSubstructMatches(patt, uniquify=False):
            if ring_consistency and not _placement_ring_consistent(
                prod_mol, r, patt, match
            ):
                continue
            novel = set(match) - claimed
            if len(novel) > len(best_novel):
                best_novel = novel
        claimed |= best_novel
    return prod_heavy, len(claimed), claimed


def _metal_insertion_bridge(prod_mol, reactant_mols, claimed: set[int]) -> set[int]:
    """Credit product atoms for a metal-insertion / halide-exchange step
    (R-X + M -> R-[M]-X) that no MCS tiling tier can represent, because the
    halogen's bonding PARTNER changes from a carbon in one reactant to a
    metal atom supplied by an entirely different reactant — no single
    reactant's substructure spans both sides of that new bond, so per-
    reactant MCS tiling (tiers 1-3) can never cover the halogen atom.

    Only fires for the specific shape this represents: a reactant that IS a
    bare metal atom (0 bonds, element in _METAL_INSERTION_ELEMENTS), and an
    uncovered product halogen directly bonded to that metal element in the
    product (the metal atom itself may already be claimed — a lone-atom
    reactant like [Mg] trivially self-matches under ordinary MCS tiling, so
    only the halogen is typically left uncovered), where a *different*
    reactant supplies a halogen of the matching element (the leaving group
    the metal displaced). Returns the newly-creditable atom indices (empty
    if the shape doesn't match)."""
    uncovered = set(range(prod_mol.GetNumAtoms())) - claimed
    new_credit: set[int] = set()

    bare_metal_mols = [
        m for m in reactant_mols
        if m.GetNumHeavyAtoms() == 1
        and m.GetAtomWithIdx(0).GetSymbol() in _METAL_INSERTION_ELEMENTS
    ]
    if not bare_metal_mols:
        return new_credit
    bare_metals = {m.GetAtomWithIdx(0).GetSymbol() for m in bare_metal_mols}

    other_halogens: set[str] = set()
    for m in reactant_mols:
        if m in bare_metal_mols:
            continue
        for atom in m.GetAtoms():
            if atom.GetSymbol() in _HALOGENS:
                other_halogens.add(atom.GetSymbol())
    if not other_halogens:
        return new_credit

    for idx in uncovered:
        atom = prod_mol.GetAtomWithIdx(idx)
        if atom.GetSymbol() not in _HALOGENS or atom.GetSymbol() not in other_halogens:
            continue
        if any(nbr.GetSymbol() in bare_metals for nbr in atom.GetNeighbors()):
            new_credit.add(idx)
    return new_credit


def _tiered_coverage(prod_mol, reactant_mols):
    """Run tiers 1 -> 2 -> 3 -> 4; return (passed, tier, covered, prod_heavy, claimed).
    On failure, covered/prod_heavy/claimed are the TIER-1 numbers so the
    rejection string matches the original gate's output byte-for-byte."""
    prod_heavy, covered_t1, claimed_t1 = _disjoint_coverage(
        prod_mol, reactant_mols,
        bond_compare=rdFMCS.BondCompare.CompareOrder,
        ring_only=True,
    )
    if covered_t1 >= prod_heavy:
        return True, 1, covered_t1, prod_heavy, claimed_t1

    _, covered_t2, claimed_t2 = _disjoint_coverage(
        prod_mol, reactant_mols,
        bond_compare=rdFMCS.BondCompare.CompareOrder,
        ring_only=False,
        ring_consistency=True,
    )
    if covered_t2 >= prod_heavy:
        return True, 2, covered_t2, prod_heavy, claimed_t2

    _, covered_t3, claimed_t3 = _disjoint_coverage(
        prod_mol, reactant_mols,
        bond_compare=rdFMCS.BondCompare.CompareAny,
        ring_only=False,
        ring_consistency=True,
        min_self_coverage=_TIER3_MIN_SELF_COVERAGE,
    )
    if covered_t3 >= prod_heavy:
        return True, 3, covered_t3, prod_heavy, claimed_t3

    bridge = _metal_insertion_bridge(prod_mol, reactant_mols, claimed_t3)
    if bridge:
        claimed_t4 = claimed_t3 | bridge
        covered_t4 = len(claimed_t4)
        if covered_t4 >= prod_heavy:
            return True, 4, covered_t4, prod_heavy, claimed_t4

    return False, 0, covered_t1, prod_heavy, claimed_t1


def _uncovered_fragment_smiles(prod_mol, claimed: set[int]) -> str:
    """Best-effort SMILES for the product atoms NOT tiled by any reactant —
    lets the rejection message name what's missing instead of a bare count.
    Returns "" if every atom is covered or fragment extraction fails (e.g. an
    unusual valence state RDKit can't kekulize in isolation)."""
    uncovered = sorted(set(range(prod_mol.GetNumAtoms())) - claimed)
    if not uncovered:
        return ""
    try:
        return Chem.MolFragmentToSmiles(prod_mol, atomsToUse=uncovered, canonical=True)
    except Exception:
        return ""


# --------------------------------------------------------------------------- #
# Main gate
# --------------------------------------------------------------------------- #
def verify_step(
    product_smiles: str,
    reactant_smiles: list[str],
    knowledge=None,
) -> tuple[bool, str, list[str]]:
    """Verify a proposed retrosynthetic step.

    Args:
        product_smiles:   canonical SMILES of the product being disconnected.
        reactant_smiles:  list of canonical SMILES for the proposed reactants.
        knowledge:        optional KnowledgeStore; enables corpus gate (check 6).

    Returns:
        (admitted, outcome, reactants)
    """
    # 1. Sanitization
    prod_mol = Chem.MolFromSmiles(product_smiles)
    if prod_mol is None:
        return False, f"invalid product SMILES: {product_smiles}", []

    reactant_mols = []
    for s in reactant_smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return False, f"invalid reactant SMILES: {s}", []
        reactant_mols.append(m)
    if not reactant_mols:
        return False, "no reactants provided", []

    # 2. Null reaction
    prod_canon = Chem.MolToSmiles(prod_mol)
    for m in reactant_mols:
        if Chem.MolToSmiles(m) == prod_canon:
            return False, "reactant identical to product (null reaction)", []

    # 3. Atom-count floor (mass-balance proxy; heavy atoms only)
    prod_atoms = prod_mol.GetNumHeavyAtoms()
    react_atoms = sum(m.GetNumHeavyAtoms() for m in reactant_mols)
    if react_atoms < prod_atoms:
        return False, (
            f"atom count imbalance: product has {prod_atoms} heavy atoms, "
            f"reactants total {react_atoms}"
        ), []

    # 4. Coverage — tiered (strict -> ring-relaxed -> bond-order-relaxed)
    passed, tier, covered, prod_heavy, claimed = _tiered_coverage(prod_mol, reactant_mols)
    if not passed:
        frag = _uncovered_fragment_smiles(prod_mol, claimed)
        frag_note = f" — unaccounted-for atoms form: {frag}" if frag else ""
        return False, (
            f"incomplete coverage: reactant fragments tile only {covered}/"
            f"{prod_heavy} product atoms (disconnection does not assemble target)"
            f"{frag_note}"
        ), []
    if tier > 1:
        _log.info(
            "coverage admitted at tier %d: %s >> %s",
            tier, product_smiles, reactant_smiles,
        )

    # 5. Leaving-group budget
    excess = react_atoms - prod_atoms
    if excess > MAX_LEAVING_GROUP_ATOMS:
        return False, (
            f"leaving-group budget exceeded: reactants carry {excess} atoms not "
            f"in product (max {MAX_LEAVING_GROUP_ATOMS})"
        ), []

    # 6. Corpus gate — requires knowledge store; fails open when absent
    if knowledge is None:
        _log.debug("no knowledge store supplied; admitting without corpus check")
        tag = "ok:no_gate" if tier == 1 else f"ok:no_gate(tier{tier})"
        return True, tag, list(reactant_smiles)

    from .reaction_gate import corpus_check
    admitted, outcome = corpus_check(product_smiles, reactant_smiles, knowledge)
    if not admitted:
        return False, outcome, []
    return True, outcome, list(reactant_smiles)