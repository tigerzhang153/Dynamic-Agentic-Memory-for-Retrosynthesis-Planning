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
       Tier 4: metal-insertion bridge (_metal_insertion_bridge) — admits
               R-X + M -> R-[M]-X, where the halogen's bonding partner
               changes from a carbon in one reactant to a bare-metal atom
               supplied by a different reactant, a shape no per-reactant
               MCS match can span.
       Tier 5: cross-reactant bond bridge (_cross_reactant_bond_bridge) —
               generalizes tier 4 to any new bond between two atoms
               independently supplied by two different reactants (O-/N-
               alkylation, alkyl/aryl halide couplings, ...), where each
               reactant's own MCS match can tile up to its side of the new
               bond but never the atom on the OTHER reactant's side.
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
import itertools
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
_NUCLEOPHILE_ELEMENTS = {"N", "O", "S"}   # heteroatoms whose anionic/protic
                                            # form is a plausible nucleophile
                                            # in an addition-type new bond
                                            # (see _cross_reactant_bond_bridge)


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


_MAX_MATCHES_PER_REACTANT = 6    # cap candidate embeddings kept per reactant
                                  # before the joint search below — bounds
                                  # the combinatorial blowup on highly
                                  # symmetric molecules (e.g. many equivalent
                                  # aromatic-ring embeddings).
_MAX_COVERAGE_COMBOS = 2000       # hard cap on assignments exhaustively
                                  # tried before falling back to greedy.


def _best_joint_coverage(
    candidates: list[list[frozenset[int]]], prod_heavy: int
) -> set[int]:
    """Search assignments of (at most) one candidate match per reactant to
    maximize the union of covered product atoms, short-circuiting once full
    coverage is found.

    A fixed processing order that lets each reactant greedily claim its own
    best-novel match against whatever prior reactants already claimed is
    order-dependent: when two reactants have overlapping candidate
    embeddings (e.g. one reactant's MCS pattern can equally match either of
    two locations in the product, but a second reactant's pattern only
    matches one of those two), the reactant processed first can grab the
    location the other one actually needed, permanently blocking full
    coverage even though a correct joint assignment exists. That was
    surfacing as false 'incomplete coverage' rejections of otherwise-valid
    disconnections. Exhaustively searching combinations (bounded by the caps
    above, with a greedy fallback beyond them — real disconnections rarely
    have more than a handful of reactants with a handful of symmetric
    embeddings each) finds that assignment instead of committing to
    whichever one is encountered first.
    """
    trimmed = [c[:_MAX_MATCHES_PER_REACTANT] for c in candidates]
    n_combos = 1
    for c in trimmed:
        n_combos *= max(len(c), 1)
        if n_combos > _MAX_COVERAGE_COMBOS:
            return _greedy_coverage(candidates)

    options = [c if c else [frozenset()] for c in trimmed]
    best: set[int] = set()
    for combo in itertools.product(*options):
        union: set[int] = set()
        for atoms in combo:
            union |= atoms
        if len(union) > len(best):
            best = union
            if len(best) >= prod_heavy:
                break
    return best


def _greedy_coverage(candidates: list[list[frozenset[int]]]) -> set[int]:
    """Fixed-order greedy fallback for when the joint search space (see
    _best_joint_coverage) is too large to exhaust cheaply — each reactant,
    in the given order, claims whichever of its own candidate matches adds
    the most atoms not already claimed by an earlier reactant. This is the
    algorithm _disjoint_coverage used exclusively before the joint search
    was added."""
    claimed: set[int] = set()
    for matches in candidates:
        best_novel: set[int] = set()
        for atoms in matches:
            novel = atoms - claimed
            if len(novel) > len(best_novel):
                best_novel = novel
        claimed |= best_novel
    return claimed


def _joint_coverage_with_attribution(
    candidates: list[list[frozenset[int]]], prod_heavy: int
) -> tuple[set[int], list[frozenset[int]]]:
    """Same search as _best_joint_coverage, but ALSO returns which specific
    atoms each candidate list (reactant) contributed to the winning
    assignment — needed by _cross_reactant_bond_bridge to attribute a
    claimed product atom back to the reactant responsible for it.

    Kept as a separate function rather than changing _best_joint_coverage's
    return shape: that function (and _greedy_coverage) are asserted on
    directly by TestCoverageJointSearch as returning a bare set, and this
    keeps that tested contract untouched. Produces numerically identical
    unions to _best_joint_coverage/_greedy_coverage — same combinatorial
    search, same tie-breaking (first-encountered wins) — so tier pass/fail
    behavior is unaffected; this only adds bookkeeping."""
    trimmed = [c[:_MAX_MATCHES_PER_REACTANT] for c in candidates]
    n_combos = 1
    for c in trimmed:
        n_combos *= max(len(c), 1)
        if n_combos > _MAX_COVERAGE_COMBOS:
            return _greedy_coverage_with_attribution(candidates)

    options = [c if c else [frozenset()] for c in trimmed]
    best: set[int] = set()
    best_combo: tuple[frozenset[int], ...] = tuple(frozenset() for _ in options)
    for combo in itertools.product(*options):
        union: set[int] = set()
        for atoms in combo:
            union |= atoms
        if len(union) > len(best):
            best = union
            best_combo = combo
            if len(best) >= prod_heavy:
                break
    return best, list(best_combo)


def _greedy_coverage_with_attribution(
    candidates: list[list[frozenset[int]]],
) -> tuple[set[int], list[frozenset[int]]]:
    """Attribution-tracking counterpart to _greedy_coverage — see
    _joint_coverage_with_attribution's docstring for why this is a separate
    function rather than a change to the tested _greedy_coverage."""
    claimed: set[int] = set()
    per_reactant: list[frozenset[int]] = []
    for matches in candidates:
        best_atoms: frozenset[int] = frozenset()
        best_novel_size = 0
        for atoms in matches:
            novel = len(atoms - claimed)
            if novel > best_novel_size:
                best_novel_size = novel
                best_atoms = atoms
        claimed |= best_atoms
        per_reactant.append(best_atoms)
    return claimed, per_reactant


def _disjoint_coverage(
    prod_mol,
    reactant_mols,
    bond_compare=rdFMCS.BondCompare.CompareOrder,
    ring_only: bool = True,
    ring_consistency: bool = False,
    min_self_coverage: float = 0.0,
):
    """Returns (prod_heavy, covered, claimed, ordered, per_reactant_claims).
    covered == -1 signals a spectator reactant under the self-coverage floor
    (hard reject for that tier) — claimed is still the best joint coverage
    found among the OTHER reactants' candidates (used by the tier-4
    metal-insertion bridge). ordered is reactant_mols sorted by descending
    heavy-atom count (the order per_reactant_claims corresponds to);
    per_reactant_claims[i] is the specific product-atom set ordered[i] was
    credited with in the winning assignment — used by
    _cross_reactant_bond_bridge (tier 5) to attribute a claimed atom back to
    the reactant responsible for it."""
    prod_heavy = prod_mol.GetNumHeavyAtoms()
    ordered = sorted(reactant_mols, key=lambda m: -m.GetNumHeavyAtoms())

    candidates: list[list[frozenset[int]]] = []
    spectator = False
    for r in ordered:
        res = _mcs_result(prod_mol, r, bond_compare, ring_only)
        if not res.smartsString:
            candidates.append([])
            continue
        if min_self_coverage:
            self_cov = res.numAtoms / max(r.GetNumHeavyAtoms(), 1)
            if self_cov < min_self_coverage:
                spectator = True
                candidates.append([])
                continue
        patt = Chem.MolFromSmarts(res.smartsString)
        if patt is None:
            candidates.append([])
            continue
        matches: set[frozenset[int]] = set()
        for match in prod_mol.GetSubstructMatches(patt, uniquify=False):
            if ring_consistency and not _placement_ring_consistent(
                prod_mol, r, patt, match
            ):
                continue
            matches.add(frozenset(match))
        candidates.append(list(matches))

    claimed, per_reactant_claims = _joint_coverage_with_attribution(candidates, prod_heavy)
    if spectator:
        return prod_heavy, -1, claimed, ordered, per_reactant_claims
    return prod_heavy, len(claimed), claimed, ordered, per_reactant_claims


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


def _cross_reactant_bond_bridge(
    prod_mol, ordered_reactants: list, per_reactant_claims: list[frozenset[int]]
) -> set[int]:
    """Credit product atoms that sit exactly at a NEWLY FORMED bond between
    two atoms independently supplied by two DIFFERENT reactants — e.g. a
    Williamson ether (one reactant's terminal O(-) + another reactant's
    C-Cl -> new C-O bond), or an N-alkylation. Per-reactant MCS tiling
    (tiers 1-3) matches each reactant as one contiguous substructure against
    the product; the two endpoints of a newly formed bond belong to
    different reactants, and neither reactant's own molecule has that bond
    yet, so this exact position can fall outside EVERY reactant's own MCS
    match even though both endpoint atoms trivially exist somewhere.

    Verified directly against a real false rejection: the objectively
    correct reactant pair for
      COc1ccc(F)c(-c2ccc(COc3cccc(C(CC(=O)O)C4CC4)c3)nc2CC(C)(C)C)c1
    (phenoxide + benzylic chloride) was rejected 34/36, with exactly the
    bridging ether O and its neighboring CH2 left uncovered — despite
    rdFMCS independently finding a 20/21-atom match for the phenoxide
    reactant (missing only its own terminal O) and a 14/14-atom match for
    the benzyl chloride reactant (missing only the leaving Cl). Both
    endpoints exist in full in their respective reactants; summing two
    SEPARATE contiguous MCS matches just can't reach either one. Generalizes
    _metal_insertion_bridge (bare-metal + halogen only) to this much more
    common shape.

    Deliberately narrow, to avoid loosening the gate into false ADMITS on a
    correctness-critical, shared component. An uncovered product atom U is
    credited only when:
      (a) U is adjacent, in the PRODUCT graph, to an atom already claimed by
          some reactant — anchors U to a real match boundary rather than a
          floating, unrelated atom (a floating uncovered atom means the
          disconnection is genuinely missing a fragment, not that this
          bridge shape applies);
      (b) a DIFFERENT reactant (not the one whose claim includes that
          anchor neighbor) supplies a same-element atom matching ONE of two
          narrow, structurally distinctive shapes:
            - ADDITION: a heteroatom nucleophile (N/O/S) with an open
              valence slot (fewer heavy-atom bonds than U has in the
              product) AND anionic or bearing an implicit H (a genuine
              nucleophile signature — not just any low-degree heteroatom,
              which would be common enough elsewhere to false-admit
              unrelated missing fragments);
            - SUBSTITUTION: an atom with the SAME degree as U, one of whose
              bonds is to a halogen (an unambiguous leaving-group marker —
              covers alkyl/aryl halide couplings, Williamson ether, and
              N-alkylation, without needing to enumerate every possible
              leaving group).
    This only ever adds atoms not already in `claimed`, so it can never
    un-claim or override anything tiers 1-3 established; each atom is
    credited from at most one match (first qualifying reactant wins).

    Known limitation: does not recognize leaving groups other than halogens
    (e.g. boronic esters in Suzuki couplings, sulfonates, diazonium) — those
    remain unfixed by this tier. Not a substitute for verifying against a
    broad regression set before trusting it in place of a false rejection."""
    claimed = set().union(*per_reactant_claims) if per_reactant_claims else set()
    uncovered = set(range(prod_mol.GetNumAtoms())) - claimed
    new_credit: set[int] = set()

    for idx in sorted(uncovered):
        atom = prod_mol.GetAtomWithIdx(idx)
        anchor_reactant_idxs = {
            i for i, claim in enumerate(per_reactant_claims)
            if any(nbr.GetIdx() in claim for nbr in atom.GetNeighbors())
        }
        if not anchor_reactant_idxs:
            continue

        elem = atom.GetSymbol()
        u_degree = atom.GetDegree()
        credited = False
        for i, r in enumerate(ordered_reactants):
            if i in anchor_reactant_idxs:
                continue
            for r_atom in r.GetAtoms():
                if r_atom.GetSymbol() != elem:
                    continue
                r_degree = r_atom.GetDegree()
                if (
                    elem in _NUCLEOPHILE_ELEMENTS
                    and r_degree < u_degree
                    and (r_atom.GetFormalCharge() < 0 or r_atom.GetTotalNumHs() > 0)
                ):
                    credited = True
                    break
                if r_degree == u_degree and any(
                    nbr.GetSymbol() in _HALOGENS for nbr in r_atom.GetNeighbors()
                ):
                    credited = True
                    break
            if credited:
                new_credit.add(idx)
                break

    return new_credit


_MAX_DONOR_HEAVY_ATOMS = 5     # SOCl2=4, POCl3=5, Br2/I2=2, NaF=2 — the size
                                # range of a genuine single-atom donor reagent.
_MAX_BRIDGED_PER_DONOR = 2     # a 4-atom reagent must not be able to explain
                                # away a whole missing fragment.
# Elements a small reagent plausibly donates as an isolated atom. CARBON IS
# DELIBERATELY EXCLUDED: skeleton carbons must come from a real fragment that
# MCS-matches, and crediting stray uncovered carbons is exactly where this
# bridge would start producing false ADMITS.
_DONATABLE_ELEMENTS = {"F", "Cl", "Br", "I", "O", "N", "S", "P", "B"}


def _small_donor_bridge(prod_mol, reactant_mols, claimed: set[int]) -> set[int]:
    """Credit an uncovered product atom that a small reagent in the reactant
    list plainly donates, but whose MCS match landed somewhere else.

    rdFMCS maximizes MATCHED ATOM COUNT, so a small donor matches whichever
    region of the product is largest rather than the region it reacts at.
    When the product contains a decoy motif resembling the reagent, the
    reagent's whole match is consumed there and the atom it actually donates
    is left uncovered — a false rejection of correct chemistry.

    Reproduced directly: SOCl2 (O=S(Cl)Cl) against a product containing a
    sulfone matches `[#8]=[#16]` (2 atoms) instead of `[#17]` (1 atom), so
    acid -> acid chloride FAILS on CS(=O)(=O)CC(=O)Cl and CCS(=O)(=O)CCC(=O)Cl
    while passing on CC(=O)Cl, CCCC(=O)Cl and O=[N+]([O-])CC(=O)Cl. That
    disconnection is the worked GOOD example in prompts.coverage_rule(), so
    the policy was being punished for following its own instructions — and
    then burning repeat budget re-proposing it. Generalizes beyond SOCl2 to
    any donor with a decoy motif (POCl3 with phosphonates, Br2 with an
    existing bromide, ...).

    Kept narrow in the same spirit as _metal_insertion_bridge and
    _cross_reactant_bond_bridge, since this gate is correctness-critical. An
    uncovered atom U is credited only when ALL of:
      (a) U's element is in _DONATABLE_ELEMENTS (never carbon);
      (b) U is adjacent IN THE PRODUCT to an already-claimed atom — anchoring
          it to a real match boundary, so a free-floating missing fragment
          (which means the disconnection is genuinely wrong) is not credited;
      (c) some reactant of at most _MAX_DONOR_HEAVY_ATOMS heavy atoms
          actually contains an unspent atom of that element;
      (d) that reactant has not already bridged _MAX_BRIDGED_PER_DONOR atoms.
    Anchoring uses the ORIGINAL claimed set, never atoms credited by this
    pass, so credits cannot chain outward from one another.
    """
    uncovered = set(range(prod_mol.GetNumAtoms())) - claimed
    if not uncovered:
        return set()

    available: dict[int, dict[str, int]] = {}
    budget: dict[int, int] = {}
    for i, mol in enumerate(reactant_mols):
        if mol.GetNumHeavyAtoms() > _MAX_DONOR_HEAVY_ATOMS:
            continue
        counts: dict[str, int] = {}
        for atom in mol.GetAtoms():
            symbol = atom.GetSymbol()
            if symbol in _DONATABLE_ELEMENTS:
                counts[symbol] = counts.get(symbol, 0) + 1
        if counts:
            available[i] = counts
            budget[i] = _MAX_BRIDGED_PER_DONOR
    if not available:
        return set()

    new_credit: set[int] = set()
    for idx in sorted(uncovered):
        atom = prod_mol.GetAtomWithIdx(idx)
        symbol = atom.GetSymbol()
        if symbol not in _DONATABLE_ELEMENTS:
            continue
        if not any(nbr.GetIdx() in claimed for nbr in atom.GetNeighbors()):
            continue
        for i, counts in available.items():
            if budget[i] <= 0 or counts.get(symbol, 0) <= 0:
                continue
            counts[symbol] -= 1
            budget[i] -= 1
            new_credit.add(idx)
            break
    return new_credit


def _tiered_coverage(prod_mol, reactant_mols):
    """Run tiers 1 -> 2 -> 3 -> 4 -> 5; return (passed, tier, covered, prod_heavy, claimed).
    On failure, covered/prod_heavy/claimed are the TIER-1 numbers so the
    rejection string matches the original gate's output byte-for-byte."""
    prod_heavy, covered_t1, claimed_t1, _, _ = _disjoint_coverage(
        prod_mol, reactant_mols,
        bond_compare=rdFMCS.BondCompare.CompareOrder,
        ring_only=True,
    )
    if covered_t1 >= prod_heavy:
        return True, 1, covered_t1, prod_heavy, claimed_t1

    _, covered_t2, claimed_t2, _, _ = _disjoint_coverage(
        prod_mol, reactant_mols,
        bond_compare=rdFMCS.BondCompare.CompareOrder,
        ring_only=False,
        ring_consistency=True,
    )
    if covered_t2 >= prod_heavy:
        return True, 2, covered_t2, prod_heavy, claimed_t2

    _, covered_t3, claimed_t3, ordered_t3, per_reactant_t3 = _disjoint_coverage(
        prod_mol, reactant_mols,
        bond_compare=rdFMCS.BondCompare.CompareAny,
        ring_only=False,
        ring_consistency=True,
        min_self_coverage=_TIER3_MIN_SELF_COVERAGE,
    )
    if covered_t3 >= prod_heavy:
        return True, 3, covered_t3, prod_heavy, claimed_t3

    bridge = _metal_insertion_bridge(prod_mol, reactant_mols, claimed_t3)
    claimed_t4 = claimed_t3 | bridge if bridge else claimed_t3
    if bridge:
        covered_t4 = len(claimed_t4)
        if covered_t4 >= prod_heavy:
            return True, 4, covered_t4, prod_heavy, claimed_t4

    bridge2 = _cross_reactant_bond_bridge(prod_mol, ordered_t3, per_reactant_t3)
    claimed_t5 = claimed_t4 | bridge2 if bridge2 else claimed_t4
    if bridge2:
        covered_t5 = len(claimed_t5)
        if covered_t5 >= prod_heavy:
            return True, 5, covered_t5, prod_heavy, claimed_t5

    bridge3 = _small_donor_bridge(prod_mol, reactant_mols, claimed_t5)
    if bridge3:
        claimed_t6 = claimed_t5 | bridge3
        covered_t6 = len(claimed_t6)
        if covered_t6 >= prod_heavy:
            return True, 6, covered_t6, prod_heavy, claimed_t6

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