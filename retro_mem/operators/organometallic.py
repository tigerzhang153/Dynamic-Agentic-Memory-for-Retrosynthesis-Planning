"""
Structural test for "this is a reagent, not a synthesis goal".

REAGENT_FORMULAS lists reagents by NAME, so it only ever recognizes the exact
species someone enumerated. The policy invents organometallics and boron
reagents freely — a substrate-specific Grignard, an arylboronic acid, a
diboron species — and every one of those is unknown to the table, therefore
non-terminal, therefore expanded as a search goal in its own right.

Measured on PaRoutes n1 (leakage-controlled run, alpha=0.5):

    n1_0   CC(C)(C)[Al](Cl)Cl      expanded, then 3 exact repeats
           C[C](C)(C)[Mg+]         expanded
    n1_1   ...ccc1B(O)O            expanded x4
           [O-][B-](O)B(O)O        expanded
           OBO                     expanded, then 3 exact repeats
    n1_2   O=[N+]([O-])[O-]        nitrate, expanded; the exact-match grafts
                                   for it returned [Ga] and acetic anhydride

That is ~10 of n1_1's 47 iterations — about 21% of the target's whole budget
— spent trying to synthesize its own reagents. It compounds too: these
species are small and structurally odd, so they produce invalid-SMILES and
repeat loops rather than resolving, burning budget faster than a real
intermediate would.

Testing by STRUCTURE instead of by name fixes the whole class at once and
needs no table to maintain. Deliberately a slight over-approximation: a
Grignard genuinely is made from a halide plus magnesium, so calling it
terminal hides one real (and trivial) synthetic step. For search purposes
that is the right trade and matches what production stock sets do —
organometallics are bought or generated in situ, never planned toward.
"""
from __future__ import annotations

from rdkit import Chem

# Metals and metalloids that only ever appear in reagent-grade species here.
# Silicon is included for protecting-group reagents (TBSCl, TMSCl and the
# silyl ethers the policy builds from them).
_REAGENT_METALS = {
    "Li", "Na", "K", "Rb", "Cs",
    "Mg", "Ca", "Zn", "Cd", "Hg",
    "Al", "Ga", "In", "Tl",
    "Sn", "Pb", "Ti", "Zr",
    "Fe", "Cu", "Ni", "Co", "Mn", "Cr",
    "Pd", "Pt", "Rh", "Ru", "Ir", "Ag", "Au", "Os",
    "Se", "Te", "Si", "Sb", "Bi",
}

# Boron is handled separately: it is a legitimate skeleton atom in some
# targets, but a B bonded only to O and/or C is a boronic acid / ester /
# borane / diboron species — i.e. a coupling reagent.
_BORON_REAGENT_NEIGHBORS = {"O", "C", "B", "H", "F"}


def is_reagent_like(smiles: str) -> bool:
    """True if `smiles` is an organometallic, boron coupling reagent, or a
    simple oxyanion — species a retrosynthesis should treat as available
    rather than decompose.

    Returns False for anything unparseable, so a malformed string still
    reaches the normal verification path and gets its usual diagnostic
    rather than being silently swallowed as "available".
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False

    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol in _REAGENT_METALS:
            return True
        if symbol == "B":
            neighbors = {n.GetSymbol() for n in atom.GetNeighbors()}
            if neighbors <= _BORON_REAGENT_NEIGHBORS:
                return True

    return _is_simple_oxyanion(mol)


def _is_simple_oxyanion(mol: Chem.Mol) -> bool:
    """Small all-inorganic oxyanions and oxyacids — nitrate, sulfate,
    phosphate, carbonate, perchlorate and their acid forms.

    These reach the search the same way organometallics do: the policy lists
    one as a reactant (a nitrating agent, say), and because the exact ionic
    form isn't in REAGENT_FORMULAS the search then tries to synthesize
    nitrate. Bounded to <=6 heavy atoms, no carbon-carbon or carbon-hydrogen
    skeleton, and built only from a single central heteroatom surrounded by
    oxygens, so a real organic target can never match.
    """
    heavy = mol.GetNumHeavyAtoms()
    if heavy == 0 or heavy > 6:
        return False

    centers = []
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol == "O":
            continue
        if symbol in {"N", "S", "P", "Cl", "Br", "I", "C"}:
            centers.append(atom)
        else:
            return False
    if len(centers) != 1:
        return False

    center = centers[0]
    if any(n.GetSymbol() != "O" for n in center.GetNeighbors()):
        return False
    # A lone carbon centre is only carbonate/bicarbonate — require it be
    # fully oxygenated so formaldehyde, formic acid etc. never match.
    if center.GetSymbol() == "C" and center.GetDegree() < 3:
        return False
    return center.GetDegree() >= 2
