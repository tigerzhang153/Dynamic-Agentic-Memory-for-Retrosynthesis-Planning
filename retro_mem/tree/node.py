"""
AND-OR tree node definitions.
OR nodes = molecules, AND nodes = reactions.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from rdkit import Chem


def canonicalize(smiles: str) -> Optional[str]:
    # RDKit treats internal whitespace as a "SMILES<space>Name" pair (the
    # .smi file convention) and silently parses only the part before the
    # space, discarding the rest with no error — e.g. a malformed LLM
    # proposal like "CCCCC COc1ccc(...)" parses as pentane, not a failure.
    # None of our SMILES strings should ever legitimately contain a name
    # suffix, so treat any whitespace as invalid input outright rather than
    # silently substituting a truncated phantom molecule.
    if any(c.isspace() for c in smiles):
        return None
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol else None


def is_single_heavy_atom(canon_smiles: str) -> bool:
    """True if `canon_smiles` has exactly one heavy (non-H) atom — a bare
    ion or atom (Na+, F-, Ca+2, NH4+, a stray radical like [O]). Such a
    species can never be further retrosynthetically decomposed — there is
    nothing smaller for a reaction to disconnect it into — so it is
    unconditionally terminal regardless of stock/reagent-list membership.

    Template-mining systems (e.g. RetroRules' cofactor pruning) never emit
    these as standalone reactants to begin with, because their templates are
    extracted from real reaction records. Our LLM has no such constraint and
    can freely invent one as a counterion byproduct of an otherwise-sound
    disconnection (Ar-F -> Ar-Cl + [F-]), which then becomes an unsolvable
    graph node — and a growing hand-maintained whitelist of "known" ions
    doesn't generalize to the next one the model invents. This closed-form
    check does.
    """
    mol = Chem.MolFromSmiles(canon_smiles)
    return mol is not None and mol.GetNumHeavyAtoms() <= 1


@dataclass
class ORNode:
    """Molecule node. Solved iff in building blocks or all children solved.
    Dead iff it has exhausted its distinct disconnections without reaching
    stock (retired from the search frontier)."""
    smiles: str
    canon: str = field(init=False)
    children: list["ANDNode"] = field(default_factory=list)   # alternative reactions
    solved: bool = False
    dead: bool = False
    visits: int = 0

    def __post_init__(self):
        c = canonicalize(self.smiles)
        if c is None:
            raise ValueError(f"Invalid SMILES: {self.smiles}")
        self.canon = c

    def __hash__(self):
        return hash(self.canon)

    def __eq__(self, other):
        return isinstance(other, ORNode) and self.canon == other.canon


@dataclass
class ANDNode:
    """Reaction node. Solved iff every reactant OR-child is solved.
    Dead iff any reactant OR-child is dead (this reaction can never complete)."""
    reaction_smiles: str           # product>>reactant1.reactant2
    parent: ORNode = field(repr=False)
    children: list[ORNode] = field(default_factory=list)   # reactant OR nodes
    solved: bool = False
    dead: bool = False
    visits: int = 0
    value: float = 0.0             # UCB value estimate
    reward: float = 0.0            # R(a) from evaluation

    def unsolved_reactants(self) -> list[ORNode]:
        return [c for c in self.children if not c.solved]