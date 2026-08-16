"""
Chemically-informed node scoring — a Tango*-style value signal.

Tango* (Kaufman et al., "constrained synthesis planning using chemically
informed value functions") replaces a *learned* cost network with a plain
similarity score toward the goal molecule, dropped into best-first search,
and still beats both Retro* and the learned bidirectional DESP while using
fewer expansions. That trade is unusually good here: every expansion in this
project is a rate-limited LLM call, and a training-free scorer needs no
labelled data, no fitting, and no extra API budget.

    TANGO(m, g) = k · ( c·FMS(m, g) + (1 − c)·Tanimoto(m, g) )
    FMS(m, g)   = heavy_atoms(MCS(m, g)) / heavy_atoms(m)
    k = 25,  c = 0.3

WHY k IS DROPPED HERE. In Tango* the score is a Retro*-style *cost*, and k
scales it against the other terms of that cost function. AOGraph works the
other way round: evaluate_and_node returns a *reward* in [0, 1] that UCB
maximizes, blended as `alpha·f_avail + (1−alpha)·f_chem`. Applying k=25 would
put f_chem two orders of magnitude above f_avail and silently reduce the
blend to "chemical score only" regardless of alpha. So this module returns
the bracketed quantity in [0, 1] and lets `alpha` play k's role — same
degree of freedom, expressed where this codebase already had one.

WHAT PROBLEM THIS SOLVES. AOGraph's reward was `f_avail` alone: the fraction
of a disconnection's reactants already in stock. That is zero for essentially
every proposal until the search lands one step from a purchasable compound,
so UCB was ranking branches on a signal that is flat almost everywhere.
Observed directly in a PaRoutes n1 run: on target paroutes_n1_1 two reference
intermediates were reached and then never expanded, while the budget went to
an unrelated branch — they were not missed by retrieval, they were reached
and not selected, because nothing scored them above anything else.
"""
from __future__ import annotations

from typing import Callable, Iterable, Optional

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdFMCS

_FP_RADIUS = 2
_FP_BITS = 2048
_morgan_gen = rdFingerprintGenerator.GetMorganGenerator(
    radius=_FP_RADIUS, fpSize=_FP_BITS
)

# Tango*'s published optimum. c is the FMS/Tanimoto mix; k is deliberately
# absent (see module docstring).
DEFAULT_C = 0.3

# MCS is the expensive half of the score, and unlike the tagging job in
# reaction_hash.py this runs inside the search loop, so the defaults here are
# tuned for latency rather than exactness: only the few nearest stock
# neighbours by fingerprint are worth an MCS at all, and a short timeout
# returns rdFMCS's best partial match instead of stalling an expansion.
DEFAULT_TOP_K_MCS = 3
DEFAULT_MCS_TIMEOUT = 1


def _fingerprint(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return _morgan_gen.GetFingerprint(mol)


def _fms(mol: Chem.Mol, goal: Chem.Mol, timeout: int) -> float:
    """Fuzzy matching substructure: the fraction of `mol`'s heavy atoms
    covered by its maximum common substructure with `goal`.

    Normalized by `mol`, not by the MCS or by `goal`, so the score answers
    "how much of this molecule is already present in something buyable" —
    which is the quantity a retrosynthetic search wants to climb.
    """
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy == 0:
        return 0.0
    try:
        result = rdFMCS.FindMCS(
            [mol, goal],
            timeout=timeout,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareAny,
            ringMatchesRingOnly=True,
            completeRingsOnly=False,
        )
    except Exception:
        return 0.0
    if result.canceled and result.numAtoms == 0:
        return 0.0
    return min(1.0, result.numAtoms / n_heavy)


class StockSimilarityScorer:
    """Scores a molecule by how close it is to the nearest goal molecule.

    Goals are normally the stock set (unconstrained planning: "how close is
    this to something buyable"). Passing a specific goal set instead gives
    the constrained/goal-directed mode Tango* and DESP are built around —
    e.g. the leaf set of a PaRoutes reference route, which turns route
    recovery into an explicit objective rather than a hoped-for by-product.

    Results are memoized per canonical SMILES: UCB revisits the same
    molecules constantly, and the underlying score never changes for a fixed
    goal set.
    """

    def __init__(
        self,
        goal_smiles: Iterable[str],
        c: float = DEFAULT_C,
        top_k_mcs: int = DEFAULT_TOP_K_MCS,
        mcs_timeout: int = DEFAULT_MCS_TIMEOUT,
        max_goals: Optional[int] = None,
    ):
        self.c = c
        self.top_k_mcs = top_k_mcs
        self.mcs_timeout = mcs_timeout
        self._cache: dict[str, float] = {}

        self._goal_smiles: list[str] = []
        self._goal_fps = []
        self._goal_mols: list[Chem.Mol] = []
        for i, smi in enumerate(goal_smiles):
            if max_goals is not None and i >= max_goals:
                break
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            self._goal_smiles.append(smi)
            self._goal_mols.append(mol)
            self._goal_fps.append(_morgan_gen.GetFingerprint(mol))

    def __len__(self) -> int:
        return len(self._goal_fps)

    def __call__(self, smiles: str) -> float:
        if smiles in self._cache:
            return self._cache[smiles]
        score = self._score(smiles)
        self._cache[smiles] = score
        return score

    def _score(self, smiles: str) -> float:
        if not self._goal_fps:
            return 0.0
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return 0.0
        query_fp = _morgan_gen.GetFingerprint(mol)

        sims = DataStructs.BulkTanimotoSimilarity(query_fp, self._goal_fps)
        best_tanimoto = max(sims) if sims else 0.0

        best_fms = 0.0
        if self.c > 0.0 and self.top_k_mcs > 0:
            ranked = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)
            for idx in ranked[: self.top_k_mcs]:
                best_fms = max(best_fms, _fms(mol, self._goal_mols[idx],
                                              self.mcs_timeout))

        return self.c * best_fms + (1.0 - self.c) * best_tanimoto


def make_stock_scorer(goal_smiles: Iterable[str], **kwargs) -> Callable[[str], float]:
    """Convenience constructor — returns the callable AOGraph expects for its
    `chem_scorer` parameter."""
    return StockSimilarityScorer(goal_smiles, **kwargs)
