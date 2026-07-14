"""
Tests for Component 1 (corpus gate) and Component 2 (availability reward).
Run with: python -m pytest retro_mem/tests/test_components.py -v
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest
from rdkit import Chem


# ---------------------------------------------------------------------------
# Component 1 — corpus gate
# ---------------------------------------------------------------------------

class _MockKnowledge:
    """Minimal KnowledgeStore stand-in for gate tests."""
    def __init__(self, reactions: list[dict]):
        self._reactions = reactions

    def retrieve(self, product_smiles, top_k=100, min_similarity=0.0, rerank_pool=100):
        return self._reactions


def _canon(smi):
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol) if mol else smi


class TestCorpusGate:
    """Aromatic C–F + hydroxide → phenol must be rejected when no corpus precedent."""

    # Fluorobenzene + NaOH → phenol: passes checks 1-5 (atom-balanced, tiles ok)
    # but is not a real room-temperature reaction without forcing conditions.
    PRODUCT = _canon("Oc1ccccc1")          # phenol
    REACTANTS = [_canon("Fc1ccccc1"), _canon("O")]  # fluorobenzene + water

    def test_rejected_with_empty_corpus(self):
        from retro_mem.operators.verify import verify_step
        knowledge = _MockKnowledge([])
        ok, outcome, reactants = verify_step(self.PRODUCT, self.REACTANTS, knowledge=knowledge)
        assert not ok, f"Expected rejection, got outcome={outcome!r}"
        assert "rejected" in outcome

    def test_admitted_no_gate(self):
        """Without knowledge= the gate fails open."""
        from retro_mem.operators.verify import verify_step
        ok, outcome, reactants = verify_step(self.PRODUCT, self.REACTANTS)
        assert ok
        assert outcome == "ok:no_gate"
        assert reactants == self.REACTANTS

    def test_exact_match_admitted(self):
        """A reaction present verbatim in the corpus is admitted as ok:exact."""
        from retro_mem.operators.verify import verify_step
        from retro_mem.operators.reaction_gate import _canon_rxn
        # Simple ester: ethyl benzoate from ethanol + benzoic acid
        product = _canon("CCOC(=O)c1ccccc1")
        reactants = [_canon("CCO"), _canon("OC(=O)c1ccccc1")]
        rxn_smi = _canon_rxn(reactants, product)
        knowledge = _MockKnowledge([{"reaction_smiles": rxn_smi, "product": product}])
        ok, outcome, out_reactants = verify_step(product, reactants, knowledge=knowledge)
        assert ok
        assert outcome == "ok:exact"
        assert out_reactants == reactants

    def test_checks_1_to_5_still_reject_before_corpus(self):
        """Checks 1-5 fire before the corpus gate — bad atom balance still rejects."""
        from retro_mem.operators.verify import verify_step
        product = _canon("c1ccccc1")   # benzene  (6 heavy atoms)
        reactants = [_canon("C")]      # methane  (1 heavy atom) — atom-count fail
        knowledge = _MockKnowledge([])
        ok, outcome, _ = verify_step(product, reactants, knowledge=knowledge)
        assert not ok
        assert "atom count imbalance" in outcome

    def test_return_shape(self):
        """verify_step always returns a 3-tuple."""
        from retro_mem.operators.verify import verify_step
        result = verify_step("invalid!!!", ["CC"])
        assert len(result) == 3
        ok, outcome, reactants = result
        assert not ok
        assert reactants == []


# ---------------------------------------------------------------------------
# Component 2 — availability reward
# ---------------------------------------------------------------------------

class TestAvailabilityReward:
    """AND node with all-stock reactants must score higher than one with none."""

    def _make_graph(self, stock: set[str], alpha: float = 1.0):
        from retro_mem.tree.graph import AOGraph
        return AOGraph(
            target_smiles="CC(=O)Oc1ccccc1C(=O)O",  # aspirin
            building_blocks=stock,
            alpha=alpha,
        )

    def test_all_stock_beats_no_stock(self):
        from retro_mem.tree.graph import AOGraph

        REACTANT_A = "OC(=O)c1ccccc1"   # benzoic acid
        REACTANT_B = "CCO"               # ethanol

        # Graph where both reactants are in stock
        g_stock = self._make_graph({REACTANT_A, REACTANT_B})
        root_stock = g_stock.root
        and_stock = g_stock.add_and_node(
            root_stock,
            f"{root_stock.canon}>>{REACTANT_A}.{REACTANT_B}",
            [REACTANT_A, REACTANT_B],
        )
        assert and_stock is not None
        g_stock.backpropagate(and_stock)

        # Graph where neither reactant is in stock
        g_empty = self._make_graph(set())
        root_empty = g_empty.root
        and_empty = g_empty.add_and_node(
            root_empty,
            f"{root_empty.canon}>>{REACTANT_A}.{REACTANT_B}",
            [REACTANT_A, REACTANT_B],
        )
        assert and_empty is not None
        g_empty.backpropagate(and_empty)

        assert and_stock.value > and_empty.value, (
            f"Stock node value {and_stock.value} should exceed "
            f"no-stock node value {and_empty.value}"
        )

    def test_alpha_is_named_parameter(self):
        """alpha must be settable at construction."""
        from retro_mem.tree.graph import AOGraph
        g = AOGraph("CC", set(), alpha=0.7)
        assert g.alpha == 0.7

    def test_full_stock_reward_is_one(self):
        """When all reactants are in stock, f_avail=1 → reward=alpha=1.0."""
        from retro_mem.tree.graph import AOGraph
        REACTANT = "OC(=O)c1ccccc1"
        g = self._make_graph({REACTANT}, alpha=1.0)
        and_node = g.add_and_node(
            g.root,
            f"{g.root.canon}>>{REACTANT}",
            [REACTANT],
        )
        assert and_node is not None
        g.backpropagate(and_node)
        assert and_node.reward == pytest.approx(1.0)

    def test_no_stock_reward_is_zero_at_alpha_one(self):
        """When no reactants are in stock and alpha=1, reward=0."""
        from retro_mem.tree.graph import AOGraph
        REACTANT = "OC(=O)c1ccccc1"
        g = self._make_graph(set(), alpha=1.0)
        and_node = g.add_and_node(
            g.root,
            f"{g.root.canon}>>{REACTANT}",
            [REACTANT],
        )
        assert and_node is not None
        g.backpropagate(and_node)
        assert and_node.reward == pytest.approx(0.0)
