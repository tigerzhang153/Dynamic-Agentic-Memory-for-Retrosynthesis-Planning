"""
Tests for Component 1 (corpus gate) and Component 2 (availability reward).
Run with: python -m pytest retro_mem/tests/test_components.py -v
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest
from unittest.mock import patch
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


# ---------------------------------------------------------------------------
# Coverage joint search — false 'incomplete coverage' reject regression
# ---------------------------------------------------------------------------

class TestCoverageJointSearch:
    """A fixed-order greedy coverage assignment can strand a reactant with a
    restricted set of candidate matches when an earlier, more flexible
    reactant grabs the one location the restricted reactant needed — even
    though a full covering assignment exists. `_best_joint_coverage` searches
    the combinations instead of committing to the first-encountered match."""

    def test_greedy_strands_the_restricted_reactant(self):
        from retro_mem.operators.verify import _greedy_coverage

        # Reactant 0 can match either {0,1,2} or {3,4,5} (e.g. two symmetric
        # aromatic-ring embeddings). Reactant 1 can only match {0,1,2}.
        candidates = [
            [frozenset({0, 1, 2}), frozenset({3, 4, 5})],
            [frozenset({0, 1, 2})],
        ]
        # Ties keep the first-encountered match, so reactant 0 claims
        # {0,1,2} first and leaves reactant 1 nothing novel to claim.
        assert _greedy_coverage(candidates) == {0, 1, 2}

    def test_joint_search_finds_the_full_assignment(self):
        from retro_mem.operators.verify import _best_joint_coverage

        candidates = [
            [frozenset({0, 1, 2}), frozenset({3, 4, 5})],
            [frozenset({0, 1, 2})],
        ]
        assert _best_joint_coverage(candidates, prod_heavy=6) == {0, 1, 2, 3, 4, 5}

    def test_joint_search_falls_back_to_greedy_beyond_combo_cap(self):
        """Above _MAX_COVERAGE_COMBOS the search must not hang or blow up —
        it should degrade to the same greedy result rather than exhaust."""
        from retro_mem.operators import verify as verify_mod

        # 5 reactants x 8 candidate matches each = 8**5 = 32768 combos,
        # comfortably over the 2000 cap.
        candidates = [
            [frozenset({i}) for i in range(8)]
            for _ in range(5)
        ]
        result = verify_mod._best_joint_coverage(candidates, prod_heavy=100)
        assert result == verify_mod._greedy_coverage(candidates)


# ---------------------------------------------------------------------------
# SMILES post-hoc corrector — wiring into _integrate_steps
# ---------------------------------------------------------------------------

class TestSmilesCorrectorWiring:
    """RetroAgent._integrate_steps() should only invoke the LLM corrector
    when use_smiles_corrector=True, and admitting the corrected step should
    still go through the normal AOGraph/verify_step path — this only tests
    that the wiring calls through and the corrected molecule ends up
    admitted, not the corrector's own logic (covered in
    test_smiles_corrector.py)."""

    TARGET = "CCOC(=O)c1ccccc1"          # ethyl benzoate
    REACTANTS = ["CCO", "OC(=O)c1ccccc1"]  # ethanol + benzoic acid
    BROKEN_PRODUCT = "CCOC(=O)c1ccccc1)"   # extra trailing paren

    def _make_agent(self, use_smiles_corrector):
        from retro_mem.agent.loop_mistral import RetroAgent
        from retro_mem.memory.tier2 import EpisodicStore
        return RetroAgent(
            building_blocks=set(self.REACTANTS),
            memory=EpisodicStore(max_size=10),
            use_smiles_corrector=use_smiles_corrector,
        )

    def _make_graph(self):
        from retro_mem.tree.graph import AOGraph
        return AOGraph(self.TARGET, set(self.REACTANTS))

    def test_corrector_disabled_rejects_invalid_product(self):
        agent = self._make_agent(use_smiles_corrector=False)
        graph = self._make_graph()
        step = {"product": self.BROKEN_PRODUCT, "reactants": self.REACTANTS}
        with patch.object(agent, "_call_llm_for_correction") as mock_call:
            agent._integrate_steps(graph, [step])
        mock_call.assert_not_called()
        assert not graph.is_solved()

    def test_corrector_enabled_fixes_invalid_product(self):
        agent = self._make_agent(use_smiles_corrector=True)
        graph = self._make_graph()
        step = {"product": self.BROKEN_PRODUCT, "reactants": self.REACTANTS}
        with patch.object(
            agent, "_call_llm_for_correction",
            return_value=f'{{"smiles": "{self.TARGET}"}}',
        ) as mock_call:
            agent._integrate_steps(graph, [step])
        mock_call.assert_called_once()
        assert graph.is_solved()

    def test_corrector_gives_up_gracefully_when_it_cant_fix_it(self):
        agent = self._make_agent(use_smiles_corrector=True)
        graph = self._make_graph()
        step = {"product": self.BROKEN_PRODUCT, "reactants": self.REACTANTS}
        with patch.object(
            agent, "_call_llm_for_correction",
            return_value='{"smiles": "still(broken"}',
        ):
            agent._integrate_steps(graph, [step])
        assert not graph.is_solved()
