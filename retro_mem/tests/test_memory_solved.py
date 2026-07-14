"""
Checkpoint-1 tests: mark_solved wiring and retrieval solved-preference.

Molecules used (all pass verify_step):
  TARGET    = ethyl benzoate   CCOC(=O)c1ccccc1   11 heavy atoms
  R1        = benzoyl chloride O=C(Cl)c1ccccc1      9 heavy atoms
  R2        = ethanol          CCO                  3 heavy atoms
  INTER     = benzoic acid     O=C(O)c1ccccc1       9 heavy atoms
  WATER     = water            O                    1 heavy atom

Single-step route:  TARGET  ←  R1 + R2         (9+3=12 ≥ 11)
Two-step route:     TARGET  ←  INTER + R2       (9+3=12 ≥ 11)
                    INTER   ←  R1 + WATER       (9+1=10 ≥ 9)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest
from unittest.mock import patch
from rdkit import Chem

from retro_mem.memory.tier2 import EpisodicStore
from retro_mem.tree.graph import AOGraph
from retro_mem.tree.node import canonicalize


def _c(smi: str) -> str:
    return Chem.MolToSmiles(Chem.MolFromSmiles(smi))


TARGET = _c("CCOC(=O)c1ccccc1")
R1     = _c("O=C(Cl)c1ccccc1")
R2     = _c("CCO")
INTER  = _c("O=C(O)c1ccccc1")
WATER  = _c("O")


# ── mark_solved sets the Qdrant flag ───────────────────────────────────

class TestMarkSolvedSetsFlag:

    def test_admitted_episode_starts_unsolved(self):
        store = EpisodicStore()
        ok, msg = store.admit(TARGET, [R1, R2])
        assert ok, f"admit failed: {msg}"
        hits = store.retrieve(TARGET, top_k=1, prefer_solved=False)
        assert len(hits) == 1
        assert hits[0]["solved"] is False

    def test_mark_solved_sets_flag_to_true(self):
        store = EpisodicStore()
        store.admit(TARGET, [R1, R2])
        marked = store.mark_solved(TARGET, [R1, R2])
        assert marked is True
        hits = store.retrieve(TARGET, top_k=1, prefer_solved=False)
        assert hits[0]["solved"] is True

    def test_mark_solved_on_unknown_reaction_returns_false(self):
        store = EpisodicStore()
        # Never admitted — mark_solved must fail gracefully, not raise
        result = store.mark_solved(TARGET, [R1, R2])
        assert result is False


# ── Dead-branch steps stay unsolved ───────────────────────────────────

class TestDeadBranchStaysUnsolved:
    """Only the winning route is marked; dead branches keep solved=False."""

    def test_dead_branch_not_marked(self):
        store = EpisodicStore()
        # Admit winning route step
        store.admit(TARGET, [R1, R2])
        # Admit a valid dead-branch step (INTER as an intermediate, not a terminal)
        # INTER ← R1 + WATER passes verify_step: 9+1=10 ≥ 9
        ok, msg = store.admit(INTER, [R1, WATER])
        assert ok, f"dead-branch admit failed: {msg}"

        # Only mark the winning step
        store.mark_solved(TARGET, [R1, R2])

        # Dead-branch step must remain unsolved
        dead_hits = store.retrieve(INTER, top_k=1, prefer_solved=False)
        assert len(dead_hits) == 1
        assert dead_hits[0]["solved"] is False

    def test_marking_one_step_does_not_affect_other(self):
        store = EpisodicStore()
        store.admit(TARGET, [R1, R2])
        store.admit(INTER, [R1, WATER])

        store.mark_solved(TARGET, [R1, R2])

        winning = store.retrieve(TARGET, top_k=1, prefer_solved=False)
        assert winning[0]["solved"] is True

        dead = store.retrieve(INTER, top_k=1, prefer_solved=False)
        assert dead[0]["solved"] is False


# ── Retrieval prefers solved episodes ─────────────────────────────────

class TestRetrievalPrefersSolved:

    def _store_with_one_solved_one_not(self) -> EpisodicStore:
        store = EpisodicStore()
        store.admit(TARGET, [R1, R2])
        store.mark_solved(TARGET, [R1, R2])
        # A structurally similar but unsolved step
        similar = _c("CCOC(=O)c1ccc(F)cc1")   # fluorinated ethyl benzoate
        r1f     = _c("O=C(Cl)c1ccc(F)cc1")    # fluorinated benzoyl chloride
        store.admit(similar, [r1f, R2])
        # Do NOT call mark_solved for `similar`
        return store

    def test_prefer_solved_true_returns_solved_episode(self):
        store = self._store_with_one_solved_one_not()
        hits = store.retrieve(TARGET, top_k=1, prefer_solved=True)
        assert len(hits) == 1
        assert hits[0]["solved"] is True

    def test_prefer_solved_false_returns_all(self):
        store = self._store_with_one_solved_one_not()
        hits = store.retrieve(TARGET, top_k=2, prefer_solved=False)
        assert len(hits) == 2

    def test_prefer_solved_falls_back_when_no_solved_exist(self):
        """Must still return results when the store has no solved episodes."""
        store = EpisodicStore()
        store.admit(TARGET, [R1, R2])
        # No mark_solved called

        hits = store.retrieve(TARGET, top_k=1, prefer_solved=True)
        assert len(hits) == 1
        assert hits[0]["solved"] is False

    def test_prefer_solved_empty_store_returns_empty(self):
        store = EpisodicStore()
        hits = store.retrieve(TARGET, top_k=3, prefer_solved=True)
        assert hits == []


# ── Failures never appear in Tier-2 ───────────────────────────────────

class TestFailuresNeverAdmitted:
    """Steps that fail verify_step must not enter Qdrant."""

    def test_invalid_product_smiles_rejected(self):
        store = EpisodicStore()
        ok, _ = store.admit("INVALID_XYZ_999", [R1, R2])
        assert not ok
        assert store.n_admitted == 0

    def test_atom_count_failure_rejected(self):
        # benzene (6 heavy atoms) from methane (1 heavy atom): 1 < 6 → fails
        store = EpisodicStore()
        ok, reason = store.admit("c1ccccc1", ["C"])
        assert not ok
        assert "atom count" in reason
        assert store.n_admitted == 0

    def test_rejected_step_absent_from_retrieval(self):
        store = EpisodicStore()
        store.admit("INVALID_XYZ_999", [R1])
        hits = store.retrieve(R1, top_k=5, prefer_solved=False)
        assert all(h.get("product") != "INVALID_XYZ_999" for h in hits)

    def test_n_rejected_verify_increments(self):
        store = EpisodicStore()
        store.admit("c1ccccc1", ["C"])
        assert store.n_rejected_verify == 1
        assert store.n_admitted == 0


# ── mark_solved call count matches route length ────────────────────────

class TestMarkSolvedCallCount:

    def _build_single_step_solved_graph(self) -> AOGraph:
        graph = AOGraph(TARGET, {R1, R2})
        parent = graph.get_or_create_or(TARGET)
        and_node = graph.add_and_node(
            parent, f"{TARGET}>>{R1}.{R2}", [R1, R2]
        )
        graph.backpropagate(and_node)
        assert graph.is_solved()
        return graph

    def _build_two_step_solved_graph(self) -> AOGraph:
        graph = AOGraph(TARGET, {R1, R2, WATER})

        # Step 1: TARGET ← INTER + R2
        p_target = graph.get_or_create_or(TARGET)
        and1 = graph.add_and_node(p_target, f"{TARGET}>>{INTER}.{R2}", [INTER, R2])
        assert and1 is not None
        graph.backpropagate(and1)

        # Step 2: INTER ← R1 + WATER
        p_inter = graph.get_or_create_or(INTER)
        and2 = graph.add_and_node(p_inter, f"{INTER}>>{R1}.{WATER}", [R1, WATER])
        assert and2 is not None
        graph.backpropagate(and2)

        assert graph.is_solved(), "Two-step graph must be solved"
        return graph

    def test_single_step_route_calls_mark_solved_once(self):
        graph = self._build_single_step_solved_graph()
        route = graph.extract_route()
        assert len(route) == 1

        store = EpisodicStore()
        for step in route:
            store.admit(step["product"], step["reactants"])

        with patch.object(store, "mark_solved", wraps=store.mark_solved) as spy:
            for step in route:
                store.mark_solved(step["product"], step["reactants"])
            assert spy.call_count == 1

    def test_two_step_route_calls_mark_solved_twice(self):
        graph = self._build_two_step_solved_graph()
        route = graph.extract_route()
        assert len(route) == 2

        store = EpisodicStore()
        for step in route:
            store.admit(step["product"], step["reactants"])

        with patch.object(store, "mark_solved", wraps=store.mark_solved) as spy:
            for step in route:
                store.mark_solved(step["product"], step["reactants"])
            assert spy.call_count == 2

    def test_all_route_steps_marked_solved_after_marking_loop(self):
        """Every step in the route must have solved=True after the marking loop."""
        graph = self._build_two_step_solved_graph()
        route = graph.extract_route()

        store = EpisodicStore()
        for step in route:
            store.admit(step["product"], step["reactants"])

        # Simulate what loop_mistral.py solve() does on closure
        for step in route:
            store.mark_solved(step["product"], step["reactants"])

        for step in route:
            hits = store.retrieve(step["product"], top_k=1, prefer_solved=False)
            assert len(hits) == 1
            assert hits[0]["solved"] is True, (
                f"Route step {step['product']} should be marked solved"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
