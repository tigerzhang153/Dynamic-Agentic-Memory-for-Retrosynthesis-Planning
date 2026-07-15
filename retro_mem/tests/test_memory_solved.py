"""
Tier-2 memory tests: EpisodicStore reaction-mode (mark_solved wiring, solved-
preference retrieval) and subtree-mode (admit_subtree schema, root-similarity
ranking, RetroAgent write wiring, and the no-grafting invariant).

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
import json
import types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest
from unittest.mock import patch, MagicMock
from rdkit import Chem

from retro_mem.memory.tier2 import EpisodicStore
from retro_mem.tree.graph import AOGraph
from retro_mem.tree.node import canonicalize
from retro_mem.agent.prompts import AblationFlags


def _c(smi: str) -> str:
    return Chem.MolToSmiles(Chem.MolFromSmiles(smi))


TARGET = _c("CCOC(=O)c1ccccc1")
R1     = _c("O=C(Cl)c1ccccc1")
R2     = _c("CCO")
INTER  = _c("O=C(O)c1ccccc1")
WATER  = _c("O")

# Fluorinated variant of TARGET/R1 — structurally similar but distinct.
SIMILAR = _c("CCOC(=O)c1ccc(F)cc1")
R1F     = _c("O=C(Cl)c1ccc(F)cc1")


def _make_agent(memory=None, flags=None):
    from retro_mem.agent.loop_mistral import RetroAgent
    with patch.dict(os.environ, {"MISTRAL_API_KEY": "test"}):
        return RetroAgent(building_blocks={R1, R2, WATER}, memory=memory, flags=flags)


def _single_step_solved_graph() -> AOGraph:
    graph = AOGraph(TARGET, {R1, R2})
    parent = graph.get_or_create_or(TARGET)
    and_node = graph.add_and_node(parent, f"{TARGET}>>{R1}.{R2}", [R1, R2])
    graph.backpropagate(and_node)
    assert graph.is_solved()
    return graph


def _two_step_solved_graph() -> AOGraph:
    graph = AOGraph(TARGET, {R1, R2, WATER})

    p_target = graph.get_or_create_or(TARGET)
    and1 = graph.add_and_node(p_target, f"{TARGET}>>{INTER}.{R2}", [INTER, R2])
    assert and1 is not None
    graph.backpropagate(and1)

    p_inter = graph.get_or_create_or(INTER)
    and2 = graph.add_and_node(p_inter, f"{INTER}>>{R1}.{WATER}", [R1, WATER])
    assert and2 is not None
    graph.backpropagate(and2)

    assert graph.is_solved(), "Two-step graph must be solved"
    return graph


# ── mark_solved sets the Qdrant flag (reaction mode, unchanged) ───────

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
        result = store.mark_solved(TARGET, [R1, R2])
        assert result is False


# ── Dead-branch steps stay unsolved ───────────────────────────────────

class TestDeadBranchStaysUnsolved:
    """Only the winning route is marked; dead branches keep solved=False."""

    def test_dead_branch_not_marked(self):
        store = EpisodicStore()
        store.admit(TARGET, [R1, R2])
        ok, msg = store.admit(INTER, [R1, WATER])
        assert ok, f"dead-branch admit failed: {msg}"

        store.mark_solved(TARGET, [R1, R2])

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
        store.admit(SIMILAR, [R1F, R2])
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
        store = EpisodicStore()
        store.admit(TARGET, [R1, R2])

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


# ── mark_solved call count matches route length (via agent wiring) ────

class TestWriteSolvedMemoryReactionMode:
    """RetroAgent._write_solved_memory in reaction mode (default flags):
    one mark_solved per route step, admit_subtree never called."""

    def test_single_step_route_calls_mark_solved_once(self):
        graph = _single_step_solved_graph()
        route = graph.extract_route()
        assert len(route) == 1

        store = EpisodicStore()
        for step in route:
            store.admit(step["product"], step["reactants"])

        agent = _make_agent(memory=store)
        with patch.object(store, "mark_solved", wraps=store.mark_solved) as spy:
            agent._write_solved_memory(graph, route)
            assert spy.call_count == 1

    def test_two_step_route_calls_mark_solved_twice(self):
        graph = _two_step_solved_graph()
        route = graph.extract_route()
        assert len(route) == 2

        store = EpisodicStore()
        for step in route:
            store.admit(step["product"], step["reactants"])

        agent = _make_agent(memory=store)
        with patch.object(store, "mark_solved", wraps=store.mark_solved) as spy:
            agent._write_solved_memory(graph, route)
            assert spy.call_count == 2

    def test_all_route_steps_marked_solved_after_marking_loop(self):
        graph = _two_step_solved_graph()
        route = graph.extract_route()

        store = EpisodicStore()
        for step in route:
            store.admit(step["product"], step["reactants"])

        agent = _make_agent(memory=store)
        agent._write_solved_memory(graph, route)

        for step in route:
            hits = store.retrieve(step["product"], top_k=1, prefer_solved=False)
            assert len(hits) == 1
            assert hits[0]["solved"] is True

    def test_admit_subtree_never_called_in_reaction_mode(self):
        graph = _two_step_solved_graph()
        route = graph.extract_route()

        memory = MagicMock()
        agent = _make_agent(memory=memory)
        agent._write_solved_memory(graph, route)

        memory.admit_subtree.assert_not_called()
        assert memory.mark_solved.call_count == 2


# ── Subtree schema: admit_subtree / retrieve round-trip ────────────────

class TestAdmitSubtreeRoundTrip:

    def test_single_step_subtree_payload_shape(self):
        store = EpisodicStore()
        ok, msg = store.admit_subtree(
            TARGET, [{"product": TARGET, "reactants": [R1, R2]}],
            source_target=TARGET,
        )
        assert ok, f"admit_subtree failed: {msg}"

        hits = store.retrieve(TARGET, top_k=1, prefer_solved=False)
        assert len(hits) == 1
        hit = hits[0]
        assert hit["root"] == TARGET
        assert hit["steps"] == [{
            "product": TARGET, "reactants": [R1, R2], "reaction_smiles": "",
        }]
        assert hit["leaves"] == sorted([R1, R2])
        assert hit["depth"] == 1
        assert hit["solved"] is True
        assert hit["source_target"] == TARGET
        assert "reuse_count" not in hit

    def test_two_step_subtree_leaves_exclude_intermediate(self):
        graph = _two_step_solved_graph()
        steps = graph.extract_subtree(TARGET)
        assert len(steps) == 2

        store = EpisodicStore()
        ok, msg = store.admit_subtree(TARGET, steps, source_target=TARGET)
        assert ok, f"admit_subtree failed: {msg}"

        hits = store.retrieve(TARGET, top_k=1, prefer_solved=False)
        hit = hits[0]
        assert hit["leaves"] == sorted([R1, WATER, R2])
        assert INTER not in hit["leaves"]
        assert hit["depth"] == 2

    def test_intermediate_subtree_admits_separately(self):
        graph = _two_step_solved_graph()
        inter_steps = graph.extract_subtree(INTER)
        assert len(inter_steps) == 1

        store = EpisodicStore()
        ok, msg = store.admit_subtree(INTER, inter_steps, source_target=TARGET)
        assert ok, f"admit_subtree failed: {msg}"

        hits = store.retrieve(INTER, top_k=1, prefer_solved=False)
        hit = hits[0]
        assert hit["root"] == INTER
        assert hit["leaves"] == sorted([R1, WATER])
        assert hit["depth"] == 1

    def test_empty_steps_rejected(self):
        store = EpisodicStore()
        ok, reason = store.admit_subtree(TARGET, [])
        assert not ok
        assert "empty" in reason

    def test_invalid_root_rejected(self):
        store = EpisodicStore()
        ok, reason = store.admit_subtree(
            "INVALID_XYZ_999", [{"product": TARGET, "reactants": [R1, R2]}],
        )
        assert not ok
        assert "invalid root" in reason

    def test_step_failing_verify_step_rejects_whole_subtree(self):
        store = EpisodicStore()
        ok, reason = store.admit_subtree(
            "c1ccccc1", [{"product": "c1ccccc1", "reactants": ["C"]}],
        )
        assert not ok
        assert "verify failed" in reason
        assert store.n_rejected_verify == 1
        assert store.n_admitted == 0

    def test_duplicate_subtree_rejected(self):
        store = EpisodicStore()
        steps = [{"product": TARGET, "reactants": [R1, R2]}]
        store.admit_subtree(TARGET, steps)
        ok, reason = store.admit_subtree(TARGET, steps)
        assert not ok
        assert reason == "duplicate"
        assert store.n_admitted == 1


class TestRetrieveRankedSubtrees:

    def _store_with_two_subtrees(self) -> EpisodicStore:
        store = EpisodicStore()
        store.admit_subtree(TARGET, [{"product": TARGET, "reactants": [R1, R2]}])
        store.admit_subtree(SIMILAR, [{"product": SIMILAR, "reactants": [R1F, R2]}])
        return store

    def test_retrieve_returns_multiple_ranked_subtrees(self):
        store = self._store_with_two_subtrees()
        hits = store.retrieve(TARGET, top_k=2, prefer_solved=True)
        assert len(hits) == 2
        # Exact root match must rank ahead of the structurally-similar one.
        assert hits[0]["root"] == TARGET
        assert hits[1]["root"] == SIMILAR

    def test_retrieve_top_k_limits_result_count(self):
        store = self._store_with_two_subtrees()
        hits = store.retrieve(TARGET, top_k=1, prefer_solved=True)
        assert len(hits) == 1
        assert hits[0]["root"] == TARGET


# ── Subtree write wiring: RetroAgent._write_solved_memory ─────────────

class TestWriteSolvedMemorySubtreeMode:

    def test_two_step_route_admits_one_subtree_per_solved_root(self):
        graph = _two_step_solved_graph()
        route = graph.extract_route()

        memory = MagicMock()
        agent = _make_agent(memory=memory, flags=AblationFlags(subtree_memory=True))
        agent._write_solved_memory(graph, route)

        memory.mark_solved.assert_not_called()
        assert memory.admit_subtree.call_count == 2

        roots_written = {c.kwargs["root_smiles"] for c in memory.admit_subtree.call_args_list}
        assert roots_written == {TARGET, INTER}

    def test_single_step_route_admits_one_subtree(self):
        graph = _single_step_solved_graph()
        route = graph.extract_route()

        memory = MagicMock()
        agent = _make_agent(memory=memory, flags=AblationFlags(subtree_memory=True))
        agent._write_solved_memory(graph, route)

        memory.mark_solved.assert_not_called()
        memory.admit_subtree.assert_called_once()
        call = memory.admit_subtree.call_args
        assert call.kwargs["root_smiles"] == TARGET
        assert call.kwargs["steps"] == [{
            "product": TARGET, "reactants": [R1, R2], "reaction_smiles": f"{TARGET}>>{R1}.{R2}",
        }]
        assert call.kwargs["source_target"] == TARGET


# ── No-grafting invariant: retrieved memory hits never reach add_and_node ──

class TestMemoryHitsNeverGrafted:
    """Tier-2 retrieval hits are prompt-only context (design: no grafting —
    a hit's root is usually a different molecule than the node being
    expanded, so its reactants are not valid for this node). They must never
    be passed to graph.add_and_node; only the LLM's own proposed steps may be."""

    def test_expand_only_grafts_llm_proposed_reactants(self):
        """Retrieval feeds memory_hits into build_user_prompt/rag() for
        rendering only; it must never reach _integrate_steps/add_and_node."""
        decoy_reactant = _c("O=C(Br)c1ccccc1")  # NOT what the mocked LLM proposes
        memory = MagicMock()
        memory.retrieve.return_value = [{
            "root": TARGET,
            "steps": [{"product": TARGET, "reactants": [decoy_reactant, R2],
                       "reaction_smiles": ""}],
            "leaves": [decoy_reactant, R2],
            "depth": 1,
            "solved": True,
            "source_target": TARGET,
        }]

        agent = _make_agent(memory=memory, flags=AblationFlags(subtree_memory=True))
        graph = AOGraph(TARGET, {R1, R2})

        fake_message = types.SimpleNamespace(content=json.dumps({
            "rationale": "test", "disconnected_bond": "ester C-O",
            "steps": [{"product": TARGET, "reactants": [R1, R2]}],
        }))
        fake_response = types.SimpleNamespace(choices=[types.SimpleNamespace(message=fake_message)])

        with patch.object(agent._client.chat, "complete", return_value=fake_response), \
             patch.object(graph, "add_and_node", wraps=graph.add_and_node) as spy_add:
            agent._expand(graph, TARGET)

        memory.retrieve.assert_called_once()
        spy_add.assert_called_once()
        called_reactants = spy_add.call_args.args[2]
        assert decoy_reactant not in called_reactants
        assert set(called_reactants) == {R1, R2}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
