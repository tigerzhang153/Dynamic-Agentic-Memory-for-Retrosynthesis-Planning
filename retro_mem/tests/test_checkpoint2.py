"""
Checkpoint-2 tests: per-molecule rejection block, exact-repeat drop,
temperature escalation, and per-target failure isolation.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest
from unittest.mock import patch, MagicMock
from rdkit import Chem

from retro_mem.agent.prompts import (
    AblationFlags,
    current_mol_rejection_block,
    rejection_history,
    build_user_prompt,
)
from retro_mem.tree.graph import AOGraph
from retro_mem.tree.node import canonicalize
from retro_mem.memory.tier2 import EpisodicStore


def _c(smi: str) -> str:
    return Chem.MolToSmiles(Chem.MolFromSmiles(smi))


TARGET = _c("CCOC(=O)c1ccccc1")   # ethyl benzoate
R1     = _c("O=C(Cl)c1ccccc1")    # benzoyl chloride
R2     = _c("CCO")                # ethanol
INTER  = _c("O=C(O)c1ccccc1")    # benzoic acid


# ── current_mol_rejection_block ────────────────────────────────────────

class TestCurrentMolRejectionBlock:

    def test_empty_when_no_failures_for_mol(self):
        flags = AblationFlags()
        failures = {"OTHER": [{"reactants": [R1], "reason": "test"}]}
        result = current_mol_rejection_block(TARGET, failures, flags)
        assert result == ""

    def test_renders_only_current_mol_failures(self):
        flags = AblationFlags()
        failures = {
            TARGET: [{"reactants": [R1, R2], "reason": "atom count"}],
            INTER:  [{"reactants": [R1, "O"], "reason": "cycle"}],
        }
        result = current_mol_rejection_block(TARGET, failures, flags)
        assert TARGET in result
        assert "atom count" in result
        assert INTER not in result
        assert "cycle" not in result

    def test_fenced_with_backticks(self):
        flags = AblationFlags()
        failures = {TARGET: [{"reactants": [R1], "reason": "test"}]}
        result = current_mol_rejection_block(TARGET, failures, flags)
        assert "```" in result

    def test_suppressed_by_no_rejection_history_flag(self):
        flags = AblationFlags(no_rejection_history=True)
        failures = {TARGET: [{"reactants": [R1], "reason": "test"}]}
        result = current_mol_rejection_block(TARGET, failures, flags)
        assert result == ""

    def test_escalation_warning_at_three_or_more_failures(self):
        flags = AblationFlags()
        # Must be three DISTINCT reactant sets -- current_mol_rejection_block
        # dedups by reactant set before counting, so three copies of the same
        # set (e.g. via `[{...}] * 3`, which also aliases one dict three
        # times) collapse to a single distinct disconnection and never trip
        # the >=3-distinct escalation line this test is meant to check.
        failures = {TARGET: [
            {"reactants": [R1], "reason": "fail A"},
            {"reactants": [R2], "reason": "fail B"},
            {"reactants": [_c("O=C(F)c1ccccc1")], "reason": "fail C"},
        ]}
        result = current_mol_rejection_block(TARGET, failures, flags)
        assert "fundamentally different" in result.lower()

    def test_no_escalation_warning_below_three(self):
        flags = AblationFlags()
        failures = {TARGET: [{"reactants": [R1], "reason": "fail"}] * 2}
        result = current_mol_rejection_block(TARGET, failures, flags)
        assert "fundamentally" not in result.lower()


# ── build_user_prompt with molecule_canon ──────────────────────────────

class TestBuildUserPromptWithMolCanon:

    def test_uses_per_mol_block_when_mol_canon_provided(self):
        failures = {TARGET: [{"reactants": [R1, R2], "reason": "atom count"}]}
        flags = AblationFlags()
        prompt = build_user_prompt(
            "UNSOLVED: " + TARGET, None, [], [],
            failures=failures, flags=flags, molecule_canon=TARGET,
        )
        assert TARGET in prompt
        assert "atom count" in prompt
        assert "[FAILED ATTEMPTS" not in prompt    # global heading must NOT appear

    def test_global_rejection_history_when_no_mol_canon(self):
        failures = {TARGET: [{"reactants": [R1, R2], "reason": "test reason"}]}
        flags = AblationFlags()
        prompt = build_user_prompt(
            "UNSOLVED: " + TARGET, None, [], [],
            failures=failures, flags=flags,
        )
        assert "FAILED ATTEMPTS" in prompt         # global heading appears

    def test_no_failure_block_when_no_failures_for_mol(self):
        failures = {INTER: [{"reactants": [R1], "reason": "cycle"}]}
        flags = AblationFlags()
        # molecule_canon=TARGET but TARGET has no failures
        prompt = build_user_prompt(
            "UNSOLVED: " + TARGET, None, [], [],
            failures=failures, flags=flags, molecule_canon=TARGET,
        )
        assert "REJECTED REACTANT SETS" not in prompt

    def test_backward_compat_no_mol_canon_no_failures(self):
        """Callers without molecule_canon and without failures get no rejection block."""
        prompt = build_user_prompt("UNSOLVED: CC", None, [], [])
        assert "FAILED" not in prompt
        assert "REJECTED" not in prompt

    def test_rejection_block_suppressed_by_flag_even_with_mol_canon(self):
        failures = {TARGET: [{"reactants": [R1], "reason": "test"}]}
        flags = AblationFlags(no_rejection_history=True)
        prompt = build_user_prompt(
            "UNSOLVED: " + TARGET, None, [], [],
            failures=failures, flags=flags, molecule_canon=TARGET,
        )
        assert "REJECTED" not in prompt


# ── RetroAgent._compute_temperature ───────────────────────────────────

class TestComputeTemperature:
    """Temperature escalates with prior _expand() CALLS for the current
    molecule — not failure/repeat count. Gating on calls keeps the number of
    escalation checkpoints independent of n_samples (see _exhausted's
    docstring): with n_samples>1 a single call can yield several failures at
    once, so scaling off failure count would reach the 0.7 ceiling in far
    fewer calls than n_samples=1 does."""

    def _make_agent(self):
        from retro_mem.agent.loop_mistral import RetroAgent
        with patch.dict(os.environ, {"MISTRAL_API_KEY": "test"}):
            return RetroAgent(building_blocks={R1, R2})

    def test_base_temperature_with_no_failures(self):
        agent = self._make_agent()
        assert agent._compute_temperature(TARGET) == pytest.approx(0.3)

    def test_temperature_increases_with_calls(self):
        agent = self._make_agent()
        agent._expand_calls[TARGET] = 2
        assert agent._compute_temperature(TARGET) == pytest.approx(0.5)

    def test_temperature_capped_at_0_7(self):
        agent = self._make_agent()
        agent._expand_calls[TARGET] = 10
        assert agent._compute_temperature(TARGET) == pytest.approx(0.7)

    def test_temperature_zero_failures_different_mol(self):
        agent = self._make_agent()
        agent._expand_calls[INTER] = 5
        # TARGET has no prior calls — base temp
        assert agent._compute_temperature(TARGET) == pytest.approx(0.3)


# ── Exact-repeat drop in _integrate_steps ────────────────────────────

class TestExactRepeatDrop:
    """A reactant-set already in _failures must be discarded before verify_step."""

    def _make_agent(self):
        from retro_mem.agent.loop_mistral import RetroAgent
        with patch.dict(os.environ, {"MISTRAL_API_KEY": "test"}):
            return RetroAgent(building_blocks={R1, R2})

    def test_exact_repeat_not_submitted_to_verify(self):
        agent = self._make_agent()
        agent._failures[TARGET] = [{"reactants": [R1, R2], "reason": "prior failure"}]
        graph = AOGraph(TARGET, {R1, R2})

        steps = [{"product": TARGET, "reactants": [R1, R2]}]
        with patch("retro_mem.agent.loop_mistral.verify_step") as mock_verify:
            agent._integrate_steps(graph, steps)
            mock_verify.assert_not_called()

    def test_exact_repeat_order_insensitive(self):
        """frozenset comparison: R2+R1 and R1+R2 are the same repeat."""
        agent = self._make_agent()
        agent._failures[TARGET] = [{"reactants": [R1, R2], "reason": "prior"}]
        graph = AOGraph(TARGET, {R1, R2})

        # Propose in reversed order
        steps = [{"product": TARGET, "reactants": [R2, R1]}]
        with patch("retro_mem.agent.loop_mistral.verify_step") as mock_verify:
            agent._integrate_steps(graph, steps)
            mock_verify.assert_not_called()

    def test_new_reactant_set_still_goes_to_verify(self):
        agent = self._make_agent()
        agent._failures[TARGET] = [{"reactants": [R1, R2], "reason": "prior"}]
        graph = AOGraph(TARGET, {R1, R2})

        # Propose a DIFFERENT reactant set
        novel_r = _c("O=C(F)c1ccccc1")   # benzoyl fluoride — not in prior failures
        steps = [{"product": TARGET, "reactants": [novel_r, R2]}]

        with patch("retro_mem.agent.loop_mistral.verify_step",
                   return_value=(False, "test gate", [])) as mock_verify:
            agent._integrate_steps(graph, steps)
            mock_verify.assert_called_once()

    def test_no_prior_failures_allows_verify(self):
        agent = self._make_agent()
        # No failures recorded yet
        graph = AOGraph(TARGET, {R1, R2})
        steps = [{"product": TARGET, "reactants": [R1, R2]}]
        with patch("retro_mem.agent.loop_mistral.verify_step",
                   return_value=(True, "ok", [R1, R2])) as mock_verify:
            agent._integrate_steps(graph, steps)
            mock_verify.assert_called_once()

    def test_exact_repeat_increments_repeats_on_matching_entry(self):
        agent = self._make_agent()
        agent._failures[TARGET] = [{"reactants": [R1, R2], "reason": "prior failure"}]
        graph = AOGraph(TARGET, {R1, R2})

        steps = [{"product": TARGET, "reactants": [R1, R2]}]
        with patch("retro_mem.agent.loop_mistral.verify_step") as mock_verify:
            agent._integrate_steps(graph, steps)
            mock_verify.assert_not_called()

        assert agent._failures[TARGET][0]["repeats"] == 1

    def test_repeats_accumulates_across_multiple_exact_repeats(self):
        agent = self._make_agent()
        agent._failures[TARGET] = [{"reactants": [R1, R2], "reason": "prior failure"}]
        graph = AOGraph(TARGET, {R1, R2})
        steps = [{"product": TARGET, "reactants": [R1, R2]}]

        with patch("retro_mem.agent.loop_mistral.verify_step"):
            agent._integrate_steps(graph, steps)
            agent._integrate_steps(graph, steps)
            agent._integrate_steps(graph, steps)

        assert agent._failures[TARGET][0]["repeats"] == 3

    def test_repeats_only_increments_matching_reactant_set(self):
        """A repeat of set A must not bump the repeats count on an unrelated
        failure entry for a different set on the same molecule."""
        agent = self._make_agent()
        novel_r = _c("O=C(F)c1ccccc1")
        agent._failures[TARGET] = [
            {"reactants": [R1, R2], "reason": "prior A"},
            {"reactants": [novel_r, R2], "reason": "prior B"},
        ]
        graph = AOGraph(TARGET, {R1, R2})
        steps = [{"product": TARGET, "reactants": [R1, R2]}]

        with patch("retro_mem.agent.loop_mistral.verify_step"):
            agent._integrate_steps(graph, steps)

        assert agent._failures[TARGET][0]["repeats"] == 1
        assert agent._failures[TARGET][1].get("repeats", 0) == 0

    def test_repeats_surfaces_in_rejection_block(self):
        """End-to-end: the repeats count set by the exact-repeat guard must
        make current_mol_rejection_block emit the escalation line."""
        agent = self._make_agent()
        agent._failures[TARGET] = [{"reactants": [R1, R2], "reason": "prior failure"}]
        graph = AOGraph(TARGET, {R1, R2})
        steps = [{"product": TARGET, "reactants": [R1, R2]}]

        with patch("retro_mem.agent.loop_mistral.verify_step"):
            agent._integrate_steps(graph, steps)
            agent._integrate_steps(graph, steps)

        block = current_mol_rejection_block(TARGET, agent._failures, AblationFlags())
        assert "re-proposed 2x AFTER rejection" in block


# ── Per-target failure isolation ──────────────────────────────────────

class TestFailuresPerTarget:
    """Failures from one solve() call must not bleed into the next."""

    def _make_agent(self):
        from retro_mem.agent.loop_mistral import RetroAgent
        with patch.dict(os.environ, {"MISTRAL_API_KEY": "test"}):
            return RetroAgent(building_blocks={R1, R2})

    def test_failures_cleared_at_start_of_new_solve(self):
        """solve() clears failures from prior targets regardless of outcome."""
        from retro_mem.agent.loop_mistral import RetroAgent

        agent = self._make_agent()
        # Pre-pollute from a fictional previous run
        agent._failures["CC(=O)Cl"] = [{"reactants": ["CC", "Cl"], "reason": "prior"}]

        # Root is never immediately declared solved (requires at least one step),
        # so solve() always calls _expand() at least once. This test is about
        # the RESET at the top of solve(), not search behavior, so _expand is
        # mocked to a no-op rather than letting it run a real search — without
        # this, _make_agent()'s API-key patch targets the wrong env var
        # (MISTRAL_API_KEY, not the MISTRAL_API_KEY3 the client actually reads),
        # so it silently makes real network calls and the outcome (and thus
        # whether _failures ends up empty) depends on live model behavior.
        with patch.object(RetroAgent, "_expand", lambda self, graph, smiles: None):
            agent.solve(R2)
        assert agent._failures == {}

    def test_failures_accumulated_during_solve_are_cleared_on_next_solve(self):
        from retro_mem.agent.loop_mistral import RetroAgent

        agent = self._make_agent()
        # Manually simulate accumulated failures from a previous solve
        agent._failures[TARGET] = [{"reactants": [R1, "CC"], "reason": "fake"}]

        # Start a new solve — failures must be wiped before the new search.
        # _expand mocked to a no-op — see the sibling test above for why.
        with patch.object(RetroAgent, "_expand", lambda self, graph, smiles: None):
            agent.solve(R2)
        assert agent._failures == {}


# ── Failures never enter Tier-2 (regression guard from CP1) ──────────

class TestFailuresStillNotInTier2:
    """CP2 changes must not accidentally introduce failures into Qdrant."""

    def _make_agent(self):
        from retro_mem.agent.loop_mistral import RetroAgent
        with patch.dict(os.environ, {"MISTRAL_API_KEY": "test"}):
            return RetroAgent(building_blocks={R1, R2})

    def test_exact_repeat_drop_does_not_admit_to_tier2(self):
        agent = self._make_agent()
        agent._failures[TARGET] = [{"reactants": [R1, R2], "reason": "prior"}]
        graph = AOGraph(TARGET, {R1, R2})

        steps = [{"product": TARGET, "reactants": [R1, R2]}]
        agent._integrate_steps(graph, steps)

        assert agent.memory.n_admitted == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
