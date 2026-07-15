"""
Unit tests for prompt components and reactant resolver.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest
from retro_mem.agent.prompts import (
    AblationFlags,
    role, task, output_format, requirements, plan,
    rag, rejection_history,
    build_system_prompt, build_user_prompt,
)
from retro_mem.agent.resolve import resolve_reactant, resolve_reactants


# ── Component toggle tests ──────────────────────────────────────────

class TestRole:
    def test_renders_when_on(self):
        flags = AblationFlags()
        assert "retrosynthetic chemist" in role(flags)

    def test_omits_when_off(self):
        flags = AblationFlags(no_role=True)
        assert role(flags) == ""


class TestTask:
    def test_renders_when_on(self):
        flags = AblationFlags()
        assert "ONE backward reaction" in task(flags)

    def test_omits_when_off(self):
        flags = AblationFlags(no_task=True)
        assert task(flags) == ""


class TestOutputFormat:
    def test_smiles_mode(self):
        flags = AblationFlags(name_vs_smiles="smiles")
        fmt = output_format(flags)
        assert "SMILES" in fmt
        assert "IUPAC" not in fmt

    def test_name_mode(self):
        flags = AblationFlags(name_vs_smiles="name")
        fmt = output_format(flags)
        assert "IUPAC" in fmt or "name" in fmt


class TestRequirements:
    def test_smiles_mode_mentions_rdkit(self):
        flags = AblationFlags(name_vs_smiles="smiles")
        req = requirements(flags)
        assert "RDKit" in req

    def test_name_mode_mentions_iupac(self):
        flags = AblationFlags(name_vs_smiles="name")
        req = requirements(flags)
        assert "IUPAC" in req

    def test_no_reaction_smiles_instruction(self):
        flags = AblationFlags()
        req = requirements(flags)
        assert "reaction_smiles" in req


class TestPlan:
    def test_renders_when_on(self):
        flags = AblationFlags()
        assert "disconnection sites" in plan(flags)

    def test_omits_when_off(self):
        flags = AblationFlags(no_plan=True)
        assert plan(flags) == ""


class TestRag:
    def test_renders_knowledge_hits(self):
        flags = AblationFlags()
        hits = [{"product": "CC(=O)O", "reactants": ["C", "O"], "source": "uspto", "tanimoto": 0.9}]
        result = rag(hits, [], flags)
        assert "LITERATURE PRECEDENTS" in result
        assert "uspto" in result
        assert "sim=0.9" in result

    def test_renders_memory_hits(self):
        flags = AblationFlags()
        mem = [{"product": "CCO", "reactants": ["C", "O"], "solved": True}]
        result = rag([], mem, flags)
        assert "PRIOR SEARCH" in result
        assert "✓ solved" in result

    def test_omits_when_off(self):
        flags = AblationFlags(no_rag=True)
        result = rag([{"product": "X", "reactants": ["Y"], "source": "z"}], [], flags)
        assert result == ""

    def test_labels_as_reference_data(self):
        flags = AblationFlags()
        hits = [{"product": "CC", "reactants": ["C"], "source": "uspto"}]
        result = rag(hits, [], flags)
        assert "reference data" in result.lower()


class TestRagSubtreeHits:
    """rag() rendering of subtree-shaped memory hits (EpisodicStore.admit_subtree)."""

    TWO_STEP_SUBTREE = {
        "root": "CCOC(=O)c1ccccc1",
        # Stored leaves-first (as extract_subtree returns them).
        "steps": [
            {"product": "O=C(O)c1ccccc1", "reactants": ["O=C(Cl)c1ccccc1", "O"],
             "reaction_smiles": ""},
            {"product": "CCOC(=O)c1ccccc1", "reactants": ["O=C(O)c1ccccc1", "CCO"],
             "reaction_smiles": ""},
        ],
        "leaves": ["O=C(Cl)c1ccccc1", "O", "CCO"],
        "depth": 2,
        "solved": True,
    }

    def test_renders_subtree_as_multi_step_path(self):
        flags = AblationFlags()
        result = rag([], [self.TWO_STEP_SUBTREE], flags)
        assert "PRIOR SEARCH" in result
        assert "SUBTREE root=CCOC(=O)c1ccccc1" in result
        assert "✓ solved" in result

    def test_renders_root_first_not_leaves_first(self):
        """Steps are stored leaves-first; the rendered path must be top-down
        (root's own disconnection first) so it reads like a route."""
        flags = AblationFlags()
        result = rag([], [self.TWO_STEP_SUBTREE], flags)
        root_line_idx = result.index("CCOC(=O)c1ccccc1 >> O=C(O)c1ccccc1.CCO")
        intermediate_line_idx = result.index("O=C(O)c1ccccc1 >> O=C(Cl)c1ccccc1.O")
        assert root_line_idx < intermediate_line_idx

    def test_shows_leaves_bottom_out_in_stock(self):
        flags = AblationFlags()
        result = rag([], [self.TWO_STEP_SUBTREE], flags)
        assert "bottoms out in stock" in result
        assert "O=C(Cl)c1ccccc1" in result

    def test_caps_steps_per_exemplar(self):
        flags = AblationFlags()
        long_steps = [
            {"product": f"P{i}", "reactants": [f"R{i}"], "reaction_smiles": ""}
            for i in range(6)
        ]
        hit = {"root": "P5", "steps": long_steps, "leaves": ["R0"], "depth": 6, "solved": True}
        result = rag([], [hit], flags)
        assert result.count(">>") == 4  # capped at _MAX_STEPS_PER_SUBTREE_HIT
        assert "+2 more step(s)" in result

    def test_unsolved_subtree_tagged(self):
        flags = AblationFlags()
        hit = dict(self.TWO_STEP_SUBTREE, solved=False)
        result = rag([], [hit], flags)
        assert "✗ unsolved" in result

    def test_flat_and_subtree_hits_can_mix(self):
        """A flat reaction hit and a subtree hit both render correctly in the
        same call (defensive: a run only ever produces one shape in practice,
        but rag() should not assume homogeneity)."""
        flags = AblationFlags()
        flat_hit = {"product": "CCO", "reactants": ["C", "O"], "solved": True}
        result = rag([], [flat_hit, self.TWO_STEP_SUBTREE], flags)
        assert "CCO >> C.O" in result
        assert "SUBTREE root=" in result

    def test_no_rag_still_ablates_subtree_hits(self):
        flags = AblationFlags(no_rag=True)
        result = rag([], [self.TWO_STEP_SUBTREE], flags)
        assert result == ""


class TestRejectionHistory:
    def test_renders_failures(self):
        flags = AblationFlags()
        failures = {"CC": [{"reactants": ["C", "C"], "reason": "atom count"}]}
        result = rejection_history(failures, flags)
        assert "FAILED" in result
        assert "atom count" in result

    def test_omits_when_off(self):
        flags = AblationFlags(no_rejection_history=True)
        failures = {"CC": [{"reactants": ["C"], "reason": "bad"}]}
        assert rejection_history(failures, flags) == ""

    def test_empty_failures(self):
        flags = AblationFlags()
        assert rejection_history({}, flags) == ""
        assert rejection_history(None, flags) == ""


# ── Assembler tests ─────────────────────────────────────────────────

class TestBuildSystemPrompt:
    def test_contains_role_and_format(self):
        flags = AblationFlags()
        sp = build_system_prompt(flags)
        assert "retrosynthetic" in sp
        assert '"steps"' in sp

    def test_no_role_omits_role(self):
        flags = AblationFlags(no_role=True)
        sp = build_system_prompt(flags)
        assert "retrosynthetic chemist" not in sp
        assert '"steps"' in sp  # format always present


class TestBuildUserPrompt:
    def test_contains_task_and_state(self):
        flags = AblationFlags()
        up = build_user_prompt("Target: CCO", None, [], [], flags=flags)
        assert "[TASK]" in up
        assert "[SEARCH STATE]" in up
        assert "Target: CCO" in up

    def test_no_task_omits_task(self):
        flags = AblationFlags(no_task=True)
        up = build_user_prompt("Target: CCO", None, [], [], flags=flags)
        assert "[TASK]" not in up
        assert "[SEARCH STATE]" in up

    def test_includes_mol_ctx(self):
        flags = AblationFlags()
        up = build_user_prompt("state", "Functional groups: ester", [], [], flags=flags)
        assert "MOLECULAR CONTEXT" in up
        assert "ester" in up

    def test_no_rag_omits_retrieval(self):
        flags = AblationFlags(no_rag=True)
        hits = [{"product": "X", "reactants": ["Y"], "source": "z"}]
        up = build_user_prompt("state", None, hits, [], flags=flags)
        assert "LITERATURE" not in up


# ── Resolver tests ──────────────────────────────────────────────────

class TestResolveReactant:
    def test_smiles_mode_canonical(self):
        result = resolve_reactant("c1ccccc1", mode="smiles")
        assert result == "c1ccccc1"

    def test_smiles_mode_invalid(self):
        result = resolve_reactant("not_a_smiles_XYZ", mode="smiles")
        assert result is None

    def test_smiles_mode_canonicalizes(self):
        result = resolve_reactant("OCC", mode="smiles")
        assert result == "CCO"

    def test_empty_string(self):
        assert resolve_reactant("", mode="smiles") is None
        assert resolve_reactant("  ", mode="smiles") is None


class TestResolveReactants:
    def test_all_valid(self):
        resolved, failed = resolve_reactants(["CCO", "CC(=O)O"], mode="smiles")
        assert len(resolved) == 2
        assert len(failed) == 0

    def test_mixed(self):
        resolved, failed = resolve_reactants(["CCO", "INVALID_XYZ"], mode="smiles")
        assert len(resolved) == 1
        assert len(failed) == 1
        assert "INVALID_XYZ" in failed

    def test_name_mode_benzoyl_chloride(self):
        result = resolve_reactant("benzoyl chloride", mode="name")
        if result is not None:
            assert result == "O=C(Cl)c1ccccc1"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
