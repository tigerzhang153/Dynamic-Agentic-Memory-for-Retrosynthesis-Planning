"""
Tests for Fixes 1–4: reagent separation, resolve_species, reagent dict, leaf guard.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest
from rdkit import Chem

from retro_mem.agent.resolve import resolve_species, resolve_reactants
from retro_mem.reagents import REAGENT_FORMULAS, reagent_smiles_set
from retro_mem.operators.verify import verify_step
from retro_mem.tree.graph import AOGraph
from retro_mem.tree.node import canonicalize


# ── Fix 2: resolve_species ─────────────────────────────────────────

class TestResolveSpecies:
    """resolve_species must resolve condensed formulas via REAGENT_FORMULAS dict."""

    @pytest.mark.parametrize("formula,expected_smiles", [
        ("SOCl2",  "O=S(Cl)Cl"),
        ("KF",     "[K+].[F-]"),
        ("Br2",    "BrBr"),
        ("NaBH4",  "[BH4-].[Na+]"),
        ("PBr3",   "BrP(Br)Br"),
        ("NaOH",   "[Na+].[OH-]"),
        ("AlCl3",  "Cl[Al](Cl)Cl"),
        ("CrO3",   "O=[Cr](=O)=O"),
        ("mCPBA",  "OOC(=O)c1cccc(Cl)c1"),
        ("H2O",    "O"),
        ("NH3",    "N"),
        ("HCl",    "Cl"),
    ])
    def test_reagent_formulas(self, formula, expected_smiles):
        result = resolve_species(formula)
        assert result is not None, f"resolve_species('{formula}') returned None"
        expected_canon = Chem.MolToSmiles(Chem.MolFromSmiles(expected_smiles))
        assert result == expected_canon, (
            f"resolve_species('{formula}') = '{result}', expected '{expected_canon}'"
        )

    def test_valid_smiles_passthrough(self):
        result = resolve_species("c1ccccc1")
        assert result == "c1ccccc1"

    def test_canonical_round_trip(self):
        result = resolve_species("OCC")
        assert result == "CCO"

    def test_invalid_returns_none(self):
        result = resolve_species("ZZZZNOTACHEMICAL999")
        assert result is None

    def test_empty_returns_none(self):
        assert resolve_species("") is None
        assert resolve_species("  ") is None

    def test_resolve_reactants_uses_reagent_dict(self):
        """resolve_reactants should now resolve SOCl2 via the dict."""
        resolved, failed = resolve_reactants(["SOCl2", "CCO"], mode="smiles")
        assert len(failed) == 0
        assert len(resolved) == 2
        assert "CCO" in resolved


# ── Fix 3: REAGENT_FORMULAS dict completeness ──────────────────────

class TestReagentDict:
    def test_all_values_are_valid_smiles(self):
        for formula, smi in REAGENT_FORMULAS.items():
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None, f"REAGENT_FORMULAS['{formula}'] = '{smi}' is invalid SMILES"

    def test_reagent_smiles_set_nonempty(self):
        rset = reagent_smiles_set()
        assert len(rset) > 50

    def test_key_reagents_present(self):
        for key in ["SOCl2", "PBr3", "KF", "Br2", "NaOH", "NaBH4",
                     "AlCl3", "CrO3", "mCPBA", "SeO2", "NBS", "TsCl"]:
            assert key in REAGENT_FORMULAS, f"Missing key reagent: {key}"


# ── Fix 1: reagent bypass in verification ──────────────────────────

class TestReagentBypass:
    """NOTE: verify_step's signature never accepts a `reagents` list at all —
    reagents are excluded upstream, before this function is ever called (see
    loop_mistral._integrate_steps). So "bypassing reagents" just means: a
    normal, atom-complete reaction (no atom-donating species omitted) passes
    verification regardless of whatever non-atom-donating reagents (a base,
    a catalyst, a solvent) would accompany it in a full step listing.

    The ORIGINAL versions of these two tests used product='O=C(Cl)c1ccccc1'
    with only benzoic acid as the reactant — i.e. dropping SOCl2 entirely.
    That's wrong under this codebase's own atom-donor rule (see
    prompts.coverage_rule(): "SOCl2 DONATES the Cl, so it belongs in
    reactants, not reagents") — SOCl2 supplies the product's Cl atom, so a
    step omitting it correctly fails coverage. Replaced with reactions where
    every product atom genuinely does have a reactant-side source.
    """

    def test_step_not_rejected_for_reagents(self):
        """A normal, atom-complete acylation should pass verification even
        though real bases/solvents (never passed to verify_step) accompany
        it in a full step listing."""
        product = "O=C(Nc1ccccc1)C1CCNCC1"
        reactants = ["Nc1ccccc1", "O=C(Cl)C1CCNCC1"]
        ok, reason, _ = verify_step(product, reactants)
        assert ok, f"Step should pass with reagents excluded: {reason}"

    def test_atom_balance_ignores_reagents(self):
        """Atom count balance must be computed over reactants only, and must
        pass for a normal, atom-complete esterification."""
        product = "CCOC(=O)c1ccccc1"
        reactants_only = ["CCO", "OC(=O)c1ccccc1"]
        ok, _, _ = verify_step(product, reactants_only)
        assert ok


# ── Fix 4: terminal leaf guard ─────────────────────────────────────

class TestTerminalLeafGuard:
    def _make_graph(self):
        bb = {"OCCCO", "O=C(Cl)c1ccccc1"}
        reagents = reagent_smiles_set()
        return AOGraph("O=C(OCCCO)c1ccccc1", bb, reagents=reagents)

    def test_building_block_is_terminal(self):
        graph = self._make_graph()
        node = graph.get_or_create_or("OCCCO")
        assert node.solved, "Building block OCCCO should be solved (terminal)"

    def test_reagent_is_terminal(self):
        graph = self._make_graph()
        socl2_canon = canonicalize("O=S(Cl)Cl")
        node = graph.get_or_create_or(socl2_canon)
        assert node.solved, "Reagent SOCl2 should be solved (terminal)"

    def test_reagent_not_expanded(self):
        """A reagent in the graph should not appear in unsolved_or_nodes."""
        graph = self._make_graph()
        socl2_canon = canonicalize("O=S(Cl)Cl")
        graph.get_or_create_or(socl2_canon)
        unsolved = [n.canon for n in graph.unsolved_or_nodes()]
        assert socl2_canon not in unsolved

    def test_no_disconnection_for_terminal(self):
        """Adding a disconnection whose product is a terminal should not
        produce unsolved children (the product itself stays solved)."""
        graph = self._make_graph()
        occco = graph.get_or_create_or("OCCCO")
        assert occco.solved
        assert len(occco.children) == 0


class TestDuplicateAndNodeGuard:
    """A re-proposed disconnection with the same reactant set (any order)
    must be rejected, not silently re-added — this is what stops a stuck
    LLM from spinning on the same wrong answer indefinitely."""

    def _make_graph(self):
        bb = {"CC", "CCO"}
        return AOGraph("CCOC(=O)C", bb)

    def test_exact_repeat_rejected(self):
        graph = self._make_graph()
        target = graph.get_or_create_or("CCOC(=O)C")
        first = graph.add_and_node(target, "CCOC(=O)C>>CC.CCO", ["CC", "CCO"])
        assert first is not None
        second = graph.add_and_node(target, "CCOC(=O)C>>CC.CCO", ["CC", "CCO"])
        assert second is None
        assert len(target.children) == 1

    def test_reordered_repeat_rejected(self):
        """Same reactant set in a different order is still a duplicate."""
        graph = self._make_graph()
        target = graph.get_or_create_or("CCOC(=O)C")
        first = graph.add_and_node(target, "CCOC(=O)C>>CC.CCO", ["CC", "CCO"])
        assert first is not None
        second = graph.add_and_node(target, "CCOC(=O)C>>CCO.CC", ["CCO", "CC"])
        assert second is None
        assert len(target.children) == 1

    def test_different_reactant_set_allowed(self):
        graph = self._make_graph()
        target = graph.get_or_create_or("CCOC(=O)C")
        first = graph.add_and_node(target, "CCOC(=O)C>>CC.CCO", ["CC", "CCO"])
        assert first is not None
        second = graph.add_and_node(target, "CCOC(=O)C>>CCC.O", ["CCC", "O"])
        assert second is not None
        assert len(target.children) == 2


# ── Regression: uspto_1 ────────────────────────────────────────────

class TestRegression:
    def test_uspto_1_single_step(self):
        """uspto_1: O=C(OCCCO)c1ccccc1 should solve in one step to
        O=C(Cl)c1ccccc1 + OCCCO, both in building blocks."""
        bb = {"OCCCO", "O=C(Cl)c1ccccc1"}
        reagents = reagent_smiles_set()
        graph = AOGraph("O=C(OCCCO)c1ccccc1", bb, reagents=reagents)

        product_canon = canonicalize("O=C(OCCCO)c1ccccc1")
        r1 = canonicalize("O=C(Cl)c1ccccc1")
        r2 = canonicalize("OCCCO")

        parent = graph.get_or_create_or(product_canon)
        and_node = graph.add_and_node(
            parent, f"{product_canon}>>{r1}.{r2}", [r1, r2]
        )
        assert and_node is not None
        graph.backpropagate(and_node)
        assert graph.is_solved()

        route = graph.extract_route()
        assert len(route) == 1
        assert set(route[0]["reactants"]) == {r1, r2}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
