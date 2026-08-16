"""
Tests for the PaRoutes evaluation framework (retro_mem.paroutes).
Run with: python -m pytest retro_mem/tests/test_paroutes.py -v
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest
from pathlib import Path

from rdkit import Chem


def _canon(smi):
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol) if mol else smi


_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "paroutes"
_HAS_DATA = _DATA_DIR.exists() and (_DATA_DIR / "targets_n1.txt").exists()


# ---------------------------------------------------------------------------
# route_tree_to_steps — tree flattening
# ---------------------------------------------------------------------------

class TestRouteTreeToSteps:
    def test_leaf_only_tree_has_no_steps(self):
        """A mol node with no children (already in stock) contributes zero
        reaction steps."""
        from retro_mem.paroutes.compare import route_tree_to_steps
        tree = {"smiles": "CCO", "type": "mol", "in_stock": True}
        assert route_tree_to_steps(tree) == []

    def test_single_step_tree(self):
        """The worked example from PaRoutes' own analysis/README.md:
        one reaction combining two in-stock reactants into the target."""
        from retro_mem.paroutes.compare import route_tree_to_steps
        tree = {
            "smiles": "CCCCOc1ccc(CC(=O)N(C)O)cc1",
            "type": "mol",
            "in_stock": False,
            "children": [
                {
                    "type": "reaction",
                    "children": [
                        {"smiles": "CCCCOc1ccc(CC(=O)Cl)cc1", "type": "mol", "in_stock": True},
                        {"smiles": "CNO", "type": "mol", "in_stock": True},
                    ],
                }
            ],
        }
        steps = route_tree_to_steps(tree)
        assert len(steps) == 1
        assert steps[0]["product"] == _canon("CCCCOc1ccc(CC(=O)N(C)O)cc1")
        assert set(steps[0]["reactants"]) == {
            _canon("CCCCOc1ccc(CC(=O)Cl)cc1"), _canon("CNO"),
        }

    def test_multi_step_tree_recurses_into_reactants(self):
        """A reactant that is itself synthesized (has its own children) must
        contribute its own step, in addition to the top-level step."""
        from retro_mem.paroutes.compare import route_tree_to_steps
        tree = {
            "smiles": "CCOC(C)=O",  # ethyl acetate
            "type": "mol",
            "in_stock": False,
            "children": [
                {
                    "type": "reaction",
                    "children": [
                        {
                            "smiles": "CCO",  # ethanol, itself made from an upstream step
                            "type": "mol",
                            "in_stock": False,
                            "children": [
                                {
                                    "type": "reaction",
                                    "children": [
                                        {"smiles": "C=C", "type": "mol", "in_stock": True},
                                        {"smiles": "O", "type": "mol", "in_stock": True},
                                    ],
                                }
                            ],
                        },
                        {"smiles": "CC(=O)Cl", "type": "mol", "in_stock": True},
                    ],
                }
            ],
        }
        steps = route_tree_to_steps(tree)
        assert len(steps) == 2
        # Building-blocks-first ordering, matching AOGraph.extract_subtree().
        assert steps[0]["product"] == _canon("CCO")
        assert steps[1]["product"] == _canon("CCOC(C)=O")


# ---------------------------------------------------------------------------
# compare_routes — route scoring
# ---------------------------------------------------------------------------

class TestCompareRoutes:
    STEP_A = {"product": _canon("CCOC(C)=O"), "reactants": [_canon("CCO"), _canon("CC(=O)Cl")]}
    STEP_B = {"product": _canon("CCO"), "reactants": [_canon("C=C"), _canon("O")]}
    STEP_C = {"product": _canon("CC(C)=O"), "reactants": [_canon("CC(O)C")]}

    def test_identical_routes_are_exact_match(self):
        from retro_mem.paroutes.compare import compare_routes
        result = compare_routes([self.STEP_A, self.STEP_B], [self.STEP_A, self.STEP_B])
        assert result["exact_match"] is True
        assert result["step_precision"] == 1.0
        assert result["step_recall"] == 1.0
        assert result["step_f1"] == 1.0
        assert result["matched_steps"] == 2
        assert len(result["matched"]) == 2
        assert result["predicted_only"] == []
        assert result["reference_only"] == []

    def test_step_order_does_not_matter(self):
        from retro_mem.paroutes.compare import compare_routes
        result = compare_routes([self.STEP_B, self.STEP_A], [self.STEP_A, self.STEP_B])
        assert result["exact_match"] is True

    def test_partial_overlap(self):
        from retro_mem.paroutes.compare import compare_routes
        result = compare_routes([self.STEP_A, self.STEP_C], [self.STEP_A, self.STEP_B])
        assert result["exact_match"] is False
        assert result["matched_steps"] == 1
        assert result["step_precision"] == pytest.approx(0.5)
        assert result["step_recall"] == pytest.approx(0.5)
        assert result["step_f1"] == pytest.approx(0.5)
        assert result["matched"] == [self.STEP_A]
        assert result["predicted_only"] == [self.STEP_C]
        assert result["reference_only"] == [self.STEP_B]

    def test_disjoint_routes_score_zero(self):
        from retro_mem.paroutes.compare import compare_routes
        result = compare_routes([self.STEP_C], [self.STEP_A, self.STEP_B])
        assert result["exact_match"] is False
        assert result["matched_steps"] == 0
        assert result["step_precision"] == 0.0
        assert result["step_recall"] == 0.0
        assert result["step_f1"] == 0.0
        assert result["matched"] == []
        assert result["predicted_only"] == [self.STEP_C]
        assert set(s["product"] for s in result["reference_only"]) == \
            {self.STEP_A["product"], self.STEP_B["product"]}

    def test_duplicate_steps_deduped_before_comparison(self):
        """The same (product, reactant-set) appearing twice on one side
        (e.g. AOGraph.extract_route() reaching a shared intermediate via two
        parents) must not be double-counted."""
        from retro_mem.paroutes.compare import compare_routes
        result = compare_routes([self.STEP_A, dict(self.STEP_A)], [self.STEP_A])
        assert result["exact_match"] is True
        assert result["predicted_step_count"] == 1
        assert result["matched_steps"] == 1

    def test_empty_predicted_route(self):
        from retro_mem.paroutes.compare import compare_routes
        result = compare_routes([], [self.STEP_A])
        assert result["exact_match"] is False
        assert result["predicted_step_count"] == 0
        assert result["step_precision"] == 0.0
        assert result["step_recall"] == 0.0


class TestPrintRouteComparison:
    def test_prints_without_error(self, capsys):
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        from retro_mem.paroutes.compare import compare_routes
        from retro_mem.run_experiment_paroutes import print_route_comparison

        step_a = {"product": _canon("CCOC(C)=O"), "reactants": [_canon("CCO"), _canon("CC(=O)Cl")]}
        step_b = {"product": _canon("CCO"), "reactants": [_canon("C=C"), _canon("O")]}
        step_c = {"product": _canon("CC(C)=O"), "reactants": [_canon("CC(O)C")]}

        gt = compare_routes([step_a, step_c], [step_a, step_b])
        print_route_comparison(gt)
        out = capsys.readouterr().out
        assert "exact_match=False" in out
        assert "Matched (1/2 predicted, 1/2 reference)" in out
        assert "Predicted only" in out
        assert "Reference only" in out


# ---------------------------------------------------------------------------
# Isolation from retro_mem.stock (the default eMolecules framework)
# ---------------------------------------------------------------------------

class TestFrameworkIsolation:
    def test_loader_module_does_not_import_stock_mutators(self):
        """retro_mem.paroutes.loader must never call init_stock/
        build_inventory_cache/set_active_stock itself — the eMolecules
        framework's global stock state is only ever touched by the caller
        (run_experiment_paroutes.py), never implicitly by the loader."""
        import retro_mem.paroutes.loader as loader_mod
        for name in ("init_stock", "build_inventory_cache", "set_active_stock",
                     "in_stock", "in_stock_or_reagent", "get_terminal_check"):
            assert not hasattr(loader_mod, name), (
                f"retro_mem.paroutes.loader must not import {name} from "
                "retro_mem.stock — stock injection belongs to the caller."
            )

    def test_paroutes_data_dir_is_separate_from_default_stock_paths(self):
        from retro_mem.paroutes.loader import DATA_DIR
        from retro_mem.stock.inventory_stock import INVENTORY_SOURCE_PATH, DEFAULT_CACHE_DIR
        assert str(DATA_DIR) != str(INVENTORY_SOURCE_PATH)
        assert str(DATA_DIR) != str(DEFAULT_CACHE_DIR)
        assert not str(DATA_DIR).startswith(str(DEFAULT_CACHE_DIR))


# ---------------------------------------------------------------------------
# Real downloaded data — skipped if data/paroutes/ hasn't been populated
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAS_DATA, reason="data/paroutes not downloaded")
class TestRealData:
    def test_load_targets_n1(self):
        from retro_mem.paroutes import load_targets
        targets = load_targets("n1")
        assert len(targets) == 10000
        name, smi = targets[0]
        assert name == "paroutes_n1_0"
        assert Chem.MolFromSmiles(smi) is not None

    def test_load_stock_n1(self):
        from retro_mem.paroutes import load_stock
        stock = load_stock("n1")
        assert len(stock) > 1000
        assert all(isinstance(s, str) for s in stock)

    def test_load_reference_routes_n1_covers_all_targets(self):
        from retro_mem.paroutes import load_targets, load_reference_routes
        targets = load_targets("n1")
        routes = load_reference_routes("n1")
        assert len(routes) == len(targets)
        name, smi = targets[0]
        assert _canon(smi) in routes
        assert len(routes[_canon(smi)]) >= 1

    def test_invalid_route_set_rejected(self):
        from retro_mem.paroutes import load_targets
        with pytest.raises(ValueError):
            load_targets("n99")
