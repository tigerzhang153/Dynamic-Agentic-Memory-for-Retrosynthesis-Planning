"""
Tests for the inventory stock backend (retro_mem/stock/inventory_stock.py).

These hit the cached canonical-SMILES set built from data/inventory.pkl —
skipped automatically if neither the cache nor the source pickle is present locally.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pathlib import Path

import pytest

from retro_mem.stock.inventory_stock import (
    DEFAULT_CACHE_DIR,
    INVENTORY_CACHE_FILENAME,
    INVENTORY_SOURCE_PATH,
    MIN_EXPECTED_ROWS,
    load_inventory_stock,
    set_active_stock,
    in_stock,
    in_stock_or_reagent,
)

CACHE_PATH = Path(DEFAULT_CACHE_DIR) / INVENTORY_CACHE_FILENAME

pytestmark = pytest.mark.skipif(
    not CACHE_PATH.exists() and not INVENTORY_SOURCE_PATH.exists(),
    reason=f"Inventory stock not available — need {CACHE_PATH} or {INVENTORY_SOURCE_PATH}",
)


@pytest.fixture(scope="module")
def loaded_stock():
    keys = load_inventory_stock(CACHE_PATH)
    set_active_stock(keys)
    return keys


class TestInStock:
    def test_known_building_blocks_in_stock(self, loaded_stock):
        assert in_stock("O=C(Cl)c1ccccc1")  # benzoyl chloride
        assert in_stock("c1ccccc1")          # benzene

    def test_invalid_smiles_returns_false(self, loaded_stock):
        assert not in_stock("not a smiles")


class TestCanonicalizationInvariance:
    def test_equivalent_smiles_give_same_result(self, loaded_stock):
        a, b = "OCCO", "C(CO)O"
        assert in_stock(a) == in_stock(b)


class TestLoader:
    def test_row_count_plausible(self):
        keys = load_inventory_stock(CACHE_PATH)
        assert len(keys) >= MIN_EXPECTED_ROWS

    def test_missing_source_fails_loudly(self, tmp_path):
        from retro_mem.stock.inventory_stock import extract_smiles_from_inventory
        with pytest.raises(FileNotFoundError):
            extract_smiles_from_inventory(tmp_path / "does_not_exist.pkl")


class TestReagentFallback:
    def test_reagent_not_in_inventory_still_terminates(self, loaded_stock):
        pbr3 = "BrP(Br)Br"
        assert in_stock_or_reagent(pbr3)


class TestAOGraphIntegration:
    """A tree node whose canon is a stock molecule must be recognized as terminal —
    tree-node identity (canonical SMILES) and stock membership (canonical SMILES) use the
    same canonical form here, unlike the InChIKey-keyed ZINC backend."""

    def test_stock_molecule_becomes_terminal_or_node(self, loaded_stock):
        from retro_mem.tree.graph import AOGraph

        graph = AOGraph("CC(=O)Nc1ccc(O)cc1", building_blocks=set(),
                         terminal_check=in_stock_or_reagent)
        node = graph.get_or_create_or("O=C(Cl)c1ccccc1")  # benzoyl chloride
        assert node.solved is True
