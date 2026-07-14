"""
Tests for the ZINC stock backend (retro_mem/stock/zinc_stock.py).

These hit the real downloaded zinc_stock_17_04_20.hdf5 in data/stock/ —
skipped automatically if the file isn't present locally.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pathlib import Path

import pytest

from retro_mem.stock.zinc_stock import (
    DEFAULT_CACHE_DIR,
    ZINC_STOCK_FILENAME,
    MIN_EXPECTED_ROWS,
    load_zinc_stock,
    set_active_stock,
    in_stock,
    in_stock_or_reagent,
)

STOCK_PATH = Path(DEFAULT_CACHE_DIR) / ZINC_STOCK_FILENAME

pytestmark = pytest.mark.skipif(
    not STOCK_PATH.exists(),
    reason=f"ZINC stock not downloaded at {STOCK_PATH} — run download_zinc_stock() first",
)


@pytest.fixture(scope="module")
def loaded_stock():
    keys = load_zinc_stock(STOCK_PATH)
    set_active_stock(keys)
    return keys


class TestInStock:
    def test_known_building_blocks_in_stock(self, loaded_stock):
        assert in_stock("O=C(Cl)c1ccccc1")  # benzoyl chloride
        assert in_stock("c1ccccc1")          # benzene

    def test_target_not_in_stock(self, loaded_stock):
        assert not in_stock("CC#CCCCNCc1ccccc1")

    def test_invalid_smiles_returns_false(self, loaded_stock):
        assert not in_stock("not a smiles")


class TestCanonicalizationInvariance:
    def test_equivalent_smiles_give_same_inchikey_and_result(self, loaded_stock):
        from rdkit import Chem
        a, b = "OCCO", "C(CO)O"
        key_a = Chem.MolToInchiKey(Chem.MolFromSmiles(a))
        key_b = Chem.MolToInchiKey(Chem.MolFromSmiles(b))
        assert key_a == key_b
        assert in_stock(a) == in_stock(b)


class TestLoader:
    def test_row_count_plausible(self):
        keys = load_zinc_stock(STOCK_PATH)
        assert len(keys) >= MIN_EXPECTED_ROWS

    def test_missing_file_fails_loudly(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_zinc_stock(tmp_path / "does_not_exist.hdf5")

    def test_empty_file_fails_loudly(self, tmp_path):
        empty = tmp_path / "empty.hdf5"
        empty.write_bytes(b"")
        with pytest.raises(FileNotFoundError):
            load_zinc_stock(empty)


class TestReagentFallback:
    def test_reagent_not_in_zinc_still_terminates(self, loaded_stock):
        pbr3 = "BrP(Br)Br"
        assert not in_stock(pbr3)
        assert in_stock_or_reagent(pbr3)

    def test_stock_molecule_terminates_via_or(self, loaded_stock):
        assert in_stock_or_reagent("O=C(Cl)c1ccccc1")


class TestAOGraphIntegration:
    """A tree node whose canon is a stock molecule must be recognized as terminal —
    the requirement that tree-node identity (canonical SMILES) and stock membership
    (InChIKey) stay consistent despite using different canonical forms."""

    def test_stock_molecule_becomes_terminal_or_node(self, loaded_stock):
        from retro_mem.tree.graph import AOGraph

        graph = AOGraph("CC(=O)Nc1ccc(O)cc1", building_blocks=set(),
                         terminal_check=in_stock_or_reagent)
        node = graph.get_or_create_or("O=C(Cl)c1ccccc1")  # benzoyl chloride, in ZINC
        assert node.solved is True

    def test_non_stock_molecule_not_terminal(self, loaded_stock):
        from retro_mem.tree.graph import AOGraph

        graph = AOGraph("CC(=O)Nc1ccc(O)cc1", building_blocks=set(),
                         terminal_check=in_stock_or_reagent)
        node = graph.get_or_create_or("CC#CCCCNCc1ccccc1")
        assert node.solved is False
