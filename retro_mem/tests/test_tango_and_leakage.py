"""
Tests for the Tango*-style chemical value function (operators/similarity.py)
and the PaRoutes leakage-control hashing (operators/reaction_hash.py).
"""
import pytest
from rdkit import RDLogger

from retro_mem.operators.reaction_hash import (
    inchikey, reaction_hash, reference_product_keys,
)
from retro_mem.operators.similarity import (
    DEFAULT_C, StockSimilarityScorer, make_stock_scorer,
)
from retro_mem.tree.graph import AOGraph

RDLogger.DisableLog("rdApp.*")


# --------------------------------------------------------------- reaction_hash

def test_inchikey_shape_and_none_on_garbage():
    key = inchikey("CCO")
    assert key is not None and len(key) == 27 and key.count("-") == 2
    assert inchikey("not a molecule!!") is None


def test_reaction_hash_is_reactant_order_independent():
    """Reactant keys are sorted, so a corpus record listing its reactants in a
    different order than PaRoutes did still hashes equal — the whole point of
    sorting, since record order is an artifact of ingestion."""
    a = reaction_hash("CC(=O)OCC", ["CC(=O)O", "CCO"])
    b = reaction_hash("CC(=O)OCC", ["CCO", "CC(=O)O"])
    assert a is not None and a == b
    assert a.endswith(">>" + inchikey("CC(=O)OCC"))


def test_reaction_hash_distinguishes_different_reactions():
    esterification = reaction_hash("CC(=O)OCC", ["CC(=O)O", "CCO"])
    other = reaction_hash("CC(=O)OC", ["CC(=O)O", "CO"])
    assert esterification != other


def test_reaction_hash_none_when_any_component_unparseable():
    assert reaction_hash("CCO", ["@@bogus@@"]) is None
    assert reaction_hash("@@bogus@@", ["CCO"]) is None
    assert reaction_hash("CCO", []) is None


def test_reference_product_keys_extracts_product_side_only():
    hashes = {
        "AAAAAAAAAAAAAA-UHFFFAOYSA-N.BBBBBBBBBBBBBB-UHFFFAOYSA-N>>CCCCCCCCCCCCCC-UHFFFAOYSA-N",
        "DDDDDDDDDDDDDD-UHFFFAOYSA-N>>EEEEEEEEEEEEEE-UHFFFAOYSA-N",
    }
    assert reference_product_keys(hashes) == {
        "CCCCCCCCCCCCCC-UHFFFAOYSA-N",
        "EEEEEEEEEEEEEE-UHFFFAOYSA-N",
    }


def test_product_key_prefilter_cannot_drop_a_true_match():
    """The migration rejects records whose product key isn't a reference
    product before hashing reactants. That shortcut is only sound if every
    real match's product key is in the prefilter set."""
    h = reaction_hash("CC(=O)OCC", ["CC(=O)O", "CCO"])
    assert inchikey("CC(=O)OCC") in reference_product_keys({h})


# ------------------------------------------------------------------ similarity

STOCK = ["CCO", "CC(=O)O", "c1ccccc1", "CC(C)(C)OC(=O)O"]


def test_score_is_bounded_and_identity_scores_high():
    scorer = make_stock_scorer(STOCK)
    assert scorer("CCO") == pytest.approx(1.0)
    for smi in ["CCCCO", "c1ccccc1C", "CC(=O)OCC"]:
        assert 0.0 <= scorer(smi) <= 1.0


def test_closer_molecule_scores_higher():
    """The property the search actually depends on: a molecule nearer the
    stock set must outrank one further from it, or there is no gradient."""
    scorer = make_stock_scorer(STOCK)
    near = scorer("CCCO")                       # propanol vs ethanol in stock
    far = scorer("O=[Cr](=O)(O[Cl])=O")         # nothing like it in stock
    assert near > far


def test_unparseable_and_empty_goals_degrade_quietly():
    scorer = make_stock_scorer(STOCK)
    assert scorer("@@bogus@@") == 0.0
    assert make_stock_scorer([])("CCO") == 0.0


def test_c_zero_skips_mcs_and_still_ranks():
    fast = make_stock_scorer(STOCK, c=0.0)
    assert fast("CCO") == pytest.approx(1.0)
    assert fast("CCCO") > fast("O=[Cr](=O)(O[Cl])=O")


def test_results_are_cached():
    scorer = StockSimilarityScorer(STOCK)
    first = scorer("CCCCO")
    assert "CCCCO" in scorer._cache
    assert scorer("CCCCO") == first


def test_max_goals_truncates():
    assert len(StockSimilarityScorer(STOCK, max_goals=2)) == 2


# ------------------------------------------------------- AOGraph wiring

def _graph(**kwargs):
    g = AOGraph("CC(=O)OCC", set(), terminal_check=lambda s: s in {"CCO"}, **kwargs)
    parent = g.get_or_create_or("CC(=O)OCC")
    node = g.add_and_node(parent, "CC(=O)OCC>>CC(=O)O.CCO", ["CC(=O)O", "CCO"])
    return g, node


def test_default_alpha_reproduces_previous_behaviour():
    """alpha=1.0 must keep scoring identical to before chem_scorer existed:
    one of two reactants terminal -> 0.5, with no chemical contribution."""
    g, node = _graph()
    assert g.evaluate_and_node(node) == pytest.approx(0.5)

    g2, node2 = _graph(chem_scorer=lambda s: 1.0)
    assert g2.evaluate_and_node(node2) == pytest.approx(0.5)


def test_chem_scorer_contributes_when_alpha_below_one():
    g, node = _graph(alpha=0.5, chem_scorer=lambda s: 1.0)
    # 0.5 * f_avail(0.5) + 0.5 * f_chem(1.0)
    assert g.evaluate_and_node(node) == pytest.approx(0.75)


def test_chem_term_averages_over_reactants():
    scores = {"CC(=O)O": 0.0, "CCO": 1.0}
    g, node = _graph(alpha=0.0, chem_scorer=lambda s: scores[s])
    assert g.evaluate_and_node(node) == pytest.approx(0.5)


def test_chem_scorer_breaks_ties_f_avail_cannot():
    """The motivating case: two disconnections with identical f_avail (neither
    reactant in stock) that f_avail alone scores equal, and the chemical term
    separates."""
    def build(reactants, scorer):
        g = AOGraph("CC(=O)OCC", set(), terminal_check=lambda s: False,
                    alpha=0.5, chem_scorer=scorer)
        parent = g.get_or_create_or("CC(=O)OCC")
        node = g.add_and_node(parent, "rxn", reactants)
        return g.evaluate_and_node(node)

    scorer = make_stock_scorer(STOCK)
    promising = build(["CCCO", "CC(=O)OC"], scorer)
    unpromising = build(["O=[Cr](=O)(O[Cl])=O", "[Se](=O)=O"], scorer)
    assert promising > unpromising

    flat = build(["CCCO", "CC(=O)OC"], None)
    flat_other = build(["O=[Cr](=O)(O[Cl])=O", "[Se](=O)=O"], None)
    assert flat == flat_other  # what the search saw before this change
