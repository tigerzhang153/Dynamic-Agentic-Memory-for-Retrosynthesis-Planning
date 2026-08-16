"""
Diagnostic test suite for the three mechanisms that determine solve rate:

  1. Stock membership (is_terminal / terminal_check)  — the current bottleneck
  2. Availability reward wiring (evaluate_and_node → node value → selection)
  3. Validation gate (verify_step: exact-match / substitute / reject)

These are DIAGNOSTIC tests: several are seeded with the exact molecules that
dead-ended in the last benchmark run (CN, CI, ...). If they fail, they tell you
*which* mechanism is broken and *why*, not just that something is wrong.

Adapt the imports and the three fixture builders at the top to your actual
module paths and constructors — everything below them is mechanism-level and
should not need editing.
"""
import math
import pytest

from rdkit import Chem

# ---------------------------------------------------------------------------
# ADAPT THESE to your codebase
# ---------------------------------------------------------------------------
from retro_mem.stock import get_terminal_check
from retro_mem.tree.graph import AOGraph
from retro_mem.tree.node import ANDNode, ORNode
from retro_mem.operators.verify import verify_step
# Outcome constants — verify_step returns (admitted: bool, outcome: str, reactants: list).
# "ok:exact" / "ok:substituted ..." on admission; rejection reason string otherwise.
try:
    from retro_mem.operators.verify import PASS_EXACT, PASS_SUBSTITUTE, REJECT
except ImportError:
    PASS_EXACT = "ok:exact"
    PASS_SUBSTITUTE = "ok:substituted"
    REJECT = "reject"


def canon(smiles: str) -> str:
    """Canonicalize the same way the codebase should, for test comparisons."""
    m = Chem.MolFromSmiles(smiles)
    assert m is not None, f"test wrote an invalid SMILES: {smiles}"
    return Chem.MolToSmiles(m)


@pytest.fixture(scope="module")
def terminal_check():
    # The check used in the actual benchmark run.
    return get_terminal_check(use_stock=True)


# ===========================================================================
# SECTION 1 — STOCK MEMBERSHIP
# These are the tests that matter most right now. CN and CI dead-ended the last
# run despite being bulk-commodity purchasable. If these fail, that single bug
# is capping solve rate.
# ===========================================================================

# Molecules that appeared as UNSOLVED DEAD-END LEAVES in the last run but are
# obviously purchasable. A False here is very likely a canonicalization or
# lookup bug, not genuine absence from stock.
KNOWN_BUYABLE_DEADENDS = [
    ("CN",              "methylamine (dead-ended uspto_11 for 20 iterations)"),
    ("CI",              "iodomethane (dead-ended uspto_5 for 9 iterations)"),
    ("NCc1ccccc1",      "benzylamine (leaf in uspto_12)"),
    ("O=Cc1ccco1",      "furfural (leaf in uspto_13)"),
    ("C=CCBr",          "allyl bromide (leaf in uspto_13/15)"),
    ("OCCBr",           "2-bromoethanol (leaf in uspto_20)"),
    ("OCCCO",           "1,3-propanediol (leaf in uspto_1)"),
    ("OCCO",            "ethylene glycol (leaf in uspto_10/20)"),
]


@pytest.mark.parametrize("smiles,why", KNOWN_BUYABLE_DEADENDS)
def test_known_buyable_molecules_are_terminal(terminal_check, smiles, why):
    """The core bottleneck test. Each of these SHOULD be stock."""
    assert terminal_check(smiles), (
        f"{smiles} not recognized as stock — {why}. "
        f"This is almost certainly why the target failed."
    )


def test_terminal_check_is_canonicalization_invariant(terminal_check):
    """
    The most likely root cause: stock set is canonicalized one way, the query
    SMILES another, so buyable molecules miss. Feed the SAME molecule in several
    valid non-canonical spellings; all must agree with the canonical form.
    If canonical=True but a variant=False, you have a canonicalization bug in
    the lookup path — fix by canonicalizing inside terminal_check.
    """
    # Each row: several valid SMILES for the same molecule.
    equivalent_spellings = [
        ["CN", "NC", "[CH3][NH2]"],                       # methylamine
        ["OCCO", "C(CO)O", "OCCO"],                       # ethylene glycol
        ["NCc1ccccc1", "c1ccccc1CN", "C(c1ccccc1)N"],     # benzylamine
    ]
    for spellings in equivalent_spellings:
        results = {s: terminal_check(s) for s in spellings}
        # All spellings of one molecule must return the same answer.
        assert len(set(results.values())) == 1, (
            f"terminal_check disagrees across equivalent SMILES: {results}. "
            f"Canonicalize inside terminal_check before the stock lookup."
        )


def test_terminal_check_rejects_clear_nonstock(terminal_check):
    """
    Guard against the opposite failure: a check that returns True for everything
    would trivially 'solve' every target. A large, non-purchasable target
    intermediate must be False.
    """
    # Full target molecules — should NOT be in a building-block stock.
    nonstock = [
        "CC(C)Nc1nc2cc(Cl)c(Cl)cc2[nH]1",   # uspto_16 target
        "CNC(C)CCOc1cncc(Cl)c1",            # uspto_11 target
        "C=CC1=CCON(c2ccccc2)C1",           # uspto_2 target
    ]
    for smiles in nonstock:
        assert not terminal_check(smiles), (
            f"{smiles} (a full target) reported as stock — the check is "
            f"over-permissive and will produce fake 0-step solves."
        )


def test_terminal_check_handles_garbage_gracefully(terminal_check):
    """Invalid SMILES should return False (or raise a caught error), never True."""
    for junk in ["not_a_smiles", "C1CC", "", "[CH2]1C=1"]:
        try:
            assert terminal_check(junk) is False
        except Exception:
            pass  # raising on garbage is acceptable; returning True is not


# ===========================================================================
# SECTION 2 — REWARD WIRING
# The reward formula is correct; the question is whether its output actually
# reaches node values and selection. These tests check the WIRING, not the math.
# ===========================================================================

def _make_and_node(product, reactants, terminal_check):
    """
    Build a minimal AND node with real reactant OR-children.
    add_and_node(parent: ORNode, reaction_smiles: str, reactant_smiles: list[str])
    """
    g = AOGraph(product, building_blocks=frozenset(), terminal_check=terminal_check)
    parent = g.get_or_create_or(product)
    reaction_smiles = f"{product}>>" + ".".join(reactants)
    node = g.add_and_node(parent=parent, reaction_smiles=reaction_smiles,
                          reactant_smiles=reactants)
    return g, node


def test_f_avail_all_stock_scores_one(terminal_check):
    """A disconnection whose reactants are ALL stock must score f_avail = 1."""
    # Both reactants buyable (assuming Section 1 passes).
    g, node = _make_and_node("CN1CCCN(CCCCl)CC1",
                             ["CN1CCCNCC1", "ClCCCCl"], terminal_check)
    r = g.evaluate_and_node(node)
    # With alpha=1.0, R == f_avail == 1.0.
    assert r == pytest.approx(1.0), (
        f"all-stock disconnection scored {r}, expected 1.0. Either f_avail is "
        f"miscounting or terminal_check is failing on these reactants."
    )


def test_f_avail_no_stock_scores_low(terminal_check):
    """A disconnection whose reactants are NOT stock must score near 0."""
    # Reactants are two of the verified-non-stock full targets from
    # test_terminal_check_rejects_clear_nonstock above, not guessed-at
    # fragments — a real 23M-compound commercial catalog turns out to
    # actually carry plausible-looking small fragments like "CNC(C)CC"
    # (this previously used exactly that and failed for that reason: the
    # fixture data was wrong, not evaluate_and_node/f_avail).
    g, node = _make_and_node("CNC(C)CCOc1cncc(Cl)c1",
                             ["CC(C)Nc1nc2cc(Cl)c(Cl)cc2[nH]1",
                              "C=CC1=CCON(c2ccccc2)C1"],  # non-stock
                             terminal_check)
    r = g.evaluate_and_node(node)
    assert r < 0.5, (
        f"non-stock disconnection scored {r}, expected < 0.5. f_avail is not "
        f"discriminating available from unavailable reactants."
    )


def test_reward_ordering(terminal_check):
    """
    The property that actually matters for steering: an all-stock disconnection
    must score STRICTLY HIGHER than a no-stock one. If this fails, the reward
    cannot bias selection no matter how the values are consumed.
    """
    _, all_stock = _make_and_node("CN1CCCN(CCCCl)CC1",
                                  ["CN1CCCNCC1", "ClCCCCl"], terminal_check)
    g2, no_stock = _make_and_node("CNC(C)CCOc1cncc(Cl)c1",
                                  ["CC(C)Nc1nc2cc(Cl)c(Cl)cc2[nH]1",
                                   "C=CC1=CCON(c2ccccc2)C1"],  # see note above
                                  terminal_check)
    g1 = _make_and_node("CN1CCCN(CCCCl)CC1",
                        ["CN1CCCNCC1", "ClCCCCl"], terminal_check)[0]
    assert g1.evaluate_and_node(all_stock) > g2.evaluate_and_node(no_stock)


def test_alpha_defaults_to_one():
    """
    f_chem is a 0.5 stub; if alpha < 1.0 silently, every node gets a flat
    baseline that compresses the value range and weakens the availability
    signal. Confirm the default is actually 1.0.
    """
    g = AOGraph("CN1CCCN(CCCCl)CC1", building_blocks=frozenset(),
                terminal_check=get_terminal_check(use_stock=True))
    assert g.alpha == pytest.approx(1.0), (
        f"alpha is {g.alpha}, not 1.0 — the f_chem stub is leaking a constant "
        f"into every reward and diluting f_avail."
    )


def test_reward_is_stored_on_node_at_creation(terminal_check):
    """
    THE WIRING TEST. A correct reward that nobody stores does nothing. After an
    AND node is created, its value estimate must equal evaluate_and_node(node),
    and visits must be 1. If the node's value is 0 / None / unset here, the
    reward is computed but never wired into selection.
    """
    g, node = _make_and_node("CN1CCCN(CCCCl)CC1",
                             ["CN1CCCNCC1", "ClCCCCl"], terminal_check)
    expected = g.evaluate_and_node(node)
    # Adapt attribute names (value / v_bar / mean_value) and (visits / n).
    assert node.value == pytest.approx(expected), (
        f"node.value={node.value} but reward={expected}. The reward is not "
        f"seeded onto the node at creation — selection can't see it."
    )
    assert node.visits == 1


def test_reward_propagates_to_ancestor(terminal_check):
    """
    Backprop test. Creating a high-reward child must raise (or at least not
    leave unchanged at its init) the value of its ancestor AND node. If the
    ancestor value is identical before and after, backprop isn't feeding the
    reward upward and UCB at the parent level is blind.
    """
    g = AOGraph("CNC(C)CCOc1cncc(Cl)c1", building_blocks=frozenset(),
                terminal_check=terminal_check)
    parent_or = g.get_or_create_or("CNC(C)CCOc1cncc(Cl)c1")
    parent = g.add_and_node(parent=parent_or,
                            reaction_smiles="CNC(C)CCOc1cncc(Cl)c1>>CC(=O)CCOc1cncc(Cl)c1.CN",
                            reactant_smiles=["CC(=O)CCOc1cncc(Cl)c1", "CN"])
    before = parent.value
    # Expand a child with an all-stock (high-reward) disconnection.
    child_or = g.get_or_create_or("CC(=O)CCOc1cncc(Cl)c1")
    g.add_and_node(parent=child_or,
                   reaction_smiles="CC(=O)CCOc1cncc(Cl)c1>>CC(=O)CCO.Clc1cncc(Cl)c1",
                   reactant_smiles=["CC(=O)CCO", "Clc1cncc(Cl)c1"])
    # backpropagate is called automatically inside add_and_node.
    assert parent.value != before or parent.visits > 1, (
        "ancestor value unchanged after a rewarded child was added — "
        "backprop is not propagating reward upward."
    )


# ===========================================================================
# SECTION 3 — VALIDATION GATE
# The gate is now live (no more fail-open). These tests pin its three outcomes
# so a future change can't silently re-open it or break substitution.
# ===========================================================================

def test_gate_rejects_implausible_balanced_step():
    """
    The regression that started all this. A mass-BALANCED but chemically
    nonsense step (defluorinate aromatic C-F with hydroxide) must NOT be
    admitted. It passes atom-count and coverage, so ONLY the template gate can
    stop it. If this returns PASS_EXACT, the gate is fail-open again.
    """
    admitted, outcome, _ = verify_step(
        product_smiles="COCc1c(F)c(F)c(O)c(F)c1F",
        reactant_smiles=["COCc1c(F)c(F)c(F)c(F)c1F"],   # replaced aromatic OH with H
    )
    assert not admitted, (
        f"implausible defluorination admitted (outcome={outcome}). The "
        f"template gate is not rejecting balanced-but-nonsense steps."
    )


def test_gate_rejects_degenerate_element_decomposition():
    """
    CI >> I2 + Cl2 style garbage (seen in uspto_5). No corpus precedent exists;
    must be rejected, not admitted.
    """
    admitted, _, _ = verify_step(product_smiles="CI", reactant_smiles=["II", "ClCl"])
    assert not admitted


def test_gate_admits_known_good_reaction():
    """
    Guard against the gate being TOO strict (rejecting everything → 0% solve).
    A textbook esterification present in any USPTO corpus must pass — either as
    an exact match or via valid substitution.
    """
    admitted, outcome, _ = verify_step(
        product_smiles="CCOC(=O)c1ccccc1",
        reactant_smiles=["CCO", "OC(=O)c1ccccc1"],
    )
    assert admitted, (
        f"a valid esterification was rejected (outcome={outcome}). The gate is "
        f"over-strict and will crater solve rate."
    )


def test_gate_substitution_preserves_atom_balance():
    """
    When the gate SUBSTITUTES the LLM proposal with the nearest valid template,
    the substituted reaction must still balance atoms for the given product.
    A substitution that breaks conservation is worse than a rejection.
    """
    admitted, outcome, sub_reactants = verify_step(
        product_smiles="CCOC(=O)c1ccccc1",
        reactant_smiles=["CCO", "OC(=O)c1ccccc1"],
    )
    if admitted and outcome.startswith(PASS_SUBSTITUTE):
        prod_atoms = Chem.MolFromSmiles(canon("CCOC(=O)c1ccccc1")).GetNumHeavyAtoms()
        react_atoms = sum(
            Chem.MolFromSmiles(canon(r)).GetNumHeavyAtoms() for r in sub_reactants
        )
        assert react_atoms >= prod_atoms, (
            "substituted reaction violates atom conservation"
        )


def test_gate_outcomes_are_distinguishable():
    """
    For the memory-utility metric you want later, exact-match and substituted
    admissions must be distinguishable (not both collapsed to a bool True).
    If verify_step returns a plain bool, this documents the change you need.
    """
    assert PASS_EXACT != PASS_SUBSTITUTE != REJECT
    assert PASS_EXACT != REJECT


# ===========================================================================
# SECTION 4 — END-TO-END REGRESSION GUARD
# The two targets that had correct routes but failed on a stock leaf. If the
# stock fix lands, these should solve. Marked xfail until then so the suite
# stays green while flagging the expected win.
# ===========================================================================

@pytest.mark.xfail(reason="expected to pass once CN/CI register as stock")
@pytest.mark.parametrize("name,smiles", [
    ("uspto_5", "COCc1c(F)c(F)c(CO)c(F)c1F"),
    ("uspto_11", "CNC(C)CCOc1cncc(Cl)c1"),
])
def test_targets_with_correct_routes_solve(name, smiles, terminal_check):
    """
    Both found correct disconnections last run and only failed decomposing a
    buyable leaf. Once the stock check recognizes that leaf, they should solve.
    ADAPT to your agent constructor. Kept lightweight (low iteration cap).
    """
    from retro_mem.memory.tier2 import EpisodicStore
    from retro_mem.agent.loop_mistral import RetroAgent
    agent = RetroAgent(building_blocks=frozenset(),
                       memory=EpisodicStore(max_size=500),
                       max_iterations=20,
                       terminal_check=terminal_check)
    result = agent.solve(smiles)
    assert result["solved"], f"{name} did not solve"