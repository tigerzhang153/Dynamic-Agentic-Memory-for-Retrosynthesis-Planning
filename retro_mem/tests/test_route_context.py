"""
Tests for route context + the retraction escape hatch.

Both target failures observed on PaRoutes n1 targets 0-1, where the policy
could not see where in the route it was:

  * n1_1: a methyl ester grafted FROM its own acid answered "hydrolyse it"
    three times (one cycle rejection, two exact repeats) and was retired
    without ever trying the ether bond the reference route needs. Nothing in
    the prompt showed it the acid was its parent — AOGraph._ancestors existed
    only for cycle detection, and never reached the prompt assembler.
  * n1_0 / n1_1: artifact molecules produced by a cap placed on the wrong end
    of a bond (FNF, BrOBr, OCO) absorbed 15 and 13 iterations. The policy has
    no way to say "this is not a molecule" — an empty "steps" list is treated
    as a non-event by the search, so it kept inventing chemistry instead.
"""
import pytest
from rdkit import RDLogger

from retro_mem.agent.prompts import (
    AblationFlags, build_system_prompt, build_user_prompt, route_context,
)
from retro_mem.tree.graph import AOGraph

RDLogger.DisableLog("rdApp.*")


# Mirrors the n1_1 failure: target -> methyl ester -> (its own acid).
TARGET = "CC(=O)OCc1ccccc1"
ESTER = "COC(=O)CC(c1cccc(O)c1)C1CC1"
ACID = "O=C(O)CC(c1cccc(O)c1)C1CC1"


def _graph_with_chain():
    """target -> ACID -> ESTER, the shape that made reference step 2 a cycle."""
    g = AOGraph(TARGET, building_blocks={"CO"})
    g.add_and_node(g.root, f"{TARGET}>>{ACID}", [ACID])
    acid_node = g.get_or_create_or(ACID)
    g.add_and_node(acid_node, f"{ACID}>>{ESTER}", [ESTER])
    return g


# ------------------------------------------------------- AOGraph.ancestor_path

def test_ancestor_path_is_ordered_root_first():
    g = _graph_with_chain()
    path = g.ancestor_path(g.get_or_create_or(ESTER).canon)
    assert path == [g.root.canon, g.get_or_create_or(ACID).canon,
                    g.get_or_create_or(ESTER).canon]


def test_ancestor_path_of_root_is_just_the_root():
    g = _graph_with_chain()
    assert g.ancestor_path(g.root.canon) == [g.root.canon]


def test_ancestor_path_of_unknown_molecule_is_empty():
    g = _graph_with_chain()
    assert g.ancestor_path("c1ccccc1") == []


def test_ancestor_path_agrees_with_cycle_detection():
    """The chain shown to the policy must name exactly the molecules
    add_and_node would reject as ancestors — a prompt that disagreed with the
    graph would be worse than no prompt at all."""
    g = _graph_with_chain()
    ester_canon = g.get_or_create_or(ESTER).canon
    path = g.ancestor_path(ester_canon)
    forbidden = g._ancestors(g.get_or_create_or(ESTER))
    assert set(path) == forbidden


def test_ancestor_path_takes_the_shortest_route_through_a_dag():
    """A shared intermediate is reachable several ways; the useful chain is the
    short one, not whichever happened to be built first."""
    g = AOGraph(TARGET, building_blocks={"CO"})
    g.add_and_node(g.root, f"{TARGET}>>{ACID}", [ACID])          # long way
    g.add_and_node(g.get_or_create_or(ACID), f"{ACID}>>{ESTER}", [ESTER])
    g.add_and_node(g.root, f"{TARGET}>>{ESTER}", [ESTER])        # direct
    path = g.ancestor_path(g.get_or_create_or(ESTER).canon)
    assert path == [g.root.canon, g.get_or_create_or(ESTER).canon]


# -------------------------------------------------- AOGraph.available_molecules

def test_available_molecules_lists_solved_and_terminal_nodes():
    g = AOGraph(TARGET, building_blocks={"CO", "CC(=O)O"})
    g.add_and_node(g.root, f"{TARGET}>>CO.CC(=O)O", ["CO", "CC(=O)O"])
    # the root is solved too once both its reactants are stock — callers pass
    # the ancestor chain as `exclude`, which is what removes it here
    assert {"CO", "CC(=O)O"} <= set(g.available_molecules())


def test_available_molecules_excludes_the_molecule_being_expanded():
    g = AOGraph(TARGET, building_blocks={"CO", "CC(=O)O"})
    g.add_and_node(g.root, f"{TARGET}>>CO.CC(=O)O", ["CO", "CC(=O)O"])
    assert "CO" not in g.available_molecules(exclude={"CO"})


def test_available_never_recommends_an_ancestor():
    """A solved ancestor must not be offered for reuse: the cycle rule two
    paragraphs earlier in the same prompt forbids exactly that reactant. An
    ancestor can be solved through a SIBLING disconnection while this branch is
    still open, so this is reachable, not hypothetical."""
    g = _graph_with_chain()
    ester_canon = g.get_or_create_or(ESTER).canon
    # solve the acid by a second, unrelated disconnection
    g.add_and_node(g.get_or_create_or(ACID), f"{ACID}>>CO", ["CO"])
    assert g.get_or_create_or(ACID).solved

    path = g.ancestor_path(ester_canon)
    available = g.available_molecules(exclude=set(path) | {ester_canon})
    assert g.get_or_create_or(ACID).canon not in available
    assert g.root.canon not in available


def test_available_molecules_omits_dead_nodes():
    g = AOGraph(TARGET, building_blocks={"CO"})
    g.add_and_node(g.root, f"{TARGET}>>{ACID}", [ACID])
    acid_canon = g.get_or_create_or(ACID).canon
    g.kill_or_node(acid_canon)
    assert acid_canon not in g.available_molecules()


# ------------------------------------------------------------- route_context()

def test_route_context_marks_the_molecule_being_expanded():
    block = route_context([TARGET, ACID, ESTER], [], AblationFlags())
    assert "ROUTE SO FAR" in block
    assert "EXPAND THIS ONE" in block
    # the marker belongs on the last entry, not the target
    marked = [ln for ln in block.splitlines() if "EXPAND THIS ONE" in ln]
    assert len(marked) == 1 and ESTER in marked[0]


def test_route_context_states_the_cycle_constraint():
    block = route_context([TARGET, ACID, ESTER], [], AblationFlags())
    assert "ANCESTOR" in block
    assert "cycle" in block
    assert ACID in block


def test_route_context_omits_the_chain_for_the_root():
    """The target has no ancestors; a one-entry 'route so far' is noise."""
    assert "ROUTE SO FAR" not in route_context([TARGET], [], AblationFlags())


def test_route_context_lists_available_molecules_largest_first():
    block = route_context([], ["O", ESTER, "CO"], AblationFlags())
    assert "ALREADY AVAILABLE" in block
    # match whole lines: "CO" is a substring of the ester's own SMILES
    listed = [ln.strip() for ln in block.splitlines() if ln.startswith("  ")]
    assert listed == [ESTER, "CO", "O"]


def test_route_context_caps_the_available_list():
    many = [f"{'C' * (n + 1)}O" for n in range(30)]
    block = route_context([], many, AblationFlags())
    assert "... and 18 more" in block


def test_route_context_is_ablatable():
    flags = AblationFlags(no_route_context=True)
    assert route_context([TARGET, ACID, ESTER], ["CO"], flags) == ""


def test_route_context_empty_when_nothing_to_say():
    assert route_context(None, None, AblationFlags()) == ""


# --------------------------------------------------------- prompt integration

def test_build_user_prompt_includes_route_context():
    prompt = build_user_prompt(
        "state", None, [], [], molecule_canon=ESTER,
        ancestor_path=[TARGET, ACID, ESTER], available=["CO"],
    )
    assert "ROUTE SO FAR" in prompt
    assert "ALREADY AVAILABLE" in prompt


def test_route_context_precedes_the_rejection_block():
    """The rejection block's cycle entries only mean something once the chain
    above them has been read."""
    failures = {ESTER: [{"reactants": [ACID], "reason": "cycle detected: ..."}]}
    prompt = build_user_prompt(
        "state", None, [], [], failures=failures, molecule_canon=ESTER,
        ancestor_path=[TARGET, ACID, ESTER], available=[],
    )
    assert prompt.index("ROUTE SO FAR") < prompt.index("REJECTED DISCONNECTIONS")


def test_build_user_prompt_unchanged_without_route_context():
    """Every other backend calls build_user_prompt without the new arguments."""
    prompt = build_user_prompt("state", None, [], [], molecule_canon=ESTER)
    assert "ROUTE SO FAR" not in prompt
    assert "ALREADY AVAILABLE" not in prompt


# ------------------------------------------------------------- retraction rule

def test_system_prompt_documents_retraction():
    sp = build_system_prompt(AblationFlags())
    assert "unsynthesizable" in sp
    assert "RETRACTING" in sp


def test_retraction_is_ablatable():
    sp = build_system_prompt(AblationFlags(no_retraction=True))
    assert "unsynthesizable" not in sp
    assert "RETRACTING" not in sp


def test_retraction_rule_names_the_artifact_bond_types():
    """The signs have to be concrete: the observed artifacts were N-F, O-Br and
    a geminal diol, none of which read as obviously wrong at a glance."""
    sp = build_system_prompt(AblationFlags())
    for sign in ("N-F", "O-Br", "geminal diol"):
        assert sign in sp


# --------------------------------------------- retraction handling in the loop

class _FakeAgent:
    """Just the retraction path — the real RetroAgent needs an API key."""

    def __init__(self, flags=None):
        self.flags = flags or AblationFlags()
        self._retractions = 0
        self.printed: list[str] = []

    _retract = None  # bound below from the real implementation


@pytest.fixture
def agent():
    from retro_mem.agent.loop_mistral import RetroAgent
    a = _FakeAgent()
    a._retract = RetroAgent._retract.__get__(a, _FakeAgent)
    return a


def test_retraction_kills_the_node_and_cascades(agent, capsys):
    g = _graph_with_chain()
    ester_canon = g.get_or_create_or(ESTER).canon
    agent._retract(g, ester_canon, "N-F bond, not a real molecule")

    assert g.is_or_dead(ester_canon)
    assert agent._retractions == 1
    # the acid's only disconnection consumed the ester, so it dies too — the
    # whole branch built on the artifact unwinds
    assert g.is_or_dead(g.get_or_create_or(ACID).canon)
    assert "[retracted]" in capsys.readouterr().out


def test_retraction_never_kills_the_target(agent, capsys):
    g = _graph_with_chain()
    agent._retract(g, g.root.canon, "trying to give up on the target")

    assert not g.is_or_dead(g.root.canon)
    assert agent._retractions == 0
    assert "retraction refused" in capsys.readouterr().out


def test_retraction_refused_for_purchasable_molecules(agent, capsys):
    g = AOGraph(TARGET, building_blocks={"CO"})
    g.add_and_node(g.root, f"{TARGET}>>CO", ["CO"])
    agent._retract(g, "CO", "claims a stock compound is impossible")

    assert not g.is_or_dead("CO")
    assert agent._retractions == 0
    assert "retraction refused" in capsys.readouterr().out


def test_retracted_node_leaves_the_frontier(agent):
    """The point of retracting: the search must stop spending calls on it."""
    g = _graph_with_chain()
    ester_canon = g.get_or_create_or(ESTER).canon
    assert ester_canon in {n.canon for n in g.unsolved_or_nodes()}
    agent._retract(g, ester_canon, "artifact")
    assert ester_canon not in {n.canon for n in g.unsolved_or_nodes()}
