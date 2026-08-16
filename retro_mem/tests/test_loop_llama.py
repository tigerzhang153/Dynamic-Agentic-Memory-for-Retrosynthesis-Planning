"""
Tests for the Groq/Llama backend.

The parity tests matter more than the behavioural ones. These backend modules
are near-duplicates by design, so they drift silently: loop_qwen.py, written as
"a near-exact port ... every downstream mechanism unchanged", has no
bond-disconnection wiring at all, which makes any qwen-vs-mistral comparison a
comparison of two different search algorithms. Asserting the API surface here
turns that class of drift into a test failure instead of a confounded result.
"""
import inspect
from types import SimpleNamespace

import pytest
from rdkit import RDLogger

from retro_mem.agent import loop_llama, loop_mistral
from retro_mem.agent.prompts import AblationFlags
from retro_mem.tree.graph import AOGraph

RDLogger.DisableLog("rdApp.*")

TARGET = "CC(=O)OCc1ccccc1"
INTERMEDIATE = "O=C(O)CC(c1cccc(O)c1)C1CC1"


@pytest.fixture(autouse=True)
def _groq_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-used")


@pytest.fixture
def agent():
    return loop_llama.RetroAgent(building_blocks={"CO"}, knowledge=None)


# ------------------------------------------------------------------- parity

def test_method_set_matches_mistral():
    m = {n for n, _ in inspect.getmembers(loop_mistral.RetroAgent, inspect.isfunction)}
    l = {n for n, _ in inspect.getmembers(loop_llama.RetroAgent, inspect.isfunction)}
    assert m == l


def test_constructor_signature_matches_mistral():
    m = inspect.signature(loop_mistral.RetroAgent.__init__).parameters
    l = inspect.signature(loop_llama.RetroAgent.__init__).parameters
    assert set(m) == set(l)
    # defaults must agree too, or the two backends silently run different
    # search configurations — only the model name is allowed to differ
    differing = {k for k in m if m[k].default != l[k].default}
    assert differing == {"llm_model"}


def test_rejection_categories_match_mistral():
    """Categorization drives the rejection-history directives and the reported
    per-target breakdown; a backend with its own list reports incomparable
    numbers."""
    assert loop_llama._REJECTION_CATEGORIES == loop_mistral._REJECTION_CATEGORIES


def test_search_limits_match_mistral(agent):
    for field in ("_stale_limit", "_repeat_limit", "_cycle_limit"):
        assert hasattr(agent, field), field
    # values are tuned, not arbitrary — see loop_mistral's field comments
    assert (agent._stale_limit, agent._repeat_limit, agent._cycle_limit) == (5, 3, 2)


def test_bond_disconnection_path_is_wired():
    """The single biggest behavioural difference between backends: a policy
    whose disconnection specs are ignored falls back to free-form SMILES and
    the transcription failures that path was built to remove."""
    src = inspect.getsource(loop_llama)
    assert "disconnection_from_step" in src
    assert "apply_disconnection" in src
    assert "molecule_mapped=atom_mapped_smiles" in src


def test_route_context_and_retraction_are_wired():
    src = inspect.getsource(loop_llama)
    assert "ancestor_path=ancestor_path" in src
    assert "available_molecules" in src
    assert "unsynthesizable" in src


# --------------------------------------------------------- Groq-specific bits

def test_rejects_n_samples_above_one():
    """Groq 400s on n>1. Failing at construction beats failing on the first
    completion of a multi-hour benchmark run."""
    with pytest.raises(ValueError, match="one completion per request"):
        loop_llama.RetroAgent(building_blocks=set(), n_samples=3)


def test_accepts_the_default_single_sample():
    a = loop_llama.RetroAgent(building_blocks=set())
    assert a.n_samples == 1


def test_default_model_is_a_llama(agent):
    assert "llama" in agent.llm_model


def test_empty_completion_is_treated_as_a_parse_failure(agent, monkeypatch, capsys):
    """A completion truncated at max_tokens returns content=None; the mistral
    backend never sees this and would crash on .strip()."""
    graph = AOGraph(TARGET, building_blocks={"CO"})
    fake = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))])
    monkeypatch.setattr(agent._client.chat.completions, "create", lambda **kw: fake)

    agent._expand(graph, TARGET)   # must not raise

    assert "[parse error] empty completion" in capsys.readouterr().out
    assert not graph.is_or_dead(graph.root.canon)


def test_completion_call_omits_n(agent, monkeypatch):
    """Sending n=1 explicitly is a needless compatibility risk; the other
    backends omit it for the same reason."""
    seen = {}
    fake = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))])

    def capture(**kwargs):
        seen.update(kwargs)
        return fake

    monkeypatch.setattr(agent._client.chat.completions, "create", capture)
    agent._expand(AOGraph(TARGET, building_blocks={"CO"}), TARGET)

    assert "n" not in seen
    assert seen["seed"] is not None
    assert seen["response_format"] == {"type": "json_object"}


def test_retraction_kills_the_node(agent, capsys):
    graph = AOGraph(TARGET, building_blocks={"CO"})
    graph.add_and_node(graph.root, "", [INTERMEDIATE])
    canon = graph.get_or_create_or(INTERMEDIATE).canon

    agent._retract(graph, canon, "N-F bond, not a real molecule")

    assert graph.is_or_dead(canon)
    assert agent._retractions == 1
    assert "[retracted]" in capsys.readouterr().out


def test_retraction_never_kills_the_target(agent, capsys):
    graph = AOGraph(TARGET, building_blocks={"CO"})
    agent._retract(graph, graph.root.canon, "giving up")
    assert not graph.is_or_dead(graph.root.canon)
    assert "retraction refused" in capsys.readouterr().out


def test_solve_reports_the_same_stats_keys_as_mistral(agent, monkeypatch):
    """The runner reads these keys straight into the exported CSV."""
    fake = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))])
    monkeypatch.setattr(agent._client.chat.completions, "create", lambda **kw: fake)
    agent.max_iterations = 1

    result = agent.solve(TARGET)

    assert {"solved", "iterations", "graph", "route", "memory_metrics",
            "rejection_counts", "exact_repeats", "retractions"} <= set(result)


def test_ablation_flags_are_honoured(agent):
    a = loop_llama.RetroAgent(
        building_blocks=set(),
        flags=AblationFlags(no_bond_disconnection=True, no_retraction=True),
    )
    assert "unsynthesizable" not in a._system_prompt
    assert "NAME THE BOND" not in a._system_prompt
