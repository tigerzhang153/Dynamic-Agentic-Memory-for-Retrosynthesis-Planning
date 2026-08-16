"""
Tests for the four proposal-failure fixes:
  1. verify._small_donor_bridge  — MCS decoy-match false rejections
  2. operators.organometallic    — reagent species treated as terminal
  3. operators.disconnect        — bond-indexed disconnection
  4. RetroAgent._cycle_trapped   — cycle-trap retraction
"""
import pytest
from rdkit import RDLogger

from retro_mem.agent.prompts import (
    AblationFlags, build_system_prompt, build_user_prompt, disconnection_format,
)
from retro_mem.operators.disconnect import (
    DisconnectionError, apply_disconnection, atom_mapped_smiles,
    disconnection_from_step,
)
from retro_mem.operators.organometallic import is_reagent_like
from retro_mem.operators.verify import verify_step

RDLogger.DisableLog("rdApp.*")


# ------------------------------------------------- 1. MCS decoy-match bridge

@pytest.mark.parametrize("product,acid", [
    ("CS(=O)(=O)CC(=O)Cl", "CS(=O)(=O)CC(=O)O"),
    ("CCS(=O)(=O)CCC(=O)Cl", "CCS(=O)(=O)CCC(=O)O"),
])
def test_sulfone_decoy_no_longer_blocks_acid_chloride(product, acid):
    """SOCl2's MCS prefers a sulfone's [#8]=[#16] (2 atoms) over the [#17] it
    actually donates (1 atom), so the acyl Cl was left uncovered and correct
    chemistry was rejected — the very reaction coverage_rule() teaches."""
    ok, reason, _ = verify_step(product, [acid, "O=S(Cl)Cl"])
    assert ok, reason


@pytest.mark.parametrize("product,reactants", [
    ("O=C(Cl)c1ccc(C)cc1", ["O=C(O)c1ccc(C)cc1", "O=S(Cl)Cl"]),   # prompt's GOOD example
    ("CC(=O)Cl", ["CC(=O)O", "O=S(Cl)Cl"]),
    ("CCCC(=O)Cl", ["CCCC(=O)O", "O=S(Cl)Cl"]),
    ("O=[N+]([O-])CC(=O)Cl", ["O=[N+]([O-])CC(=O)O", "O=S(Cl)Cl"]),
    ("Brc1ccc(Br)cc1", ["Brc1ccccc1", "BrBr"]),
    ("Clc1ccccn1", ["Oc1ccccn1", "O=P(Cl)(Cl)Cl"]),
])
def test_donor_cases_still_pass(product, reactants):
    ok, reason, _ = verify_step(product, reactants)
    assert ok, reason


@pytest.mark.parametrize("label,product,reactants", [
    ("missing whole fragment", "O=C(Nc1ccccc1)C1CCNCC1", ["Nc1ccccc1", "C1CCNCC1"]),
    ("wrong acid entirely", "CS(=O)(=O)CC(=O)Cl", ["CC(=O)O", "O=S(Cl)Cl"]),
    ("no donor present", "CC(=O)Cl", ["CC(=O)O"]),
    ("carbon is never bridged", "CCC(=O)Cl", ["CC(=O)O", "O=S(Cl)Cl"]),
])
def test_bridge_does_not_admit_bad_disconnections(label, product, reactants):
    """The bridge must not loosen the gate — carbon is excluded outright and
    an uncovered atom must anchor to a claimed neighbour."""
    ok, _, _ = verify_step(product, reactants)
    assert not ok, f"{label} was wrongly admitted"


# ------------------------------------------------------ 2. reagent-like test

@pytest.mark.parametrize("smiles", [
    "CC(C)(C)[Al](Cl)Cl",            # observed n1_0 sink
    "C[C](C)(C)[Mg+]",
    "CC(C)(C)Cc1nc([O-])ccc1B(O)O",  # observed n1_1 sink
    "[O-][B-](O)B(O)O",
    "OBO",
    "O=[N+]([O-])[O-]",              # nitrate, observed n1_2 sink
    "CC1(C)OB(B2OC(C)(C)C(C)(C)O2)OC1(C)C",
    "[Li]CCCC",
    "CC(C)(C)[Si](C)(C)Cl",
    "B(O)(O)O",
])
def test_reagent_species_are_terminal(smiles):
    assert is_reagent_like(smiles)


@pytest.mark.parametrize("smiles", [
    "CCCCCCOc1ccc(C(=O)O)cc1",
    "CC(C)(C)[C@H](N)CS(C)(=O)=O",
    "O=C(O)CC(c1cccc(O)c1)C1CC1",
    "c1ccccc1", "CC(=O)O", "O=C=O", "C=O", "CS(C)(=O)=O", "Nc1ccccc1",
])
def test_real_intermediates_are_not_reagent_like(smiles):
    assert not is_reagent_like(smiles)


def test_unparseable_is_not_swallowed_as_available():
    """Must stay False so a malformed string still reaches verification and
    gets its normal diagnostic instead of being called 'in stock'."""
    assert not is_reagent_like("@@bogus@@")


# --------------------------------------------------- 3. bond disconnection

def test_atom_mapping_is_one_based_and_total():
    mapped = atom_mapped_smiles("CCO")
    assert mapped is not None
    for n in ("1", "2", "3"):
        assert f":{n}]" in mapped
    assert atom_mapped_smiles("@@bogus@@") is None


def test_ester_disconnection():
    got = sorted(apply_disconnection("CC(=O)Oc1ccccc1", [[2, 4]], {"2": "O"}))
    assert got == sorted(["CC(=O)O", "Oc1ccccc1"])


def test_amide_disconnection_matches_prompt_worked_example():
    """coverage_rule()'s BAD example names O=C(Cl)C1CCNCC1 + Nc1ccccc1 as the
    correct precursors; the bond-indexed path must produce exactly those."""
    got = sorted(apply_disconnection("O=C(Nc1ccccc1)C1CCNCC1", [[2, 3]], {"2": "Cl"}))
    assert got == sorted(["O=C(Cl)C1CCNCC1", "Nc1ccccc1"])


def test_suzuki_disconnection_on_fused_scaffold():
    """The transcription case: a 28-atom fused heteroaromatic that the policy
    repeatedly mangled by hand comes out exactly right when the tooling cuts."""
    target = "CC(C)(C)[C@@H](CS(C)(=O)=O)Nc1nc(-c2c[nH]c3ncc(F)cc23)ncc1F"
    got = sorted(apply_disconnection(target, [[14, 15]], {"14": "Br", "15": "B(O)O"}))
    assert got == sorted([
        "CC(C)(C)[C@@H](CS(C)(=O)=O)Nc1nc(Br)ncc1F",
        "OB(O)c1c[nH]c2ncc(F)cc12",
    ])


def test_atom_maps_never_leak_into_reactants():
    for frag in apply_disconnection("CC(=O)Oc1ccccc1", [[2, 4]], {"2": "O"}):
        assert ":" not in frag


def test_uncapped_end_picks_up_hydrogen():
    assert sorted(apply_disconnection("CCc1ccccc1", [[2, 3]])) == sorted(["CC", "c1ccccc1"])


@pytest.mark.parametrize("bonds,caps,needle", [
    ([[99, 1]], None, "out of range"),
    ([[1, 7]], None, "no bond between"),
    ([[2, 4]], {"2": "Xx("}, "not valid SMILES"),
    ([[2, 4]], {"6": "Cl"}, "not an end of any broken bond"),
    ([[1]], None, "pair of atom indices"),
    ([], None, "no bonds given"),
])
def test_disconnection_errors_are_actionable(bonds, caps, needle):
    with pytest.raises(DisconnectionError) as exc:
        apply_disconnection("CC(=O)Oc1ccccc1", bonds, caps)
    assert needle in str(exc.value)


def test_disconnection_from_step_detects_the_path():
    assert disconnection_from_step({"disconnection": {"break_bonds": [[1, 2]]}}) == ([[1, 2]], {})
    assert disconnection_from_step({"reactants": ["CCO"]}) is None
    assert disconnection_from_step({"disconnection": {"break_bonds": []}}) is None


def test_prompt_carries_the_numbered_form_and_can_be_ablated():
    on = build_user_prompt("", None, [], [], molecule_canon="CCO",
                           molecule_mapped="[CH3:1][CH2:2][OH:3]")
    assert "ATOM-NUMBERED FORM" in on
    assert "NAME THE BOND" in build_system_prompt(AblationFlags())

    flags = AblationFlags(no_bond_disconnection=True)
    off = build_user_prompt("", None, [], [], flags=flags, molecule_canon="CCO",
                            molecule_mapped="[CH3:1][CH2:2][OH:3]")
    assert "ATOM-NUMBERED FORM" not in off
    assert disconnection_format(flags) == ""
    assert "NAME THE BOND" not in build_system_prompt(flags)


# ------------------------------------------------------- 4. cycle retraction

class _StubAgent:
    """Exercises _cycle_trapped's logic without constructing a live client."""
    from retro_mem.agent.loop_mistral import RetroAgent
    _cycle_trapped = RetroAgent._cycle_trapped

    def __init__(self, failures, limit=2):
        self._failures = failures
        self._cycle_limit = limit


def test_cycle_trapped_fires_only_at_the_limit():
    cyc = {"reactants": ["CO"], "reason": "cycle detected: reactant 'X' is an ancestor"}
    assert not _StubAgent({"M": []})._cycle_trapped("M")
    assert not _StubAgent({"M": [cyc]})._cycle_trapped("M")
    assert _StubAgent({"M": [cyc, cyc]})._cycle_trapped("M")


def test_other_rejections_do_not_trigger_retraction():
    other = {"reactants": ["CO"], "reason": "incomplete coverage: tiles 5/6"}
    assert not _StubAgent({"M": [other, other, other]})._cycle_trapped("M")
