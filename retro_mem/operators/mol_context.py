"""
Molecular context injection (MolE-RAG C_mol equivalent).
Computes functional group annotations and structural descriptors
directly from SMILES — no retrieval needed.
"""
from __future__ import annotations
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, Lipinski

_FUNCTIONAL_GROUPS = [
    ("ester",           "[#6][CX3](=O)[OX2H0][#6]"),
    ("amide",           "[NX3][CX3](=[OX1])[#6]"),
    ("carboxylic acid", "[CX3](=O)[OX2H1]"),
    ("anhydride",       "[CX3](=[OX1])[OX2][CX3](=[OX1])"),
    ("aldehyde",        "[CX3H1](=O)"),
    ("ketone",          "[#6][CX3](=O)[#6]"),
    ("phenol",          "[OX2H][c]"),
    ("alcohol",         "[CX4][OX2H]"),
    ("ether",           "[OD2]([CX4])[CX4]"),
    ("primary amine",   "[NX3H2][CX4]"),
    ("secondary amine", "[NX3H1]([CX4])[CX4]"),
    ("aniline",         "[NX3H2][c]"),
    ("nitro",           "[NX3](=O)=O"),
    ("nitrile",         "[CX2]#[NX1]"),
    ("sulfonamide",     "[SX4](=[OX1])(=[OX1])[NX3]"),
    ("thiol",           "[SX2H]"),
    ("halide (Cl)",     "[CX4][Cl]"),
    ("halide (Br)",     "[CX4][Br]"),
    ("aryl halide",     "[c][F,Cl,Br,I]"),
    ("epoxide",         "[OX2r3]"),
    ("lactam",          "[NX3R][CX3R](=[OX1])"),
    ("lactone",         "[OX2R][CX3R](=[OX1])"),
    ("α-aryl carboxylic acid", "[c][CX4][CX3](=O)[OX2H1]"),   # the ibuprofen motif exactly
    ("α-aryl ketone",          "[c][CX4][CX3](=O)[CX4]"),      # F-C product
    ("alkene",                 "[CX3]=[CX3]"),
    ("aryl ketone",            "[c][CX3](=O)[CX4]"),            # acetophenone-type
    ("nitrile",                "[CX2]#[NX1]"),                  # you have this already — good
    ("vinyl halide",           "[CX3]=[CX3][F,Cl,Br,I]"),
    ("boronic acid",           "[#6][B](O)O"),                  # Suzuki donors
]

_DISCONNECTION_HINTS = {
    "ester":           "hydrolysis → acid + alcohol",
    "amide":           "acylation → amine + acyl source",
    "carboxylic acid": "oxidation of primary alcohol or aldehyde; hydrolysis of ester or nitrile; carbonylation of aryl/benzyl halide (Pd-cat)",
    "anhydride":       "from two carboxylic acids",
    "ketone":          "aldol retro, or Friedel-Crafts acylation",
    "aldehyde":        "oxidation of alcohol, or reduction of acid",
    "phenol":          "from aryl halide (hydroxylation)",
    "alcohol":         "reduction of ketone/aldehyde, or hydration of alkene",
    "ether":           "Williamson synthesis → alkoxide + alkyl halide",
    "primary amine":   "reduction of nitro/nitrile, or alkylation of NH3",
    "aniline":         "reduction of nitroarene",
    "aryl halide":     "halogenation of arene",
    "epoxide":         "from alkene + peracid",
    "α-aryl carboxylic acid": "carbonylation of benzylic alcohol, or oxidation of aryl ketone via Willgerodt-Kindler; retro: ArCH(R)C(=O)O → ArCH(R)OH",
    "ketone":          "aldol retro, Friedel-Crafts acylation (ArH + RCOCl → ArCOR), or Grignard + ester",
    "nitrile":         "from primary amide (dehydration) or from aryl halide + CuCN (Rosenmund-von Braun)",
    "alkene":          "elimination (E2) from alkyl halide, or retro-Diels-Alder",
    "sulfonamide":     "from amine + sulfonyl chloride",
}

_compiled = [(name, Chem.MolFromSmarts(smarts)) for name, smarts in _FUNCTIONAL_GROUPS]


def detect_functional_groups(mol: Chem.Mol) -> list[str]:
    found = []
    for name, pattern in _compiled:
        if pattern is not None and mol.HasSubstructMatch(pattern):
            found.append(name)
    return found


def molecular_context(smiles: str) -> str | None:
    """Return a text block describing the molecule's structural features."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    fgs = detect_functional_groups(mol)

    n_heavy = mol.GetNumHeavyAtoms()
    n_rings = rdMolDescriptors.CalcNumRings(mol)
    n_aromatic = rdMolDescriptors.CalcNumAromaticRings(mol)
    n_rot = Descriptors.NumRotatableBonds(mol)
    mw = Descriptors.ExactMolWt(mol)

    lines = [f"Molecular context for {Chem.MolToSmiles(mol)}:"]

    if fgs:
        lines.append(f"  Functional groups: {', '.join(fgs)}")
        hints = [f"    - {fg}: {_DISCONNECTION_HINTS[fg]}"
                 for fg in fgs if fg in _DISCONNECTION_HINTS]
        if hints:
            lines.append("  Suggested disconnections:")
            lines.extend(hints)
    else:
        lines.append("  Functional groups: none detected (hydrocarbon scaffold)")

    return "\n".join(lines)
