"""
Fix common LLM SMILES mistakes.
LLMs frequently write chemical formulas or shorthand instead of valid SMILES.
This module attempts correction before RDKit verification.
"""
from __future__ import annotations
from rdkit import Chem

_FORMULA_TO_SMILES = {
    "HO":    "O",
    "OH":    "O",
    "H2O":   "O",
    "H2":    "[H][H]",
    "CH4":   "C",
    "NH3":   "N",
    "HCl":   "Cl",
    "HBr":   "Br",
    "HI":    "I",
    "H2SO4": "OS(=O)(=O)O",
    "NaOH":  "[Na]O",
    "KOH":   "[K]O",
    "MeOH":  "CO",
    "EtOH":  "CCO",
}

_SHORTHAND_FRAGMENTS = {
    "CHO":   "C=O",
    "CH2OH": "CO",
    "CH3":   "C",
    "COOH":  "C(=O)O",
    "COCl":  "C(=O)Cl",
    "C(=O)OH": "C(=O)O",
    "NH2":   "N",
    "NO2":   "[N+](=O)[O-]",
    "SO3H":  "S(=O)(=O)O",
}


def sanitize_smiles(smi: str) -> str:
    """Try to fix an invalid SMILES string. Returns the original if already valid."""
    smi = smi.strip()
    if not smi:
        return smi

    if Chem.MolFromSmiles(smi) is not None:
        return smi

    # Direct formula lookup
    if smi in _FORMULA_TO_SMILES:
        return _FORMULA_TO_SMILES[smi]

    # Try replacing shorthand fragments within larger SMILES
    fixed = smi
    for shorthand, replacement in _SHORTHAND_FRAGMENTS.items():
        if shorthand in fixed:
            candidate = fixed.replace(shorthand, replacement)
            if Chem.MolFromSmiles(candidate) is not None:
                return candidate

    # Try wrapping bare atoms that RDKit rejects
    if len(smi) <= 3 and smi.isalpha():
        bracketed = f"[{smi}]"
        if Chem.MolFromSmiles(bracketed) is not None:
            return bracketed

    return smi


def sanitize_reactants(reactants: list[str]) -> list[str]:
    """Sanitize a list of reactant SMILES."""
    return [sanitize_smiles(r) for r in reactants]
