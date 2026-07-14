"""
Common reagents: condensed formula → canonical SMILES.

Everything in this dict is treated as an always-available terminal leaf.
The search never expands these molecules; the verification gate never
rejects a step for containing them.

Add new entries as the LLM emits new condensed formulas in logs.
"""
from __future__ import annotations
from rdkit import Chem

REAGENT_FORMULAS: dict[str, str] = {
    # Chlorinating / brominating agents
    "SOCl2":    "O=S(Cl)Cl",
    "PBr3":     "BrP(Br)Br",
    "PCl3":     "ClP(Cl)Cl",
    "PCl5":     "ClP(Cl)(Cl)(Cl)Cl",
    "POCl3":    "O=P(Cl)(Cl)Cl",
    "NBS":      "O=C1CCC(=O)N1Br",
    "NCS":      "O=C1CCC(=O)N1Cl",
    "TsCl":     "Cc1ccc(S(=O)(=O)Cl)cc1",
    # Halogen sources
    "Br2":      "BrBr",
    "Cl2":      "ClCl",
    "I2":       "II",
    "HBr":      "Br",
    "HCl":      "Cl",
    "HI":       "I",
    "HF":       "[H]F",
    # Bases / alkali
    "NaOH":     "[Na+].[OH-]",
    "KOH":      "[K+].[OH-]",
    "NaH":      "[Na+].[H-]",
    "KF":       "[K+].[F-]",
    "NaF":      "[Na+].[F-]",
    "KI":       "[K+].[I-]",
    "NaI":      "[Na+].[I-]",
    "K2CO3":    "[K+].[K+].[O-]C([O-])=O",
    "Na2CO3":   "[Na+].[Na+].[O-]C([O-])=O",
    "NaHCO3":   "[Na+].OC([O-])=O",
    "Et3N":     "CCN(CC)CC",
    "TEA":      "CCN(CC)CC",
    "DIPEA":    "CCN(C(C)C)C(C)C",
    "DBU":      "C1CC2=NCCCN2CC1",
    "DMAP":     "CN(C)c1ccncc1",
    "pyridine": "c1ccncc1",
    # Reducing agents
    "NaBH4":    "[Na+].[BH4-]",
    "LiAlH4":   "[Li+].[AlH4-]",
    "DIBAL":    "CC(C)C([Al]C(C)C)C",
    "DIBAL-H":  "CC(C)C([Al]C(C)C)C",
    # Oxidising agents
    "CrO3":     "O=[Cr](=O)=O",
    "KMnO4":    "[K+].[O-][Mn](=O)(=O)=O",
    "SeO2":     "O=[Se]=O",
    "mCPBA":    "OOC(=O)c1cccc(Cl)c1",
    "PCC":      "O=[Cr](=O)(O[Cl])=O",
    "PDC":      "c1cc[nH+]cc1.c1cc[nH+]cc1.[O-][Cr](=O)(=O)[O-]",
    "H2O2":     "OO",
    "OsO4":     "O=[Os](=O)(=O)=O",
    # Metals & metal reagents
    "Mg":       "[Mg]",
    "Zn":       "[Zn]",
    "Li":       "[Li]",
    "Na":       "[Na]",
    "Fe":       "[Fe]",
    "Cu":       "[Cu]",
    "Pd":       "[Pd]",
    "Pd/C":     "[Pd]",
    "Pt":       "[Pt]",
    "AlCl3":    "Cl[Al](Cl)Cl",
    "FeCl3":    "Cl[Fe](Cl)Cl",
    "ZnCl2":    "Cl[Zn]Cl",
    "TiCl4":    "Cl[Ti](Cl)(Cl)Cl",
    "BF3":      "FB(F)F",
    "SnCl2":    "Cl[Sn]Cl",
    "CuI":      "[Cu]I",
    "CuCN":     "[Cu]C#N",
    # Grignard / organometallics
    "CH3MgBr":  "[Mg+](C)Br",
    "CH3MgCl":  "[Mg+](C)Cl",
    "PhMgBr":   "[Mg+](c1ccccc1)Br",
    "EtMgBr":   "[Mg+](CC)Br",
    "n-BuLi":   "[Li]CCCC",
    "BuLi":     "[Li]CCCC",
    # Coupling reagents
    "DCC":      "C(=NC1CCCCC1)=NC1CCCCC1",
    "EDC":      "CCN=C=NCCCN(C)C",
    "HATU":     "ON1N=NC2=CC=CC=C21",
    "HOBt":     "On1nnc2ccccc21",
    # Solvents / small molecules (often written as reactants by LLMs)
    "H2O":      "O",
    "H2":       "[H][H]",
    "[H][H]":   "[H][H]",
    "NH3":      "N",
    "CO2":      "O=C=O",
    "CO":       "[C-]#[O+]",
    "CH2O":     "C=O",
    "HCHO":     "C=O",
    "MeOH":     "CO",
    "EtOH":     "CCO",
    "AcOH":     "CC(=O)O",
    "DMSO":     "CS(C)=O",
    "DMF":      "CN(C)C=O",
    "THF":      "C1CCOC1",
    "DCM":      "ClCCl",
    "CHCl3":    "ClC(Cl)Cl",
    "CCl4":     "ClC(Cl)(Cl)Cl",
    # Acids
    "H2SO4":    "OS(=O)(=O)O",
    "HNO3":     "[O-][N+](=O)O",
    "H3PO4":    "OP(O)(O)=O",
    "TFA":      "OC(=O)C(F)(F)F",
    "AcCl":     "CC(=O)Cl",
    "Ac2O":     "CC(=O)OC(C)=O",
    # Protecting-group reagents
    "TBSCl":    "CC(C)(C)[Si](C)(C)Cl",
    "TMSCl":    "C[Si](C)(C)Cl",
    "BnBr":     "BrCc1ccccc1",
    "Boc2O":    "CC(C)(C)OC(=O)OC(=O)OC(C)(C)C",
    "CbzCl":    "O=C(Cl)OCc1ccccc1",
    # Wittig / ylides
    "CH2=PPh3": "C=P(c1ccccc1)(c1ccccc1)c1ccccc1",
    "Ph3P=CH2": "C=P(c1ccccc1)(c1ccccc1)c1ccccc1",
    "PPh3":     "P(c1ccccc1)(c1ccccc1)c1ccccc1",
    # More solvents / conditions LLMs write
    "Et2O":     "CCOCC",
    "iPrOH":    "CC(C)O",
    "i-PrOH":   "CC(C)O",
    "tBuOH":    "CC(C)(C)O",
    "TBME":     "CCOC(C)(C)C",
    "MTBE":     "CCOC(C)(C)C",
    "toluene":  "Cc1ccccc1",
    "benzene":  "c1ccccc1",
    "acetone":  "CC(C)=O",
    "xylene":   "Cc1ccccc1C",
    "dioxane":  "C1COCCO1",
    "NMP":      "CN1CCCC1=O",
    "DMA":      "CN(C)C(C)=O",
    "HMPA":     "CN(C)P(=O)(N(C)C)N(C)C",
    # Ionic / acidic species
    "H3O+":     "O",
    "OH-":      "[OH-]",
    "H+":       "[H+]",
    "HCO3-":    "OC([O-])=O",
    "NH4Cl":    "[NH4+].[Cl-]",
    "NH4OH":    "N.O",
    # Non-chemical conditions (map to water as inert placeholder)
    "heat":     "O",
    "reflux":   "O",
    "hv":       "O",
    "UV":       "O",
    "rt":       "O",
    "Delta":    "O",
}

_REAGENT_SMILES: set[str] | None = None


def reagent_smiles_set() -> set[str]:
    """Canonical SMILES for every reagent value — cached after first call."""
    global _REAGENT_SMILES
    if _REAGENT_SMILES is None:
        out: set[str] = set()
        for smi in REAGENT_FORMULAS.values():
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                out.add(Chem.MolToSmiles(mol))
        _REAGENT_SMILES = out
    return _REAGENT_SMILES
