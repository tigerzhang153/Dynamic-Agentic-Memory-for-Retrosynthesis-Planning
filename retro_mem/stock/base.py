"""Hand-curated debug stock — fast, offline, no download required.

Consolidated from the (previously duplicated) BUILDING_BLOCKS sets in
run_experiment_mistral.py / run_experiment_llama.py. Kept for unit tests
and quick offline runs; real benchmark runs should use the ZINC stock
(see zinc_stock.py).
"""
from __future__ import annotations

BUILDING_BLOCKS_DEBUG: set[str] = {
    "c1ccccc1",          # benzene
    "CCO",               # ethanol
    "CC(=O)O",           # acetic acid
    "NCc1ccccc1",        # benzylamine
    "O=Cc1ccccc1",       # benzaldehyde
    "CC(=O)Cl",          # acetyl chloride
    "Nc1ccccc1",         # aniline
    "OC(=O)c1ccccc1",    # benzoic acid
    "CCOC(=O)CC(=O)OCC", # diethyl malonate
    "BrCc1ccccc1",       # benzyl bromide
    "ClCc1ccccc1",       # benzyl chloride
    "CC(C)=O",           # acetone
    "O=C(Cl)c1ccccc1",   # benzoyl chloride
    "NCC(=O)O",          # glycine
    "O=C1CCCCC1",        # cyclohexanone
    "OC(=O)c1ccccc1O",   # salicylic acid
    "OCc1ccccc1",        # benzyl alcohol
    "CCOC(=O)Cl",        # ethyl chloroformate
    "Oc1ccccc1",         # phenol
    "Nc1ccc(O)cc1",        # 4-aminophenol
    "Nc1ccc(C(=O)O)cc1",   # 4-aminobenzoic acid (PABA)
    "Cc1cccc(C)c1N",       # 2,6-dimethylaniline
    "CC(C)Cc1ccccc1",      # isobutylbenzene
    "CC(=O)OC(C)=O",
    "ClCC(=O)Cl",
    "CO", "OCC",
    "CCN(CC)CCO",
    "CCNCC",
    "N", "O", "C(=O)O",
    "CC(C)(C)Cl",            # tert-butyl chloride (alkylation)
    "ClCCl",                 # DCM
    "OB(O)c1ccccc1",         # phenylboronic acid (Suzuki)
    "Brc1ccccc1",            # bromobenzene (cross-coupling substrate)
    "[Mg]Brc1ccccc1",        # PhMgBr — Grignard
    "OC(=O)O",               # carbonic acid / CO2 surrogate
    "C(=O)(Cl)Cl",           # phosgene
    "[N+](=O)([O-])c1ccccc1",  # nitrobenzene
    "N#Cc1ccccc1",              # benzonitrile
    "c1ccncc1",              # pyridine
    "c1ccoc1",               # furan
    "C1CCNCC1",              # piperidine
    "C1CCOC1",               # THF
    "Clc1ccccc1",            # chlorobenzene (SNAr substrate)
}
