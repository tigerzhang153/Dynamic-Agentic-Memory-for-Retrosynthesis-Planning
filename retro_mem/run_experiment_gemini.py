import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rdkit import Chem
from retro_mem.memory.tier1 import KnowledgeStore
from retro_mem.memory.tier2 import EpisodicStore
from retro_mem.agent.loop_gemini import RetroAgent
from retro_mem.export_results import export_results

_raw_blocks = {
    "c1ccccc1",           # benzene
    "CCO",                # ethanol
    "CC(=O)O",            # acetic acid
    "NCc1ccccc1",         # benzylamine
    "O=Cc1ccccc1",        # benzaldehyde
    "CC(=O)Cl",           # acetyl chloride
    "Nc1ccccc1",          # aniline
    "OC(=O)c1ccccc1",     # benzoic acid
    "CCOC(=O)CC(=O)OCC",  # diethyl malonate
    "BrCc1ccccc1",        # benzyl bromide
    "ClCc1ccccc1",        # benzyl chloride
    "CC(C)=O",            # acetone
    "O=C(Cl)c1ccccc1",    # benzoyl chloride
    "NCC(=O)O",           # glycine
    "O=C1CCCCC1",         # cyclohexanone
    "OC(=O)c1ccccc1O",    # salicylic acid
    "OCc1ccccc1",         # benzyl alcohol
    "CCOC(=O)Cl",         # ethyl chloroformate
     # aromatics & cores
    "c1ccccc1", "Nc1ccccc1", "Oc1ccccc1", "OCc1ccccc1",
    "Nc1ccc(O)cc1",        # 4-aminophenol
    "Nc1ccc(C(=O)O)cc1",   # 4-aminobenzoic acid (PABA)
    "OC(=O)c1ccccc1O",     # salicylic acid
    "Cc1cccc(C)c1N",       # 2,6-dimethylaniline
    "CC(C)Cc1ccccc1",      # isobutylbenzene
    # acyl sources
    "CC(=O)O", "CC(=O)Cl", "CC(=O)OC(C)=O",  # acetic acid/chloride/anhydride
    "O=C(Cl)c1ccccc1", "OC(=O)c1ccccc1",     # benzoyl chloride/benzoic acid
    "CCOC(=O)Cl", "ClCC(=O)Cl",              # ethyl chloroformate, chloroacetyl chloride
    # alcohols / amines
    "CO", "CCO", "OCC",                      # methanol, ethanol
    "CCN(CC)CCO",                            # diethylaminoethanol
    "CCNCC",                                 # diethylamine
    # small reagents
    "N", "O", "C(=O)O",
}

BUILDING_BLOCKS = {
    Chem.MolToSmiles(Chem.MolFromSmiles(s))
    for s in _raw_blocks
    if Chem.MolFromSmiles(s) is not None
}

TARGETS = [
    ("aspirin",        "CC(=O)Oc1ccccc1C(=O)O"),
    ("acetanilide",    "CC(=O)Nc1ccccc1"),
    ("benzyl_acetate", "CC(=O)OCc1ccccc1"),
    ("phenacetin",     "CCOC(=O)Nc1ccccc1"),
     # --- 2-step routes ---
    ("paracetamol",     "CC(=O)Nc1ccc(O)cc1"),       # acetaminophen
    ("methyl_salicylate","COC(=O)c1ccccc1O"),          # oil of wintergreen
    ("benzocaine",      "CCOC(=O)c1ccc(N)cc1"),        # local anesthetic
    ("ibuprofen",       "CC(C)Cc1ccc(C(C)C(=O)O)cc1"), # NSAID, harder
    # --- 3-step / multi-disconnection ---
    ("procaine",        "CCN(CC)CCOC(=O)c1ccc(N)cc1"), # ester + amine
    ("phenacetin",      "CCOC(=O)Nc1ccccc1"),          # keep as baseline
    ("lidocaine",       "CCN(CC)CC(=O)Nc1c(C)cccc1C"), # amide, branched
    ("salicylamide",    "NC(=O)c1ccccc1O"),            # amide of salicylic
]


def run_single(name, smiles, memory, knowledge=None, verbose=True):
    if verbose:
        print(f"\n{'='*50}")
        print(f"Target: {name}  ({smiles})")
        print(f"{'='*50}")

    agent = RetroAgent(
        building_blocks=BUILDING_BLOCKS,
        memory=memory,
        knowledge=knowledge,
        max_iterations=15,
    )
    result = agent.solve(smiles)

    if verbose:
        print(f"Solved:     {result['solved']}")
        print(f"Iterations: {result['iterations']}")
        print(f"Memory:     {result['memory_metrics']}")
        if result['solved']:
            route = result['graph'].extract_route()
            print(f"Route ({len(route)} steps):")
            for i, step in enumerate(route, 1):
                print(f"  Step {i}: {' + '.join(step['reactants'])} → {step['product']}")
                memory.mark_solved(step['product'], step['reactants'])

    return result


def run_stream(targets, memory=None, knowledge=None):
    if memory is None:
        memory = EpisodicStore(max_size=200)

    results = []
    for name, smiles in targets:
        r = run_single(name, smiles, memory, knowledge=knowledge)
        route = r['graph'].extract_route() if r['solved'] else []
        results.append({
            "name": name,
            "target_smiles": smiles,
            "solved": r["solved"],
            "iterations": r["iterations"],
            "route": route,
            "store_size_after": memory.metrics()["store_size"],
            "hit_rate": memory.metrics()["hit_rate"],
        })

    print("\n--- Stream summary ---")
    for r in results:
        print({k: v for k, v in r.items() if k != "route"})

    export_results(results, backend="gemini")
    return results


if __name__ == "__main__":
    memory = EpisodicStore(max_size=200)

    knowledge = None
    tier1_path = os.path.join(os.path.dirname(__file__), "..", "data", "tier1_store")
    if os.path.isdir(tier1_path):
        knowledge = KnowledgeStore(persist_dir=tier1_path)
        print(f"[tier1] Loaded knowledge store: {knowledge.stats()}")

    run_stream(TARGETS, memory, knowledge=knowledge)