import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retro_mem.memory.tier1 import KnowledgeStore
from retro_mem.memory.tier2 import EpisodicStore
from retro_mem.agent.loop_mistral import RetroAgent
from retro_mem.export_results import export_results
from retro_mem.stock import get_terminal_check

TERMINAL_CHECK = get_terminal_check(use_stock=True)


TARGETS = [
       ("uspto_1", "O=C(OCCCO)c1ccccc1"),  # 13 atoms
    ("uspto_2", "C=CC1=CCON(c2ccccc2)C1"),  # 14 atoms
    ("uspto_3", "c1cc2c3c(cccc3c1)NCN2"),  # 13 atoms
    ("uspto_4", "CC1OCC(c2ccccc2)O1"),  # 12 atoms
    ("uspto_5", "COCc1c(F)c(F)c(CO)c(F)c1F"),  # 15 atoms
    ("uspto_6", "COC(=O)CC(=O)c1ccccc1F"),  # 14 atoms
    ("uspto_7", "O=C(OCCBr)N1CCOCC1"),  # 12 atoms
    ("uspto_8", "C=CCCCCCCC1=CC1"),  # 11 atoms
    ("uspto_9", "Cn1cc(C(=O)O)c(C(F)F)n1"),  # 12 atoms
    ("uspto_10", "CC1=CCCC2(C1)OCCO2"),  # 11 atoms
    ("uspto_11", "CNC(C)CCOc1cncc(Cl)c1"),  # 14 atoms
    ("uspto_12", "CC#CCCCNCc1ccccc1"),  # 14 atoms
    ("uspto_13", "C=CCC(O)c1ccco1"),  # 10 atoms
    ("uspto_14", "CCOC(=O)C(CC(C)=O)C(C)=O"),  # 13 atoms
    ("uspto_15", "C=CCOc1c(Cl)cc(Cl)cc1C=O"),  # 14 atoms
    ("uspto_16", "CC(C)Nc1nc2cc(Cl)c(Cl)cc2[nH]1"),  # 15 atoms
    ("uspto_17", "COC(=O)c1ccc(C#CCO)cc1"),  # 14 atoms
    ("uspto_18", "CN1CCCN(CCCCl)CC1"),  # 12 atoms
    ("uspto_19", "C=CC(=O)CCC=C(C)C(N)=O"),  # 12 atoms
    ("uspto_20", "CCOc1cc(C=O)ccc1OCCO"),  # 15 atoms
]

def run_single(name, smiles, memory, knowledge=None, verbose=True):
    if verbose:
        print(f"\n{'='*50}")
        print(f"Target: {name}  ({smiles})")
        print(f"{'='*50}")

    agent = RetroAgent(
        building_blocks=set(),
        memory=memory,
        knowledge=knowledge,
        max_iterations=50,
        terminal_check=TERMINAL_CHECK,
    )
    result = agent.solve(smiles)

    if verbose:
        print(f"Solved:     {result['solved']}")
        print(f"Iterations: {result['iterations']}")
        print(f"Memory:     {result['memory_metrics']}")
        print(f"Rejections: {result.get('rejection_counts', {})} "
              f"(exact repeats: {result.get('exact_repeats', 0)})")
        if result['solved']:
            route = result['graph'].extract_route()
            print(f"Route ({len(route)} steps):")
            for i, step in enumerate(route, 1):
                print(f"  Step {i}: {' + '.join(step['reactants'])} → {step['product']}")
                memory.mark_solved(step['product'], step['reactants'])

    return result

def run_stream(targets, memory=None, knowledge=None):
    if memory is None:
        memory = EpisodicStore(max_size=500)

    results = []
    for name, smiles in targets:
        r = run_single(name, smiles, memory, knowledge=knowledge)
        route = r['graph'].extract_route() if r['solved'] else []
        mm = r.get("memory_metrics", {})
        results.append({
            "name": name,
            "target_smiles": smiles,
            "solved": r["solved"],
            "iterations": r["iterations"],
            "route": route,
            "store_size_after": mm.get("store_size", 0),
            "hit_rate": mm.get("hit_rate", 0),
            "memory_metrics": mm,
            "rejection_counts": r.get("rejection_counts", {}),
            "exact_repeats": r.get("exact_repeats", 0),
        })

    print("\n--- Stream summary ---")
    for r in results:
        print({k: v for k, v in r.items() if k != "route"})

    export_results(results, backend="mistral")
    return results

if __name__ == "__main__":
    memory = EpisodicStore(max_size=500)

    knowledge = None
    tier1_path = os.path.join(os.path.dirname(__file__), "..", "data", "tier1_store")
    if os.path.isdir(tier1_path):
        knowledge = KnowledgeStore(persist_dir=tier1_path)
        print(f"[tier1] Loaded knowledge store: {knowledge.stats()}")

    run_stream(TARGETS, memory, knowledge=knowledge)
