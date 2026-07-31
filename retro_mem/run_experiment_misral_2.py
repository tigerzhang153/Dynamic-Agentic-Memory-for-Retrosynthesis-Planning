import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retro_mem.memory.tier1 import KnowledgeStore
from retro_mem.memory.tier2 import EpisodicStore
from retro_mem.agent.loop_mistral import RetroAgent
from retro_mem.agent.prompts import AblationFlags
from retro_mem.export_results import export_results
from retro_mem.stock import get_terminal_check

TERMINAL_CHECK = get_terminal_check(use_stock=True)


TARGETS = [
       ("uspto_1", "COC(=O)C(OC(C)(C)C)c1c(Br)sc2ccccc12"),  # 13 atoms
    ("uspto_2", "COC(=O)c1cc(C2CC2)cnc1Nc1ccc2c(ccn2-c2cccc(F)c2)c1"),  # 14 atoms
    ("uspto_3", "CC1CN(Cc2cccc(-c3ccnc(NCCc4ccc(O)cc4)n3)c2)CC(C)N1"),  # 13 atoms
    ("uspto_4", "CC(C)C(O)Cc1ccccc1F"),  # 12 atoms
    ("uspto_5", "COCOc1c(C)ccc2c1C(O)N(C(C)(C)c1ccccc1)C2=O"),  # 15 atoms
    ("uspto_6", "CC(C)(C)OC(=O)N1CCC(N(C(=O)c2ccc(-c3cnco3)c(N)c2)C2CC2)CC1"),  # 14 atoms
    ("uspto_7", "Nc1ccc(Oc2ncnn3cccc23)c(F)c1"),  # 12 atoms
    ("uspto_8", "CC(=O)N1CCC(c2cccnc2Oc2ccc(Nc3ccc(C)cn3)cc2)CC1"),  # 11 atoms
    ("uspto_9", "CC(C)(C)OC(=O)NCc1cccc(Cn2c(O)nc3c(Cl)nc4ccccc4c32)c1"),  # 12 atoms
    ("uspto_10", "CC1(C)CCC(n2cncn2)=CC1=O"),  # 11 atoms
    ("uspto_11", "C(=O)NCCC1CCc2ncc3c(c21)CCO3"),  # 14 atoms
    ("uspto_12", "Clc1nccc(Nc2cc(C3CCCC3)n[nH]2)n1"),  # 14 atoms
    ("uspto_13", "CCOc1ccc(-c2nnc(N)s2)cc1OCC"),  # 10 atoms
    ("uspto_14", "O=C1c2ccc([N+](=O)[O-])cc2C(=O)N1CSc1ccncc1"),  # 13 atoms
    ("uspto_15", "Cc1ncc(N)cc1-c1cnc(OC(F)F)c(N2CCOCC2)c1"),  # 14 atoms
    ("uspto_16", "C(C#N)(COc1ccccc1Cl)C(=O)O"),  # 15 atoms
    ("uspto_17", "O=C(CCCCc1ccccc1)c1ccc(CCI)cc1"),  # 14 atoms
    ("uspto_18", "CCOC(=O)c1cc(-c2ccccc2)n(-c2ccc([N+](=O)[O-])cn2)c1C"),  # 12 atoms
    ("uspto_19", "CNC(=O)c1ccccc1N(C)c1nc(Nc2cc(N)ccc2OC)ncc1Cl"),  # 12 atoms
    ("uspto_20", "O=c1c2cnccc2c(I)cn1Cc1ccccc1"),  # 15 atoms
]


def run_single(name, smiles, memory, knowledge=None, verbose=True, flags=None):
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
        flags=flags,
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

def run_stream(targets, memory=None, knowledge=None, flags=None, backend="mistral"):
    if memory is None:
        memory = EpisodicStore(max_size=500)

    results = []
    for name, smiles in targets:
        r = run_single(name, smiles, memory, knowledge=knowledge, flags=flags)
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

    export_results(results, backend=backend)
    return results

if __name__ == "__main__":
    memory = EpisodicStore(max_size=500)

    knowledge = None
    tier1_path = os.path.join(os.path.dirname(__file__), "..", "data", "tier1_store")
    if os.path.isdir(tier1_path):
        knowledge = KnowledgeStore(persist_dir=tier1_path)
        print(f"[tier1] Loaded knowledge store: {knowledge.stats()}")

    name_mode = "--name" in sys.argv
    flags = AblationFlags(name_vs_smiles="name") if name_mode else None
    backend = "mistral-name" if name_mode else "mistral"

    run_stream(TARGETS, memory, knowledge=knowledge, flags=flags, backend=backend)
