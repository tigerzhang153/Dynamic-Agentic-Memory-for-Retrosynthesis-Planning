"""
Run the RetroAgent (Groq/Llama backend) against a PaRoutes route set (n1 or
n5) and score solved routes against PaRoutes' own step-by-step ground-truth
reference route.

Identical to run_experiment_paroutes.py except for the RetroAgent import
(retro_mem.agent.loop_llama instead of .loop_mistral) and the default export
tag — see loop_llama.py's module docstring for what differs behind that
import (client, n=1 only, longer rate-limit backoff). Kept as a separate
script rather than a --backend flag to match this repo's existing
per-backend convention.

Both --alpha/--chem-c (the Tango* chemical score) and --exclude-ref-routes
are carried over deliberately: a backend comparison is only meaningful if
every backend is scored under the same retrieval and reward configuration,
and --exclude-ref-routes in particular changes the headline number rather
than just the noise (15.5% of n1 reference steps are otherwise graftable
verbatim).
"""
import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rdkit import RDLogger

from retro_mem.memory.tier1 import KnowledgeStore
from retro_mem.memory.tier2 import EpisodicStore
from retro_mem.agent.loop_llama import RetroAgent
from retro_mem.agent.prompts import AblationFlags
from retro_mem.export_results import export_results
from retro_mem.operators.similarity import DEFAULT_C, make_stock_scorer
from retro_mem.stock import set_active_stock, get_terminal_check
from retro_mem.tree.node import canonicalize
from retro_mem.paroutes import (
    load_targets, load_stock, load_reference_routes, compare_routes,
    trace_divergence, print_divergence_trace,
)

RDLogger.DisableLog("rdApp.*")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)


def _format_step(step: dict) -> str:
    return f"{' + '.join(step['reactants'])} -> {step['product']}"


def print_route_comparison(ground_truth: dict) -> None:
    """Side-by-side view of a solved target's predicted route against
    PaRoutes' reference route — not just the summary metrics, but which
    specific steps matched, and which are unique to each side. Matched
    steps are real agreement with the known precedent; predicted-only steps
    are a DIFFERENT (not necessarily wrong — see the recall/precision
    numbers) disconnection than PaRoutes recorded; reference-only steps are
    precedented steps the agent's search never reached."""
    print(
        f"Ground truth comparison: exact_match={ground_truth['exact_match']}  "
        f"precision={ground_truth['step_precision']}  "
        f"recall={ground_truth['step_recall']}  "
        f"f1={ground_truth['step_f1']}"
    )
    matched = ground_truth["matched"]
    pred_only = ground_truth["predicted_only"]
    ref_only = ground_truth["reference_only"]

    print(f"  Matched ({len(matched)}/{ground_truth['predicted_step_count']} predicted, "
          f"{len(matched)}/{ground_truth['reference_step_count']} reference):")
    for step in matched:
        print(f"    [=] {_format_step(step)}")

    if pred_only:
        print(f"  Predicted only ({len(pred_only)}) — agent's steps not in the reference route:")
        for step in pred_only:
            print(f"    [+] {_format_step(step)}")

    if ref_only:
        print(f"  Reference only ({len(ref_only)}) — reference steps the agent didn't take:")
        for step in ref_only:
            print(f"    [-] {_format_step(step)}")


# ---------------------------------------------------------------- benchmarking

def run_single(name, smiles, memory, terminal_check, reference_routes,
                knowledge=None, verbose=True, flags=None, use_smiles_corrector=False,
                chem_scorer=None, alpha=1.0):
    if verbose:
        print(f"\n{'='*50}")
        print(f"Target: {name}  ({smiles})")
        print(f"{'='*50}")

    agent = RetroAgent(
        building_blocks=set(),
        memory=memory,
        knowledge=knowledge,
        max_iterations=50,
        terminal_check=terminal_check,
        flags=flags,
        use_smiles_corrector=use_smiles_corrector,
        chem_scorer=chem_scorer,
        alpha=alpha,
    )
    result = agent.solve(smiles)

    route = result["graph"].extract_route() if result["solved"] else []
    ref_steps = reference_routes.get(canonicalize(smiles))
    ground_truth = None
    if result["solved"] and ref_steps is not None:
        ground_truth = compare_routes(route, ref_steps)
    result["route"] = route
    result["ground_truth"] = ground_truth

    if verbose:
        print(f"Solved:     {result['solved']}")
        print(f"Iterations: {result['iterations']}")
        print(f"Memory:     {result['memory_metrics']}")
        print(f"Rejections: {result.get('rejection_counts', {})} "
              f"(exact repeats: {result.get('exact_repeats', 0)})")
        if ground_truth is not None:
            print_route_comparison(ground_truth)
        # Driven by the reference tree, not extract_route() — so this runs
        # (and is most useful) even when the target never solved, pinpointing
        # exactly which molecule the search went a different way at.
        if ref_steps is not None:
            print_divergence_trace(trace_divergence(result["graph"], ref_steps))

    # NOTE: writing to memory must happen regardless of verbosity.
    if result["solved"]:
        if verbose:
            print(f"Route ({len(route)} steps):")
        for i, step in enumerate(route, 1):
            if verbose:
                print(f"  Step {i}: {' + '.join(step['reactants'])} → {step['product']}")
            memory.mark_solved(step["product"], step["reactants"])

    return result


def run_stream(targets, route_set, memory=None, knowledge=None, flags=None, backend=None,
               use_smiles_corrector=False, alpha=1.0, chem_c=None):
    if memory is None:
        memory = EpisodicStore(max_size=500)

    # PaRoutes stock replaces the default eMolecules inventory for this
    # process only — set_active_stock() MUST run before get_terminal_check(),
    # which otherwise lazily loads the eMolecules inventory the first time
    # it's called (see retro_mem/paroutes/loader.py docstring).
    stock = load_stock(route_set)
    set_active_stock(stock)
    terminal_check = get_terminal_check(use_stock=True)
    reference_routes = load_reference_routes(route_set)
    print(f"[paroutes] route_set={route_set}  stock={len(stock)}  "
          f"reference_routes={len(reference_routes)}")

    # Tango*-style chemical value signal, built over the PaRoutes stock — the
    # goal set for UNCONSTRAINED planning is "anything buyable". Only built
    # when it can actually matter: at alpha=1.0 AOGraph multiplies f_chem by
    # zero, so constructing 13k fingerprints would be pure waste.
    chem_scorer = None
    if alpha < 1.0:
        scorer_kwargs = {} if chem_c is None else {"c": chem_c}
        chem_scorer = make_stock_scorer(stock, **scorer_kwargs)
        print(f"[tango] chem_scorer over {len(chem_scorer)} stock molecules  "
              f"alpha={alpha}  c={chem_c if chem_c is not None else DEFAULT_C}")

    results = []
    for i, (name, smiles) in enumerate(targets, 1):
        print(f"\n[{i}/{len(targets)}]")
        r = run_single(name, smiles, memory, terminal_check, reference_routes,
                        knowledge=knowledge, flags=flags,
                        use_smiles_corrector=use_smiles_corrector,
                        chem_scorer=chem_scorer, alpha=alpha)
        mm = r.get("memory_metrics", {})
        results.append({
            "name": name,
            "target_smiles": smiles,
            "solved": r["solved"],
            "iterations": r["iterations"],
            "route": r["route"],
            "store_size_after": mm.get("store_size", 0),
            "hit_rate": mm.get("hit_rate", 0),
            "memory_metrics": mm,
            "rejection_counts": r.get("rejection_counts", {}),
            "exact_repeats": r.get("exact_repeats", 0),
            "ground_truth": r.get("ground_truth"),
        })

    print("\n--- Stream summary ---")
    for r in results:
        print({k: v for k, v in r.items() if k != "route"})

    n_solved = sum(1 for r in results if r["solved"])
    n_exact = sum(
        1 for r in results
        if r.get("ground_truth") and r["ground_truth"]["exact_match"]
    )
    print(f"\nSolve rate: {n_solved}/{len(results)} = {n_solved/len(results):.1%}")
    if n_solved:
        print(f"Exact route match (of solved): {n_exact}/{n_solved} = {n_exact/n_solved:.1%}")

    export_results(results, backend=backend or f"paroutes-{route_set}-llama")
    return results


# ---------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(
        description="Run retrosynthesis benchmark (Groq/Llama backend) against "
                     "PaRoutes ground-truth routes."
    )
    p.add_argument("--route-set", choices=["n1", "n5"], required=True,
                   help="PaRoutes route set to use")
    p.add_argument("--limit", type=int, default=None, help="max targets to run")
    p.add_argument("--offset", type=int, default=0, help="skip N targets")
    p.add_argument("--name", action="store_true", help="name_vs_smiles ablation")
    p.add_argument("--no-tier1", action="store_true", help="disable Tier 1 knowledge store")
    p.add_argument("--qdrant-url", default=None,
                   help="connect Tier 1 to a real Qdrant server instead of the "
                        "embedded on-disk store (e.g. http://localhost:6333 for "
                        "the docker-compose service) — see "
                        "retro_mem/ingest/migrate_tier1_to_docker.py to move "
                        "existing data there first")
    p.add_argument("--smiles-corrector", action="store_true",
                   help="use the LLM post-hoc corrector on invalid SMILES "
                        "(retro_mem.agent.smiles_corrector) before giving up on them")
    p.add_argument("--exclude-ref-routes", action="store_true",
                   help="hold PaRoutes reference-route reactions out of Tier 1 "
                        "retrieval (requires `python -m retro_mem.ingest.tag_ref_routes` "
                        "to have tagged the collection first). Measured on n1: "
                        "15.5%% of reference steps are otherwise present verbatim "
                        "and graftable with no reasoning — use this for the "
                        "headline number and report the un-flagged run as a "
                        "separate full-corpus upper bound")
    p.add_argument("--alpha", type=float, default=1.0,
                   help="weight on f_avail vs the Tango* chemical score in "
                        "AOGraph's node reward. 1.0 (default) disables the "
                        "chemical term entirely; try 0.5 to enable it")
    p.add_argument("--chem-c", type=float, default=None,
                   help=f"FMS/Tanimoto mix inside the chemical score "
                        f"(default {DEFAULT_C}, Tango*'s published optimum). "
                        f"0.0 skips MCS entirely — much faster, pure fingerprint")
    p.add_argument("--tag", default=None, help="label passed to export_results")
    args = p.parse_args()

    targets = load_targets(args.route_set)
    if args.offset:
        targets = targets[args.offset:]
    if args.limit:
        targets = targets[:args.limit]
    print(f"[paroutes] loaded {len(targets)} targets from route_set={args.route_set}")

    memory = EpisodicStore(max_size=500)

    knowledge = None
    if not args.no_tier1:
        if args.qdrant_url:
            knowledge = KnowledgeStore(url=args.qdrant_url,
                                       exclude_ref_routes=args.exclude_ref_routes)
            print(f"[tier1] Connected to Qdrant server at {args.qdrant_url}")
            print(f"[tier1] stats: {knowledge.stats()}")
        else:
            tier1_path = os.path.join(REPO_ROOT, "data", "tier1_store")
            if os.path.isdir(tier1_path):
                knowledge = KnowledgeStore(persist_dir=tier1_path,
                                           exclude_ref_routes=args.exclude_ref_routes)
                print(f"[tier1] Loaded knowledge store from {tier1_path}")
                print(f"[tier1] stats: {knowledge.stats()}")
            else:
                print(f"[tier1] No store at {tier1_path} — running without Tier 1")
        if knowledge is not None:
            print(f"[tier1] exclude_ref_routes={args.exclude_ref_routes}"
                  + ("" if args.exclude_ref_routes else
                     "  (FULL CORPUS — reference-route reactions are retrievable; "
                     "report this run as an upper bound, not the headline)"))

    flags = AblationFlags(name_vs_smiles="name") if args.name else None

    backend = args.tag or f"paroutes-{args.route_set}-llama"
    print(f"[run] backend tag: {backend}")

    run_stream(targets, args.route_set, memory, knowledge=knowledge, flags=flags, backend=backend,
               use_smiles_corrector=args.smiles_corrector,
               alpha=args.alpha, chem_c=args.chem_c)


if __name__ == "__main__":
    main()
