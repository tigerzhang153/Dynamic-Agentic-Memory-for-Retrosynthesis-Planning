import sys
import os
import csv
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rdkit import Chem
from rdkit import RDLogger

from retro_mem.memory.tier1 import KnowledgeStore
from retro_mem.memory.tier2 import EpisodicStore
from retro_mem.agent.loop_mistral import RetroAgent
from retro_mem.agent.prompts import AblationFlags
from retro_mem.export_results import export_results
from retro_mem.stock import get_terminal_check

RDLogger.DisableLog("rdApp.*")

TERMINAL_CHECK = get_terminal_check(use_stock=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)

SMILES_KEYS = ("smiles", "target_smiles", "product", "product_smiles",
               "target", "canonical_smiles", "mol")
NAME_KEYS = ("name", "id", "target_id", "rxn_id", "idx")


# ---------------------------------------------------------------- CSV loading

def resolve_csv_path(path):
    """Resolve a CSV path against cwd, then repo root, then repo/data."""
    candidates = [
        path,
        os.path.join(REPO_ROOT, path),
        os.path.join(REPO_ROOT, "data", path),
        os.path.join(SCRIPT_DIR, path),
    ]
    for c in candidates:
        c = os.path.abspath(c)
        if os.path.isfile(c):
            return c
    tried = "\n  ".join(os.path.abspath(c) for c in candidates)
    raise FileNotFoundError(f"could not find CSV {path!r}. Tried:\n  {tried}")


def load_targets(path, limit=None, offset=0, smiles_col=None, name_col=None,
                 canonicalize=True):
    """Read (name, smiles) pairs from a CSV.

    Column detection order: explicit --smiles-col > known header names >
    first column (headerless files).
    """
    path = resolve_csv_path(path)
    stem = os.path.splitext(os.path.basename(path))[0]

    with open(path, newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            has_header = csv.Sniffer().has_header(sample)
        except csv.Error:
            has_header = False
        rows = list(csv.reader(f))

    if not rows:
        raise ValueError(f"{path} is empty")

    if not has_header:
        # csv.Sniffer can't tell a header from data when every column is a
        # plain string (e.g. "name,smiles"); fall back to matching known
        # column names against the first row.
        first_row = {c.strip().lower() for c in rows[0]}
        if first_row & set(SMILES_KEYS + NAME_KEYS):
            has_header = True

    if has_header:
        header = [h.strip().lower() for h in rows[0]]
        body = rows[1:]
        if smiles_col:
            key = smiles_col.strip().lower()
            if key not in header:
                raise ValueError(f"column {smiles_col!r} not in header {header}")
            smi_i = header.index(key)
        else:
            smi_i = next((i for i, h in enumerate(header) if h in SMILES_KEYS), None)
            if smi_i is None:
                raise ValueError(
                    f"no SMILES column found in {header}. "
                    f"Expected one of {SMILES_KEYS}, or pass --smiles-col."
                )
        if name_col:
            key = name_col.strip().lower()
            name_i = header.index(key) if key in header else None
        else:
            name_i = next((i for i, h in enumerate(header) if h in NAME_KEYS), None)
        print(f"[csv] header={header}  smiles_col={header[smi_i]!r}  "
              f"name_col={header[name_i]!r}" if name_i is not None
              else f"[csv] header={header}  smiles_col={header[smi_i]!r}  name_col=None")
    else:
        body, smi_i, name_i = rows, 0, None
        print(f"[csv] no header detected, using column 0 as SMILES")

    if offset:
        body = body[offset:]

    targets, skipped, dupes = [], 0, 0
    seen = set()

    for n, row in enumerate(body, start=offset + 1):
        if not row or smi_i >= len(row) or not row[smi_i].strip():
            continue

        raw = row[smi_i].strip()
        mol = Chem.MolFromSmiles(raw)
        if mol is None:
            skipped += 1
            print(f"[skip] row {n}: unparseable SMILES {raw!r}")
            continue

        smiles = Chem.MolToSmiles(mol) if canonicalize else raw

        if smiles in seen:
            dupes += 1
            continue
        seen.add(smiles)

        if name_i is not None and name_i < len(row) and row[name_i].strip():
            name = row[name_i].strip()
        else:
            name = f"{stem}_{n}"

        targets.append((name, smiles))

        if limit and len(targets) >= limit:
            break

    print(f"[csv] {path}")
    print(f"[csv] loaded {len(targets)} targets  (skipped {skipped} unparseable, "
          f"{dupes} duplicates)")
    if not targets:
        raise ValueError(f"no usable targets in {path}")

    return targets, path


# ---------------------------------------------------------------- benchmarking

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

    # NOTE: writing to memory must happen regardless of verbosity.
    if result["solved"]:
        route = result["graph"].extract_route()
        if verbose:
            print(f"Route ({len(route)} steps):")
        for i, step in enumerate(route, 1):
            if verbose:
                print(f"  Step {i}: {' + '.join(step['reactants'])} → {step['product']}")
            memory.mark_solved(step["product"], step["reactants"])

    return result


def run_stream(targets, memory=None, knowledge=None, flags=None, backend="mistral"):
    if memory is None:
        memory = EpisodicStore(max_size=500)

    results = []
    for i, (name, smiles) in enumerate(targets, 1):
        print(f"\n[{i}/{len(targets)}]")
        r = run_single(name, smiles, memory, knowledge=knowledge, flags=flags)
        route = r["graph"].extract_route() if r["solved"] else []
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

    n_solved = sum(1 for r in results if r["solved"])
    print(f"\nSolve rate: {n_solved}/{len(results)} = {n_solved/len(results):.1%}")

    export_results(results, backend=backend)
    return results


# ---------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description="Run retrosynthesis benchmark from a CSV.")
    p.add_argument("--csv", default="simple_200.csv",
                   help="path to CSV (relative to cwd, repo root, or repo/data); "
                        "defaults to data/simple_200.csv")
    p.add_argument("--smiles-col", default=None, help="override SMILES column name")
    p.add_argument("--name-col", default=None, help="override name/id column name")
    p.add_argument("--limit", type=int, default=None, help="max targets to run")
    p.add_argument("--offset", type=int, default=0, help="skip N data rows")
    p.add_argument("--no-canonical", action="store_true",
                   help="use raw SMILES strings instead of RDKit canonical form")
    p.add_argument("--name", action="store_true", help="name_vs_smiles ablation")
    p.add_argument("--no-tier1", action="store_true", help="disable Tier 1 knowledge store")
    p.add_argument("--tag", default=None, help="label passed to export_results")
    args = p.parse_args()

    targets, csv_path = load_targets(
        args.csv,
        limit=args.limit,
        offset=args.offset,
        smiles_col=args.smiles_col,
        name_col=args.name_col,
        canonicalize=not args.no_canonical,
    )

    memory = EpisodicStore(max_size=500)

    knowledge = None
    if not args.no_tier1:
        tier1_path = os.path.join(REPO_ROOT, "data", "tier1_store")
        if os.path.isdir(tier1_path):
            knowledge = KnowledgeStore(persist_dir=tier1_path)
            print(f"[tier1] Loaded knowledge store from {tier1_path}")
            print(f"[tier1] stats: {knowledge.stats()}")
        else:
            print(f"[tier1] No store at {tier1_path} — running without Tier 1")

    flags = AblationFlags(name_vs_smiles="name") if args.name else None

    stem = os.path.splitext(os.path.basename(csv_path))[0]
    backend = args.tag or ("mistral-" + stem + ("-name" if args.name else ""))
    print(f"[run] backend tag: {backend}")

    run_stream(targets, memory, knowledge=knowledge, flags=flags, backend=backend)


if __name__ == "__main__":
    main()
