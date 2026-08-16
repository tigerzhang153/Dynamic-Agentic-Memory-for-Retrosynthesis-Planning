"""
PaRoutes target/stock/reference-route loading — a framework kept fully
separate from retro_mem.stock (the default eMolecules-based framework used
by run_experiment_mistral_*.py).

Never call retro_mem.stock.init_stock/build_inventory_cache/etc. from here:
PaRoutes has its own stock file per route set and must not touch
data/inventory.pkl or data/stock/inventory_smiles_cache.pkl.

Call order for wiring PaRoutes stock into AOGraph's terminal check:
    from retro_mem.stock import set_active_stock, get_terminal_check
    set_active_stock(load_stock(route_set))      # MUST come first
    terminal_check = get_terminal_check(use_stock=True)

set_active_stock() overwrites retro_mem.stock's process-global _STOCK_KEYS —
do not run a PaRoutes experiment and an eMolecules-based experiment
(run_experiment_mistral_*.py) in the same Python process; each is meant to
be its own `python ...` invocation, so the global stock swap never leaks
across frameworks.
"""
from __future__ import annotations
import json
from pathlib import Path

from ..tree.node import canonicalize
from .compare import route_tree_to_steps

DATA_DIR = Path("data/paroutes")
ROUTE_SETS = ("n1", "n5")


def _require_route_set(route_set: str) -> None:
    if route_set not in ROUTE_SETS:
        raise ValueError(f"route_set must be one of {ROUTE_SETS}, got {route_set!r}")


def load_targets(route_set: str, data_dir: Path | str = DATA_DIR) -> list[tuple[str, str]]:
    """Returns [(name, smiles), ...] from targets_{route_set}.txt (one SMILES
    per line, no header) — matches the (name, smiles) shape run_stream()
    already expects from CSV-loaded target lists."""
    _require_route_set(route_set)
    path = Path(data_dir) / f"targets_{route_set}.txt"
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    return [(f"paroutes_{route_set}_{i}", smi) for i, smi in enumerate(lines)]


def load_stock(route_set: str, data_dir: Path | str = DATA_DIR) -> set[str]:
    """Returns the canonical-SMILES stock set from stock_{route_set}.txt.
    Does NOT touch retro_mem.stock module state — caller must pass the
    result to retro_mem.stock.set_active_stock() explicitly (see module
    docstring for the required call order)."""
    _require_route_set(route_set)
    path = Path(data_dir) / f"stock_{route_set}.txt"
    canon: set[str] = set()
    for line in path.read_text().splitlines():
        smi = line.strip()
        if not smi:
            continue
        c = canonicalize(smi)
        if c is not None:
            canon.add(c)
    return canon


def load_reference_routes(
    route_set: str, data_dir: Path | str = DATA_DIR
) -> dict[str, list[dict]]:
    """Returns {canonical_target_smiles: route_steps} from
    ref_routes_{route_set}.json, keyed by each route's own (re-canonicalized)
    root SMILES rather than file order/index, so lookup doesn't depend on
    ref_routes_*.json and targets_*.txt staying in lockstep order."""
    _require_route_set(route_set)
    path = Path(data_dir) / f"ref_routes_{route_set}.json"
    trees = json.loads(path.read_text())
    routes: dict[str, list[dict]] = {}
    for tree in trees:
        canon = canonicalize(tree.get("smiles", ""))
        if canon is None:
            continue
        routes[canon] = route_tree_to_steps(tree)
    return routes
