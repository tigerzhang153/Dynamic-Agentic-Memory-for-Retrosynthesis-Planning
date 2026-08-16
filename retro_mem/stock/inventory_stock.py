"""eMolecules-scale building-block stock (syntheseus inventory format) — canonical-SMILES
membership.

Source: data/inventory.pkl — a pickled syntheseus.search.mol_inventory.SmilesListInventory
holding ~23.08M syntheseus.interface.molecule.Molecule objects (SMILES only; identifier/
metadata left at their defaults). The molecule count matches the eMolecules building-block
stock cited in AiZynthFinder benchmarks (23,077,162), within snapshot-version noise —
almost certainly the same catalog.

The source pickle needs the `syntheseus` package to unpickle normally, and even with it
installed, materializing tens of millions of Molecule objects is far too slow for routine
use. Instead we stream-parse the pickle's opcode stream directly (pickletools.genops) to
pull out just the SMILES strings, without ever constructing the Python objects. Extracted
SMILES are canonicalized once — mirroring what syntheseus's own SmilesListInventory does at
construction time — and cached to disk as a flat set, so this expensive pass only ever runs
once per machine.
"""
from __future__ import annotations
import pickle
import pickletools
from pathlib import Path

from rdkit import Chem

from ..operators.organometallic import is_reagent_like
from ..reagents import reagent_smiles_set, ionic_split_variant
from ..tree.node import canonicalize
from .zinc_stock import _ALWAYS_AVAILABLE_CANON

INVENTORY_SOURCE_PATH = Path("data/inventory.pkl")
DEFAULT_CACHE_DIR = Path("data/stock")
INVENTORY_CACHE_FILENAME = "inventory_smiles_cache.pkl"
MIN_EXPECTED_ROWS = 15_000_000  # sanity floor; real extraction yields ~23.08M canonical SMILES

# Module-level loaded stock — populated by init_stock(). Single in-memory set[str] of
# canonical SMILES for O(1) membership; this is the only stock-membership path (in_stock /
# in_stock_or_reagent), per the no-fallback contract.
_STOCK_KEYS: set[str] | None = None


def extract_smiles_from_inventory(path: Path | str) -> list[str]:
    """Pull every SMILES string out of the pickled SmilesListInventory without constructing
    any Molecule/SmilesListInventory objects.

    Collects every fresh (non-memoized) string opcode in the stream. Pickle memoizes
    repeated objects, so the handful of dict-key/class/module strings ('smiles',
    'identifier', 'metadata', 'Molecule', ...) are only ever emitted once each — every
    other fresh string is therefore a per-molecule SMILES value (each SMILES is unique, so
    none of them get memoized). The few one-time header strings that slip through are
    harmless: they aren't valid SMILES, so RDKit silently drops them during canonicalization
    in build_inventory_cache().
    """
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Inventory source not found or empty at {path}.")

    smiles_out: list[str] = []
    with open(path, "rb") as f:
        for opcode, arg, _pos in pickletools.genops(f):
            if opcode.name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8"):
                smiles_out.append(arg)

    if len(smiles_out) < MIN_EXPECTED_ROWS:
        raise ValueError(
            f"Extracted only {len(smiles_out)} SMILES from {path} — expected at least "
            f"{MIN_EXPECTED_ROWS}. Pickle structure may have changed, or the file is truncated."
        )
    return smiles_out


def build_inventory_cache(source_path: Path | str = INVENTORY_SOURCE_PATH,
                           cache_path: Path | str | None = None) -> Path:
    """Extract + canonicalize the inventory pickle once and write the result to `cache_path`
    as a flat pickled set[str] of canonical SMILES. Subsequent loads read this small cache
    directly instead of re-scanning the multi-GB source file."""
    source_path = Path(source_path)
    cache_path = Path(cache_path) if cache_path else DEFAULT_CACHE_DIR / INVENTORY_CACHE_FILENAME
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    raw = extract_smiles_from_inventory(source_path)
    canon: set[str] = set()
    for smi in raw:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            canon.add(Chem.MolToSmiles(mol))

    tmp_path = cache_path.with_suffix(cache_path.suffix + ".part")
    with open(tmp_path, "wb") as f:
        pickle.dump(canon, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_path.rename(cache_path)
    return cache_path


def load_inventory_stock(cache_path: Path | str | None = None,
                          source_path: Path | str = INVENTORY_SOURCE_PATH,
                          rebuild: bool = False) -> set[str]:
    """Load the canonical-SMILES inventory stock, building the cache from `source_path`
    first if it doesn't exist yet (or `rebuild=True`).

    Fails loudly rather than silently returning an empty stock, since an empty stock would
    make every non-purchasable molecule look unterminatable.
    """
    cache_path = Path(cache_path) if cache_path else DEFAULT_CACHE_DIR / INVENTORY_CACHE_FILENAME
    if rebuild or not cache_path.exists() or cache_path.stat().st_size == 0:
        build_inventory_cache(source_path, cache_path)

    with open(cache_path, "rb") as f:
        result = pickle.load(f)

    if len(result) < MIN_EXPECTED_ROWS:
        raise ValueError(
            f"Loaded only {len(result)} canonical SMILES from {cache_path} — expected at "
            f"least {MIN_EXPECTED_ROWS}. Cache may be stale or corrupted; call with "
            "rebuild=True."
        )
    return result


def init_stock(cache_path: Path | str | None = None,
                source_path: Path | str = INVENTORY_SOURCE_PATH,
                rebuild: bool = False) -> int:
    """Load (building the cache if needed) the inventory stock into module state.

    Returns the number of canonical SMILES loaded.
    """
    global _STOCK_KEYS
    _STOCK_KEYS = load_inventory_stock(cache_path, source_path, rebuild)
    return len(_STOCK_KEYS)


def set_active_stock(smiles_keys: set[str]) -> None:
    """Inject a pre-loaded canonical-SMILES set directly (e.g. for tests)."""
    global _STOCK_KEYS
    _STOCK_KEYS = smiles_keys


def in_stock(smiles: str) -> bool:
    """True if `smiles` canonicalizes to a member of the loaded inventory stock."""
    if _STOCK_KEYS is None:
        raise RuntimeError(
            "Inventory stock not loaded — call init_stock() or set_active_stock() first."
        )
    canon = canonicalize(smiles)
    if canon is None:
        return False
    return canon in _STOCK_KEYS


def in_stock_or_reagent(smiles: str) -> bool:
    """True if `smiles` is an inventory stock molecule, a known reagent, or in the
    always-available allowlist.

    Allowlist and reagent checks run first (small in-memory sets, no inventory stock
    required). A covalently-written salt (e.g. "[F][K]") is also checked against its
    ionic-dissociated form ("[K+].[F-]") — see reagents.ionic_split_variant — since
    REAGENT_FORMULAS stores salts ionically and the two notations don't canonicalize to the
    same SMILES.
    """
    canon = canonicalize(smiles)
    if canon is not None and (
        canon in _ALWAYS_AVAILABLE_CANON or canon in reagent_smiles_set()
    ):
        return True
    variant = ionic_split_variant(smiles)
    if variant is not None and variant in reagent_smiles_set():
        return True
    # Structural reagent test, after the name-based lookups above so curated
    # REAGENT_FORMULAS entries keep their exact canonical forms. Catches the
    # organometallics and boron reagents the policy invents per-substrate,
    # which no name table can enumerate — see operators/organometallic.py for
    # the measured cost of expanding these as if they were search goals.
    if canon is not None and is_reagent_like(canon):
        return True
    return in_stock(smiles)


def get_terminal_check(use_stock: bool, cache_path: str | None = None,
                        source_path: str | None = None):
    """Build the terminal-check callable for AOGraph(..., terminal_check=...).

    Returns None when use_stock is False (AOGraph falls back to its legacy precomputed
    building_blocks | reagents set).
    """
    if not use_stock:
        return None
    if _STOCK_KEYS is None:
        init_stock(cache_path=cache_path,
                    source_path=source_path or INVENTORY_SOURCE_PATH)
    return in_stock_or_reagent
