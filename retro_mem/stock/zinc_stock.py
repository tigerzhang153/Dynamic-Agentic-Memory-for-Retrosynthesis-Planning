"""ZINC building-block stock (AiZynthFinder format) — InChIKey-based membership.

Source: Figshare DOI 10.6084/m9.figshare.12334577.v1, file
zinc_stock_17_04_20.hdf5 (ZINC snapshot, 17 April 2020, MIT licensed).

The file stores InChIKeys only — no SMILES — so membership must be checked
by converting the query molecule to its InChIKey at lookup time, exactly as
AiZynthFinder itself does. This keeps the check canonicalization-invariant:
any SMILES that RDKit parses to the same structure (regardless of which
canonical SMILES string a tree node happens to carry) maps to the same
InChIKey and gives the same in_stock() result.
"""
from __future__ import annotations
import sys
from pathlib import Path

import requests
import tables
from rdkit import Chem

from ..reagents import reagent_smiles_set, ionic_split_variant
from ..tree.node import canonicalize

# ---------------------------------------------------------------------------
# Curated allowlist — tiny purchasable reagents absent from the ZINC 2020
# snapshot because ZINC excludes molecules below ~MW 100.  This list is NOT
# for reaction conditions / catalysts (those live in reagents.py); it is for
# commercially available starting materials that simply aren't in the ZINC
# file.  Chemists: extend this set as new tiny reagents appear in failure logs.
# ---------------------------------------------------------------------------
ALWAYS_AVAILABLE_REAGENTS: frozenset[str] = frozenset({
    # C1 amines & N-sources
    "CN",       # methylamine
    "CNC",      # dimethylamine
    "N",        # ammonia  (also in reagents.py/NH3, kept here for clarity)
    # C2 amines
    "CCN",      # ethylamine
    "CCNCC",    # diethylamine
    # C1 electrophiles (methyl transfer agents)
    "CI",       # iodomethane (methyl iodide)
    "CBr",      # bromomethane
    "CCl",      # chloromethane
    # C2 electrophiles
    "CCI",      # ethyl iodide
    "CCBr",     # ethyl bromide
    "CCCl",     # ethyl chloride
    # C1–C2 alcohols  (also in reagents.py as MeOH/EtOH, kept for clarity)
    "CO",       # methanol
    "CCO",      # ethanol
    # C1 carbonyl
    "C=O",      # formaldehyde  (also reagents.py/CH2O)
    # C3 amine / alcohol
    "CCCN",     # propylamine
    "CCCO",     # 1-propanol
})

# Pre-canonicalized at import time for O(1) lookup; same RDKit path as
# canonicalize() / reagent_smiles_set() so spelling variants all hit.
_ALWAYS_AVAILABLE_CANON: frozenset[str] = frozenset(
    Chem.MolToSmiles(m)
    for s in ALWAYS_AVAILABLE_REAGENTS
    if (m := Chem.MolFromSmiles(s)) is not None
)

ZINC_STOCK_URL = "https://ndownloader.figshare.com/files/23086469"
ZINC_STOCK_MD5 = "00de71724ec1d4a8463c1b0d8a5d0941"
ZINC_STOCK_FILENAME = "zinc_stock_17_04_20.hdf5"
DEFAULT_CACHE_DIR = Path("data/stock")
MIN_EXPECTED_ROWS = 1_000_000  # sanity floor; real file has ~17.4M InChIKeys

# Module-level loaded stock — populated by init_stock(). Kept as a single
# in-memory set[str] for O(1) membership; this is the only stock-membership
# path (in_stock / in_stock_or_reagent), per the no-fallback contract.
_STOCK_KEYS: set[str] | None = None


def download_zinc_stock(cache_dir: Path | str = DEFAULT_CACHE_DIR,
                         filename: str = ZINC_STOCK_FILENAME) -> Path:
    """Stream the ZINC stock HDF5 to cache_dir, skipping if already present."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / filename
    if path.exists() and path.stat().st_size > 0:
        return path

    tmp_path = path.with_suffix(path.suffix + ".part")
    with requests.get(ZINC_STOCK_URL, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = 100 * downloaded / total
                    print(f"\r  downloading {filename}: "
                          f"{downloaded / 1e6:.0f}/{total / 1e6:.0f} MB ({pct:.0f}%)",
                          end="", file=sys.stderr)
        print(file=sys.stderr)
    tmp_path.rename(path)
    return path


def load_zinc_stock(path: Path | str) -> set[str]:
    """Load InChIKeys from the AiZynthFinder ZINC stock HDF5 into a set.

    The file is a pandas "fixed"-format HDFStore written ~2020, which modern
    pandas (`pd.read_hdf`) fails to read (NoSuchNodeError on `.description`
    — a known pandas/pytables format-detection incompatibility for legacy
    fixed-format blocks). We instead read the raw block layout directly via
    pytables: `/table/blockN_items` names the column(s), `/table/blockN_values`
    is a single-entry VLArray holding an (n_rows, n_cols) object array.

    Fails loudly (FileNotFoundError / ValueError) rather than silently
    returning an empty stock, since an empty stock would make every
    non-purchasable molecule look unterminatable.
    """
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(
            f"ZINC stock file not found or empty at {path}. "
            "Call download_zinc_stock() first."
        )

    with tables.open_file(str(path), mode="r") as f:
        table_group = f.get_node("/table")
        inchi_idx = None
        values_node = None
        for items_node in table_group._f_iter_nodes():
            if not items_node._v_name.endswith("_items"):
                continue
            items = [it.decode() if isinstance(it, bytes) else str(it)
                     for it in items_node[:]]
            for i, col in enumerate(items):
                if "inchi" in col.lower():
                    inchi_idx = i
                    values_name = items_node._v_name.replace("_items", "_values")
                    values_node = f.get_node(f"/table/{values_name}")
                    break
            if values_node is not None:
                break

        if values_node is None:
            raise ValueError(f"Expected an InChIKey column in {path}, found no matching block")

        block = values_node[0]
        col_data = block[:, inchi_idx]
        result = {x.decode() if isinstance(x, bytes) else str(x) for x in col_data}

    if len(result) < MIN_EXPECTED_ROWS:
        raise ValueError(
            f"Loaded only {len(result)} InChIKeys from {path} — expected "
            f"at least {MIN_EXPECTED_ROWS}. File may be truncated or corrupted."
        )
    return result


def init_stock(path: Path | str | None = None,
                cache_dir: Path | str = DEFAULT_CACHE_DIR,
                download: bool = True) -> int:
    """Load (downloading if needed) the ZINC stock into module state.

    Returns the number of InChIKeys loaded.
    """
    global _STOCK_KEYS
    if path is None:
        path = Path(cache_dir) / ZINC_STOCK_FILENAME
        if download and not Path(path).exists():
            path = download_zinc_stock(cache_dir)
    _STOCK_KEYS = load_zinc_stock(path)
    return len(_STOCK_KEYS)


def set_active_stock(inchi_keys: set[str]) -> None:
    """Inject a pre-loaded InChIKey set directly (e.g. for tests)."""
    global _STOCK_KEYS
    _STOCK_KEYS = inchi_keys


def in_stock(smiles: str) -> bool:
    """True if `smiles` matches an InChIKey in the loaded ZINC stock.

    This is the only stock-membership path — canonicalize via RDKit Mol,
    then InChIKey, then check the in-memory set.
    """
    if _STOCK_KEYS is None:
        raise RuntimeError(
            "ZINC stock not loaded — call init_stock() or set_active_stock() first."
        )
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    key = Chem.MolToInchiKey(mol)
    return key in _STOCK_KEYS


def in_stock_or_reagent(smiles: str) -> bool:
    """True if `smiles` is a ZINC stock molecule, a known reagent, or in the
    always-available allowlist.

    Allowlist and reagent checks run first (small in-memory sets, no ZINC
    stock required). A covalently-written salt (e.g. "[F][K]") is also
    checked against its ionic-dissociated form ("[K+].[F-]") — see
    reagents.ionic_split_variant — since REAGENT_FORMULAS stores salts
    ionically and the two notations don't canonicalize to the same SMILES.
    """
    canon = canonicalize(smiles)
    if canon is not None and (
        canon in _ALWAYS_AVAILABLE_CANON or canon in reagent_smiles_set()
    ):
        return True
    variant = ionic_split_variant(smiles)
    if variant is not None and variant in reagent_smiles_set():
        return True
    return in_stock(smiles)


def get_terminal_check(use_zinc_stock: bool, zinc_stock_path: str | None = None,
                        cache_dir: Path | str = DEFAULT_CACHE_DIR):
    """Build the terminal-check callable for AOGraph(..., terminal_check=...).

    Returns None when use_zinc_stock is False (AOGraph falls back to its
    legacy precomputed building_blocks | reagents set).
    """
    if not use_zinc_stock:
        return None
    if _STOCK_KEYS is None:
        init_stock(path=zinc_stock_path, cache_dir=cache_dir)
    return in_stock_or_reagent
