"""
InChIKey-based reaction hashing, matching PaRoutes' own scheme.

PaRoutes publishes `ref_routes_reaction_hashes.txt` (Zenodo record 7341155) —
every reaction belonging to an n1 or n5 reference route, hashed as

    <sorted reactant InChIKeys, '.'-joined>>><product InChIKey>

It exists specifically so a corpus can be filtered of the benchmark's own
answers before evaluating against it. Without that filter a knowledge store
built from USPTO overlaps the reference routes: measured on this project's
Tier 1 (514,463 records), 15.5% of n1 reference STEPS were present verbatim
(product plus exact reactant set) and therefore recoverable by exact-match
grafting with no reasoning at all. The published list catches 100% of those,
at a cost of ~2.9% of the USPTO-sourced records.

That contamination inflates step-level precision/recall much more than it
inflates route-level solve rate (grafting a whole route needs every step
present), but it has to be controlled and reported either way — hence
tagging rather than deleting: see retro_mem/ingest/tag_ref_routes.py, which
marks matching records `in_ref_routes=True` so the same collection can serve
both the held-out condition and the full-corpus upper bound.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

from rdkit import Chem
from rdkit.Chem import inchi

# InChI generation is the expensive part of hashing a large corpus, and the
# same molecules recur constantly across reaction records, so memoize on the
# SMILES string. Unbounded on purpose: a full-corpus tagging pass is a
# one-shot batch job where the cache paying for itself matters more than its
# footprint, and the caller process exits afterwards.
_IKEY_CACHE: dict[str, Optional[str]] = {}


def inchikey(smiles: str) -> Optional[str]:
    """InChIKey for `smiles`, or None if RDKit can't parse or convert it."""
    if smiles in _IKEY_CACHE:
        return _IKEY_CACHE[smiles]
    key: Optional[str] = None
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        try:
            key = inchi.MolToInchiKey(mol)
        except Exception:
            key = None
    _IKEY_CACHE[smiles] = key
    return key


def reaction_hash(product: str, reactants: Iterable[str]) -> Optional[str]:
    """PaRoutes-compatible reaction hash, or None if any component fails to
    convert. Reactant keys are sorted so hashing is independent of the order
    a record happens to list them in."""
    product_key = inchikey(product)
    if product_key is None:
        return None
    reactant_keys = []
    for r in reactants:
        key = inchikey(r)
        if key is None:
            return None
        reactant_keys.append(key)
    if not reactant_keys:
        return None
    return ".".join(sorted(reactant_keys)) + ">>" + product_key


def load_reference_hashes(path: str | Path) -> set[str]:
    """Read PaRoutes' ref_routes_reaction_hashes.txt into a set."""
    hashes: set[str] = set()
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                hashes.add(line)
    return hashes


def reference_product_keys(hashes: Iterable[str]) -> set[str]:
    """Just the product-side InChIKeys from a set of reaction hashes.

    Tagging a large corpus is dominated by InChI conversion, so the migration
    computes ONLY the product key first and consults this set before touching
    the reactants — the ~97% of records whose product isn't a reference-route
    product are then rejected after a single conversion instead of one per
    species. Cheap prefilter, exact same final answer, since a reaction hash
    can only match if its product key does.
    """
    keys: set[str] = set()
    for h in hashes:
        _, _, product_key = h.rpartition(">>")
        if product_key:
            keys.add(product_key)
    return keys
