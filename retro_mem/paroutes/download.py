"""
One-time download of the PaRoutes n1/n5 evaluation files (targets, stock,
reference routes) from their Zenodo record. Deliberately narrow: only the
6 files retro_mem.paroutes actually uses are fetched — the large
template-library/keras-model files in the same Zenodo record are for
training one-step models and are skipped here.

Run standalone: python -m retro_mem.paroutes.download
"""
from __future__ import annotations
import urllib.request
from pathlib import Path

ZENODO_RECORD = "7341155"
BASE_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files"

FILES = [
    "targets_n1.txt", "stock_n1.txt", "ref_routes_n1.json",
    "targets_n5.txt", "stock_n5.txt", "ref_routes_n5.json",
    # Leakage control, NOT a training artifact despite sitting alongside them
    # in the same Zenodo record: one InChIKey reaction hash per reaction
    # belonging to an n1 or n5 reference route (56,657 lines, ~4 MB), published
    # so a knowledge corpus can be stripped of the benchmark's own answers
    # before it is evaluated against them. Consumed by
    # retro_mem/ingest/tag_ref_routes.py — see retro_mem/operators/reaction_hash.py
    # for the scheme and the measured contamination this addresses.
    "ref_routes_reaction_hashes.txt",
]

DEST_DIR = Path("data/paroutes")


def download_file(filename: str, dest_dir: Path = DEST_DIR) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[paroutes] {filename} already present, skipping")
        return dest
    url = f"{BASE_URL}/{filename}/content"
    print(f"[paroutes] downloading {filename} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)
    print(f"[paroutes] wrote {dest} ({dest.stat().st_size:,} bytes)")
    return dest


def main() -> None:
    for filename in FILES:
        download_file(filename)


if __name__ == "__main__":
    main()
