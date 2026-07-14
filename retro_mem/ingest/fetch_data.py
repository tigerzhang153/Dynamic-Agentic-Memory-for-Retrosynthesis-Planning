"""
Download Tier 1 data sources and build the knowledge store.

Sources:
  ORD        — Open Reaction Database (subset from HuggingFace)
  USPTO      — Reaction SMILES dataset from Figshare (733K reactions)
  RetroRules — v3.0 templates from retrorules.org (MetaNetX + Rhea + USPTO)

Usage:
    python -m retro_mem.ingest.fetch_data                # download all
    python -m retro_mem.ingest.fetch_data --only uspto    # single source
    python -m retro_mem.ingest.fetch_data --skip ord      # skip one
    python -m retro_mem.ingest.fetch_data --build         # download + build store
"""
from __future__ import annotations
import argparse
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import requests

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"

# ── ORD ─────────────────────────────────────────────────────────────
# HuggingFace dataset API — download a subset of .pb.gz files
ORD_HF_API = "https://huggingface.co/api/datasets/open-reaction-database/ord-data/tree/main/data"
ORD_HF_RAW = "https://huggingface.co/datasets/open-reaction-database/ord-data/resolve/main"
ORD_MAX_FILES = 20  # keep the download manageable


def fetch_ord(out_dir: Path, max_files: int = ORD_MAX_FILES) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[ord] Listing files on HuggingFace ...")
    try:
        resp = requests.get(ORD_HF_API, timeout=30)
        resp.raise_for_status()
        tree = resp.json()
    except Exception as e:
        print(f"[ord] Could not list HuggingFace tree: {e}")
        print("[ord] Falling back: please manually place .pb.gz or .json files in:")
        print(f"      {out_dir}")
        return out_dir

    # tree entries are subdirectories — pick first few
    subdirs = [item["path"] for item in tree if item.get("type") == "directory"]
    if not subdirs:
        print("[ord] No subdirectories found in ORD HuggingFace tree")
        return out_dir

    downloaded = 0
    for subdir in subdirs:
        if downloaded >= max_files:
            break
        sub_resp = requests.get(
            f"https://huggingface.co/api/datasets/open-reaction-database/ord-data/tree/main/{subdir}",
            timeout=30,
        )
        if sub_resp.status_code != 200:
            continue
        for item in sub_resp.json():
            if downloaded >= max_files:
                break
            if not item["path"].endswith(".pb.gz"):
                continue
            fname = item["path"].split("/")[-1]
            dest = out_dir / fname
            if dest.exists():
                print(f"[ord] {fname} already exists, skipping")
                downloaded += 1
                continue
            url = f"{ORD_HF_RAW}/{item['path']}"
            print(f"[ord] Downloading {fname} ...")
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            dest.write_bytes(r.content)
            downloaded += 1

    print(f"[ord] Downloaded {downloaded} files to {out_dir}")
    if downloaded > 0:
        print("[ord] NOTE: parsing .pb.gz requires ord-schema:")
        print("      pip install ord-schema")
    return out_dir


# ── USPTO ───────────────────────────────────────────────────────────
# Figshare article 22491730 — 733K reaction SMILES (RDKit-validated)
USPTO_FIGSHARE_API = "https://api.figshare.com/v2/articles/22491730"


def fetch_uspto(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = list(out_dir.glob("*.txt")) + list(out_dir.glob("*.rsmi")) + \
               list(out_dir.glob("*.csv")) + list(out_dir.glob("*.jsonl"))
    if existing:
        print(f"[uspto] Data already exists in {out_dir} ({len(existing)} files), skipping download")
        return out_dir

    # Resolve actual file URLs via Figshare API
    print("[uspto] Querying Figshare API for download URLs ...")
    try:
        meta = requests.get(USPTO_FIGSHARE_API, timeout=30).json()
        files = meta.get("files", [])
    except Exception as e:
        print(f"[uspto] API query failed: {e}")
        print(f"[uspto] Please manually download from Figshare article 22491730 to {out_dir}")
        return out_dir

    if not files:
        print("[uspto] No files found in Figshare article")
        return out_dir

    for finfo in files:
        fname = finfo["name"]
        url = finfo["download_url"]
        size_mb = finfo.get("size", 0) / 1e6
        dest = out_dir / fname

        print(f"[uspto] Downloading {fname} ({size_mb:.1f} MB) ...")
        try:
            resp = requests.get(url, timeout=600)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            print(f"[uspto] Saved to {dest}")
        except Exception as e:
            print(f"[uspto] Download failed for {fname}: {e}")

    # Convert .txt/.rsmi files (one reaction SMILES per line) to JSONL
    for smi_file in list(out_dir.glob("*.txt")) + list(out_dir.glob("*.rsmi")):
        _convert_rsmi_to_jsonl(smi_file)

    return out_dir


def _convert_rsmi_to_jsonl(rsmi_path: Path) -> None:
    """Convert reaction SMILES file (one rxn per line) to JSONL."""
    jsonl_path = rsmi_path.with_suffix(".jsonl")
    if jsonl_path.exists():
        return

    print(f"[uspto] Converting {rsmi_path.name} → {jsonl_path.name} ...")
    count = 0
    with open(rsmi_path) as fin, open(jsonl_path, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # Handle both "rxn_smiles" and "rxn_smiles\tother_cols" formats
            rxn = line.split("\t")[0].split(",")[0].strip()
            if ">>" not in rxn:
                continue
            fout.write(json.dumps({"reaction_smiles": rxn}) + "\n")
            count += 1

    print(f"[uspto] Wrote {count} reactions to {jsonl_path.name}")


# ── RetroRules ──────────────────────────────────────────────────────
# v3.0.0 (2026 release) — three dataset bundles
RETRORULES_BASE = "https://retrorules.org/dl/v3.0"
RETRORULES_DATASETS = ["metanetx", "rhea", "uspto"]


def fetch_retrorules(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    for dataset in RETRORULES_DATASETS:
        dest = out_dir / f"retrorules_{dataset}.tsv"
        if dest.exists():
            print(f"[retrorules] {dest.name} already exists, skipping")
            continue

        url = f"{RETRORULES_BASE}/{dataset}/templates?format=tsv"
        print(f"[retrorules] Downloading {dataset} templates ...")
        try:
            resp = requests.get(url, timeout=300)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            lines = resp.content.count(b"\n")
            print(f"[retrorules] {dest.name}: {lines} lines")
        except Exception as e:
            print(f"[retrorules] Failed to download {dataset}: {e}")
            print(f"[retrorules] Try manually: curl -o {dest} '{url}'")

    return out_dir


# ── Main ────────────────────────────────────────────────────────────
def fetch_all(skip: set[str] | None = None, only: str | None = None) -> dict[str, Path]:
    sources = {"ord", "uspto", "retrorules"}
    if only:
        sources = {only}
    if skip:
        sources -= skip

    paths = {}

    if "ord" in sources:
        paths["ord"] = fetch_ord(DATA_DIR / "ord")

    if "uspto" in sources:
        paths["uspto"] = fetch_uspto(DATA_DIR / "uspto")

    if "retrorules" in sources:
        paths["retrorules"] = fetch_retrorules(DATA_DIR / "retrorules")

    return paths


def main():
    parser = argparse.ArgumentParser(description="Fetch Tier 1 data sources")
    parser.add_argument("--only", choices=["ord", "uspto", "retrorules"],
                        help="Download only this source")
    parser.add_argument("--skip", nargs="+", choices=["ord", "uspto", "retrorules"],
                        help="Skip these sources")
    parser.add_argument("--build", action="store_true",
                        help="Also build the Tier 1 store after downloading")
    args = parser.parse_args()

    paths = fetch_all(
        skip=set(args.skip) if args.skip else None,
        only=args.only,
    )

    print(f"\n[done] Data directories:")
    for name, path in paths.items():
        n_files = len(list(path.iterdir())) if path.exists() else 0
        print(f"  {name}: {path} ({n_files} files)")

    if args.build and paths:
        print("\n[build] Building Tier 1 knowledge store ...")
        from .build_tier1 import build
        build(
            ord_path=str(paths["ord"]) if "ord" in paths else None,
            uspto_path=str(paths["uspto"]) if "uspto" in paths else None,
            retrorules_path=str(paths["retrorules"]) if "retrorules" in paths else None,
            output_dir=str(DATA_DIR / "tier1_store"),
        )


if __name__ == "__main__":
    main()
