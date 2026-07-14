"""
Ingest RetroRules 2026 TEM (Template Extraction Method) reaction templates.

RetroRules provides reaction rules as SMARTS patterns with associated metadata.
Expected TSV/CSV columns:
  Required: rule_id, reaction_smarts  (product>>reactants format)
  Optional: diameter, score, substrate_smiles, product_smiles,
            ec_number, reaction_class, source_rxn_id

For retrieval, we embed the product-side SMARTS (or explicit product_smiles
if available) using Morgan fingerprints. The full template SMARTS is stored
so the LLM can apply it during retrosynthetic planning.

Usage:
    from retro_mem.ingest.retrorules_ingest import iter_retrorules_records
    for rec in iter_retrorules_records("path/to/retrorules.tsv"):
        store.ingest([rec])
"""
from __future__ import annotations
import csv
import gzip
import io
import json
from pathlib import Path
from typing import Iterator

from rdkit import Chem

from ..memory.tier1 import ReactionRecord


def _extract_product_smiles(reaction_smarts: str) -> str:
    """Extract product-side from reaction SMARTS (product>>reactants).
    Returns SMILES if convertible, else the raw SMARTS string."""
    parts = reaction_smarts.split(">>")
    if not parts:
        return ""
    product_part = parts[0].strip()
    mol = Chem.MolFromSmiles(product_part)
    if mol:
        return Chem.MolToSmiles(mol)
    mol = Chem.MolFromSmarts(product_part)
    if mol:
        try:
            return Chem.MolToSmiles(mol)
        except Exception:
            return product_part
    return product_part


def _extract_reactants(reaction_smarts: str) -> list[str]:
    parts = reaction_smarts.split(">>")
    if len(parts) < 2:
        return []
    return [s.strip() for s in parts[1].split(".") if s.strip()]


def _open_maybe_gzipped(path: Path):
    """Open a file, transparently decompressing if gzipped."""
    raw = path.read_bytes()[:2]
    if raw == b'\x1f\x8b':
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", newline="")
    return open(path, newline="", encoding="utf-8")


def _iter_tsv(path: Path) -> Iterator[ReactionRecord]:
    with _open_maybe_gzipped(path) as f:
        dialect = csv.Sniffer().sniff(f.read(4096))
        f.seek(0)
        reader = csv.DictReader(f, dialect=dialect)

        for row in reader:
            rxn_smarts = (row.get("TEMPLATE", "")
                          or row.get("reaction_smarts", "")
                          or row.get("smarts", "")
                          or row.get("rule_smarts", "")).strip()

            if not rxn_smarts:
                continue

            prod_smi = (row.get("product_smiles", "")
                        or row.get("substrate_smiles", "")).strip()
            if not prod_smi:
                prod_smi = _extract_product_smiles(rxn_smarts)

            if not prod_smi:
                continue

            reactant_strs = _extract_reactants(rxn_smarts)

            diameter = row.get("RADIUS_MIN", "") or row.get("diameter", "")
            score = row.get("SCORE", "") or row.get("score", "")

            meta = {}
            for key in ("TEMPLATE_ID", "rule_id", "REACTIONS", "ECS",
                        "ec_number", "source_rxn_id", "DATASETS"):
                val = row.get(key, "").strip() if row.get(key) else ""
                if val:
                    meta[key.lower()] = val

            yield ReactionRecord(
                product_smiles=prod_smi,
                reactant_smiles=reactant_strs,
                source="retrorules",
                reaction_smiles="",
                template_smarts=rxn_smarts,
                reaction_class=row.get("reaction_class", "").strip() if row.get("reaction_class") else "",
                conditions="",
                yield_pct=-1.0,
                metadata={
                    **meta,
                    "diameter": diameter,
                    "score": score,
                },
            )


def _iter_json(path: Path) -> Iterator[ReactionRecord]:
    with open(path, encoding="utf-8") as f:
        if path.suffix == ".jsonl":
            records = [json.loads(line) for line in f if line.strip()]
        else:
            data = json.loads(f.read())
            records = data if isinstance(data, list) else data.get("rules", [data])

    for rec in records:
        rxn_smarts = (rec.get("reaction_smarts", "")
                      or rec.get("smarts", "")).strip()
        if not rxn_smarts:
            continue

        prod_smi = rec.get("product_smiles", "").strip()
        if not prod_smi:
            prod_smi = _extract_product_smiles(rxn_smarts)
        if not prod_smi:
            continue

        reactant_strs = rec.get("reactant_smiles", [])
        if not reactant_strs:
            reactant_strs = _extract_reactants(rxn_smarts)

        yield ReactionRecord(
            product_smiles=prod_smi,
            reactant_smiles=reactant_strs,
            source="retrorules",
            template_smarts=rxn_smarts,
            reaction_class=rec.get("reaction_class", ""),
            metadata={
                "rule_id": rec.get("rule_id", ""),
                "diameter": str(rec.get("diameter", "")),
                "score": str(rec.get("score", "")),
            },
        )


def iter_retrorules_records(data_path: str) -> Iterator[ReactionRecord]:
    """Iterate over RetroRules template records."""
    p = Path(data_path)

    if p.is_file():
        files = [p]
    elif p.is_dir():
        files = sorted(
            list(p.glob("*.tsv")) + list(p.glob("*.csv"))
            + list(p.glob("*.json")) + list(p.glob("*.jsonl"))
        )
    else:
        raise FileNotFoundError(f"RetroRules data path not found: {data_path}")

    for f in files:
        if f.suffix in (".tsv", ".csv"):
            yield from _iter_tsv(f)
        elif f.suffix in (".json", ".jsonl"):
            yield from _iter_json(f)
