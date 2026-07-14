"""
Ingest USPTO LLM-enriched reactions.

Expects CSV or JSONL files where each record has:
  Required: reaction_smiles  OR  (product_smiles + reactant_smiles)
  Optional: reaction_class, mechanism, conditions, yield, confidence,
            llm_summary (free-text LLM enrichment)

The LLM-enriched fields are stored as metadata and surfaced during retrieval
so the planning agent can leverage mechanistic reasoning from the enrichment.

Usage:
    from retro_mem.ingest.uspto_ingest import iter_uspto_records
    for rec in iter_uspto_records("path/to/uspto_enriched.csv"):
        store.ingest([rec])
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
from typing import Iterator

from ..memory.tier1 import ReactionRecord


def _parse_reaction_smiles(rxn: str) -> tuple[list[str], list[str]]:
    parts = rxn.split(">>")
    if len(parts) != 2:
        return [], []
    reactants = [s.strip() for s in parts[0].split(".") if s.strip()]
    products = [s.strip() for s in parts[1].split(".") if s.strip()]
    return reactants, products


def _iter_csv(path: Path) -> Iterator[ReactionRecord]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rxn_smi = row.get("reaction_smiles", "").strip()
            prod = row.get("product_smiles", "").strip()
            reacts_raw = row.get("reactant_smiles", "").strip()

            if rxn_smi and not prod:
                reactants, products = _parse_reaction_smiles(rxn_smi)
                if not products:
                    continue
                prod = products[0]
            elif prod and reacts_raw:
                reactants = [r.strip() for r in reacts_raw.split(".") if r.strip()]
            else:
                continue

            if not prod or not reactants:
                continue

            meta = {}
            for key in ("mechanism", "llm_summary", "confidence",
                        "patent_id", "reaction_id", "named_reaction"):
                val = row.get(key, "").strip()
                if val:
                    meta[key] = val

            yield ReactionRecord(
                product_smiles=prod,
                reactant_smiles=reactants,
                source="uspto",
                reaction_smiles=rxn_smi or f"{'.'.join(reactants)}>>{prod}",
                reaction_class=row.get("reaction_class", "").strip(),
                conditions=row.get("conditions", "").strip(),
                yield_pct=float(row["yield"]) if row.get("yield") else -1.0,
                metadata=meta,
            )


def _iter_jsonl(path: Path) -> Iterator[ReactionRecord]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)

            rxn_smi = rec.get("reaction_smiles", "")
            prod = rec.get("product_smiles", "")
            reacts = rec.get("reactant_smiles", [])

            if rxn_smi and not prod:
                reactants, products = _parse_reaction_smiles(rxn_smi)
                if not products:
                    continue
                prod = products[0]
            elif prod:
                if isinstance(reacts, str):
                    reactants = [r.strip() for r in reacts.split(".") if r.strip()]
                else:
                    reactants = reacts
            else:
                continue

            if not prod or not reactants:
                continue

            meta = {k: v for k, v in rec.items()
                    if k not in {"reaction_smiles", "product_smiles",
                                 "reactant_smiles", "reaction_class",
                                 "conditions", "yield"}}

            yield ReactionRecord(
                product_smiles=prod,
                reactant_smiles=reactants,
                source="uspto",
                reaction_smiles=rxn_smi or f"{'.'.join(reactants)}>>{prod}",
                reaction_class=rec.get("reaction_class", ""),
                conditions=rec.get("conditions", ""),
                yield_pct=float(rec.get("yield", -1)),
                metadata=meta,
            )


def _iter_rsmi(path: Path) -> Iterator[ReactionRecord]:
    """Parse .rsmi files — one reaction SMILES per line."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rxn = line.split("\t")[0].split(",")[0].strip()
            if ">>" not in rxn:
                continue
            reactants, products = _parse_reaction_smiles(rxn)
            if not products or not reactants:
                continue
            yield ReactionRecord(
                product_smiles=products[0],
                reactant_smiles=reactants,
                source="uspto",
                reaction_smiles=rxn,
            )


def iter_uspto_records(data_path: str) -> Iterator[ReactionRecord]:
    """Iterate over USPTO LLM-enriched reaction records."""
    p = Path(data_path)

    if p.is_file():
        files = [p]
    elif p.is_dir():
        files = sorted(
            list(p.glob("*.csv")) + list(p.glob("*.tsv"))
            + list(p.glob("*.json")) + list(p.glob("*.jsonl"))
            + list(p.glob("*.rsmi"))
        )
    else:
        raise FileNotFoundError(f"USPTO data path not found: {data_path}")

    for f in files:
        if f.suffix in (".csv", ".tsv"):
            yield from _iter_csv(f)
        elif f.suffix in (".json", ".jsonl"):
            yield from _iter_jsonl(f)
        elif f.suffix == ".rsmi":
            yield from _iter_rsmi(f)
