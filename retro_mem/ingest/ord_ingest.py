"""
Ingest reactions from the Open Reaction Database (ORD).

Supports two input formats:
  1. Protocol-buffer .pb.gz files (requires `ord-schema` package)
  2. Pre-exported JSON / JSONL where each record has at minimum:
       {"reaction_smiles": "reactant1.reactant2>>product"}
     or explicit product/reactant fields.

Usage:
    from retro_mem.ingest.ord_ingest import iter_ord_records
    for rec in iter_ord_records("path/to/ord_data/"):
        store.ingest([rec])
"""
from __future__ import annotations
import gzip
import json
import re
from pathlib import Path
from typing import Iterator

from ..memory.tier1 import ReactionRecord


def _parse_reaction_smiles(rxn: str) -> tuple[list[str], list[str]]:
    """Split 'reactant1.reactant2>>product1.product2' into (reactants, products)."""
    parts = rxn.split(">>")
    if len(parts) != 2:
        return [], []
    reactants = [s.strip() for s in parts[0].split(".") if s.strip()]
    products = [s.strip() for s in parts[1].split(".") if s.strip()]
    return reactants, products


def _iter_pb(path: Path) -> Iterator[ReactionRecord]:
    """Parse ORD protobuf files. Requires ord-schema."""
    try:
        from ord_schema.proto import reaction_pb2
    except ImportError:
        raise ImportError(
            "ord-schema is required for .pb/.pb.gz files. "
            "Install with: pip install ord-schema"
        )

    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)

    dataset = reaction_pb2.Dataset()
    dataset.ParseFromString(data)

    for rxn in dataset.reactions:
        products = []
        for outcome in rxn.outcomes:
            for prod in outcome.products:
                for ident in prod.identifiers:
                    if ident.type == ident.SMILES:
                        products.append(ident.value)

        reactants = []
        for inp_key, inp in rxn.inputs.items():
            for component in inp.components:
                for ident in component.identifiers:
                    if ident.type == ident.SMILES:
                        reactants.append(ident.value)

        rxn_smiles = ""
        for ident in rxn.identifiers:
            if ident.type == ident.REACTION_SMILES:
                rxn_smiles = ident.value
                break

        yield_pct = -1.0
        for outcome in rxn.outcomes:
            for prod in outcome.products:
                for meas in prod.measurements:
                    if meas.type == meas.YIELD and meas.percentage.value > 0:
                        yield_pct = meas.percentage.value

        conditions_parts = []
        if rxn.conditions.temperature.setpoint.value:
            conditions_parts.append(
                f"T={rxn.conditions.temperature.setpoint.value}"
                f"{rxn.conditions.temperature.setpoint.units}"
            )

        for product in products:
            if not product or not reactants:
                continue
            yield ReactionRecord(
                product_smiles=product,
                reactant_smiles=reactants,
                source="ord",
                reaction_smiles=rxn_smiles,
                conditions="; ".join(conditions_parts),
                yield_pct=yield_pct,
                metadata={"reaction_id": rxn.reaction_id},
            )


def _iter_json(path: Path) -> Iterator[ReactionRecord]:
    """Parse JSON or JSONL files with reaction records."""
    text = path.read_text()

    if path.suffix == ".jsonl":
        records = [json.loads(line) for line in text.strip().splitlines() if line.strip()]
    else:
        data = json.loads(text)
        records = data if isinstance(data, list) else data.get("reactions", [data])

    for rec in records:
        if "reaction_smiles" in rec:
            reactants, products = _parse_reaction_smiles(rec["reaction_smiles"])
            for prod in products:
                yield ReactionRecord(
                    product_smiles=prod,
                    reactant_smiles=reactants,
                    source="ord",
                    reaction_smiles=rec["reaction_smiles"],
                    reaction_class=rec.get("reaction_class", ""),
                    conditions=rec.get("conditions", ""),
                    yield_pct=float(rec.get("yield", -1)),
                    metadata={k: v for k, v in rec.items()
                              if k not in {"reaction_smiles", "reaction_class",
                                           "conditions", "yield"}},
                )
        elif "product" in rec or "product_smiles" in rec:
            prod = rec.get("product_smiles") or rec.get("product", "")
            reacts = rec.get("reactant_smiles") or rec.get("reactants", [])
            if isinstance(reacts, str):
                reacts = [r.strip() for r in reacts.split(".")]
            yield ReactionRecord(
                product_smiles=prod,
                reactant_smiles=reacts,
                source="ord",
                reaction_smiles=rec.get("reaction_smiles", ""),
                reaction_class=rec.get("reaction_class", ""),
                conditions=rec.get("conditions", ""),
                yield_pct=float(rec.get("yield", -1)),
            )


def iter_ord_records(data_path: str) -> Iterator[ReactionRecord]:
    """Iterate over ORD reaction records from a file or directory."""
    p = Path(data_path)

    if p.is_file():
        files = [p]
    elif p.is_dir():
        files = sorted(
            list(p.glob("*.pb.gz")) + list(p.glob("*.pb"))
            + list(p.glob("*.json")) + list(p.glob("*.jsonl"))
        )
    else:
        raise FileNotFoundError(f"ORD data path not found: {data_path}")

    for f in files:
        if f.suffix in (".pb",) or f.name.endswith(".pb.gz"):
            yield from _iter_pb(f)
        elif f.suffix in (".json", ".jsonl"):
            yield from _iter_json(f)
