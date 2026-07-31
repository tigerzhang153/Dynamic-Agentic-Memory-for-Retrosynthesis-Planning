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
from ..operators.verify import verify_step


def _clean_atom_mapped_smiles(mol: Chem.Mol) -> str:
    """Canonical SMILES with atom-map numbers stripped.

    RetroRules SMARTS carry atom-map tags ('[C;H1:1]'); MolToSmiles on a mol
    parsed straight from that SMARTS preserves them, so without this an
    ingested exemplar reads as 'Cl[C:1](=[O:2])[c:3]1...' instead of
    'O=C(Cl)c1ccccc1' — noise the LLM would see verbatim if this record
    surfaces as a RAG literature-precedent example.
    """
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


def _extract_product_smiles(reaction_smarts: str) -> str:
    """Extract product-side from reaction SMARTS (product>>reactants).
    Returns clean SMILES if convertible, else the raw SMARTS string."""
    parts = reaction_smarts.split(">>")
    if not parts:
        return ""
    product_part = parts[0].strip()
    mol = Chem.MolFromSmiles(product_part)
    if mol:
        return _clean_atom_mapped_smiles(mol)
    mol = Chem.MolFromSmarts(product_part)
    if mol:
        try:
            return _clean_atom_mapped_smiles(mol)
        except Exception:
            return product_part
    return product_part


def _extract_reactants(reaction_smarts: str) -> list[str]:
    """Reactant-side fragments, each individually cleaned to atom-map-free
    canonical SMILES when parseable (see _clean_atom_mapped_smiles) — a
    plain split().strip() on the raw SMARTS (the prior behavior) left every
    reactant carrying its atom-map tags, same issue as the product side."""
    parts = reaction_smarts.split(">>")
    if len(parts) < 2:
        return []
    raw = [s.strip() for s in parts[1].split(".") if s.strip()]
    cleaned = []
    for s in raw:
        mol = Chem.MolFromSmiles(s) or Chem.MolFromSmarts(s)
        if mol is not None:
            try:
                cleaned.append(_clean_atom_mapped_smiles(mol))
                continue
            except Exception:
                pass
        cleaned.append(s)
    return cleaned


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

            prod_mol = Chem.MolFromSmiles(prod_smi)
            if prod_mol is None:
                # Radius-limited RetroRules templates often reduce to a
                # partial/unbalanced SMARTS fragment (local reaction-center
                # environment only, not a complete molecule) that neither
                # _extract_product_smiles's SMILES nor SMARTS parse could
                # resolve, leaving prod_smi as the raw broken fragment text.
                # Skip rather than storing that as if it were a real product
                # — tier1's _mol_from_any has an aggressive regex-based
                # SMARTS-to-SMILES fallback that could coerce it into
                # *something* embeddable, surfacing a bogus "precedent" to
                # the LLM later.
                continue

            reactant_strs = _extract_reactants(rxn_smarts)
            react_mols = [Chem.MolFromSmiles(r) for r in reactant_strs]
            if not reactant_strs or any(m is None for m in react_mols):
                # Same reasoning as the product check above, applied to
                # every reactant fragment — a RAG exemplar is only useful if
                # BOTH sides are real molecules, since they're rendered
                # together ("product >> reactant.reactant") as one example.
                continue

            # Radius truncation can leave the two sides of a template at
            # very different levels of detail — e.g. the product reduces to
            # a tiny generic leaving-group motif while a reactant is still a
            # full, untouched, unrelated-looking real molecule (observed in
            # practice: a small boron byproduct "product" paired with a
            # ~30-atom substrate "reactant" that shares no structure with
            # it at all). An atom-count floor alone doesn't catch this —
            # the oversized reactant clears it trivially. What actually
            # matters is whether the reactants structurally reconstruct the
            # product, which is exactly what verify_step()'s MCS-based
            # coverage tiers already check for real proposals. Reuse it
            # here (knowledge=None skips the corpus gate, which needs the
            # store we're still building) as an ingestion-time quality
            # filter, so only structurally coherent pairs become a RAG
            # exemplar or a corpus_check ground truth.
            ok, _, _ = verify_step(prod_smi, reactant_strs, knowledge=None)
            if not ok:
                continue

            # Both sides are already confirmed real, parseable, atom-
            # balanced molecules by the guards above, so this is safe to
            # hand to corpus_check() as ground truth for its exact-match and
            # reaction-fingerprint comparison (previously always "", which
            # made corpus_check silently skip every RetroRules record).
            rxn_smiles = f"{'.'.join(reactant_strs)}>>{prod_smi}"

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
                reaction_smiles=rxn_smiles,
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
