"""
LLM-as-post-hoc-corrector for invalid SMILES (EMNLP 2025, "How to Make Large
Language Models Generate 100% Valid Molecules?", Tao et al. — Algorithm 1).

Given a SMILES string RDKit rejects, prompts the model for a corrected
string, verifies it with RDKit, and repeats up to a small bounded number of
rounds, feeding the FRESH parse error back each round. Scoped narrowly to
genuine syntax failures that survive sanitize_smiles() (operators/
sanitize_smiles.py) — that function already fixes a fixed table of known
shorthand mistakes (bare hydrogens, 'Ph', missing [nH], ...); this is for
everything else, e.g. ring-closure bookkeeping errors nobody enumerated a
pattern for. It is NOT used for chemistry-plausibility rejections
(incomplete coverage, atom imbalance, no corpus precedent, ...), where
"a different string" isn't obviously "a more correct one" — only for
proposals RDKit can't even parse.
"""
from __future__ import annotations
import json
import re
from typing import Callable, Optional

from ..operators.sanitize_smiles import rdkit_parse_error, parse_error_hint
from ..tree.node import canonicalize

SYSTEM_PROMPT = (
    "You are an expert cheminformatics assistant. You will be given an "
    "invalid SMILES string, produced as part of a retrosynthesis proposal, "
    "along with the specific error RDKit reported for it. Your job is to "
    "output a corrected, valid SMILES string representing the SAME intended "
    "molecule — fix only the syntax problem, do not change the underlying "
    "structure or substituents unless required to make it parseable. "
    'Respond with ONLY a JSON object of the form {"smiles": "<corrected SMILES>"}, '
    "no other text."
)


def _build_prompt(invalid_smiles: str, error: str, hint: str, context: str) -> str:
    parts = [
        f"Invalid SMILES: {invalid_smiles}",
        f"RDKit error: {error}" if error else "",
        f"Hint: {hint}" if hint else "",
        f"Context: {context}" if context else "",
    ]
    return "\n".join(p for p in parts if p)


def _extract_smiles(raw: str) -> Optional[str]:
    raw_clean = re.sub(r"```json|```", "", raw).strip()
    match = re.search(r"\{.*\}", raw_clean, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    smi = data.get("smiles")
    return smi.strip() if isinstance(smi, str) else None


def correct_invalid_smiles(
    invalid_smiles: str,
    call_llm: Callable[[str, str], str],
    context: str = "",
    max_rounds: int = 2,
) -> Optional[str]:
    """Bounded correct-then-verify loop.

    call_llm(system_prompt, user_prompt) -> raw completion text; injected
    rather than hardcoded to a specific client so this stays testable
    without a live API call and reusable across backends.

    Returns a valid, canonical SMILES string believed to represent the same
    molecule, or None if max_rounds is exhausted (or the model stalls)
    without producing one.
    """
    current = invalid_smiles
    for _ in range(max_rounds):
        error = rdkit_parse_error(current)
        hint = parse_error_hint(error) if error else ""
        prompt = _build_prompt(current, error, hint, context)
        try:
            raw = call_llm(SYSTEM_PROMPT, prompt)
        except Exception:
            return None
        candidate = _extract_smiles(raw)
        if not candidate:
            return None
        canon = canonicalize(candidate)
        if canon is not None:
            return canon
        if candidate == current:
            return None  # model reproduced the same broken string — no progress
        current = candidate
    return None
