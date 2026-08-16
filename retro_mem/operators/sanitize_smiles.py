"""
Fix common LLM SMILES mistakes.
LLMs frequently write chemical formulas or shorthand instead of valid SMILES.
This module attempts correction before RDKit verification.
"""
from __future__ import annotations
import re
from rdkit import Chem

_FORMULA_TO_SMILES = {
    "HO":    "O",
    "OH":    "O",
    "OH[-]": "[OH-]",  # bare formula glued to a bracket-only charge instead of
                        # one bracket atom — same mistake as smiles_validity_rules'
                        # rule 5, just for hydroxide specifically (seen in logs).
    "H2O":   "O",
    "H2":    "[H][H]",
    "CH4":   "C",
    "NH3":   "N",
    "HCl":   "Cl",
    "HBr":   "Br",
    "HI":    "I",
    "H2SO4": "OS(=O)(=O)O",
    "NaOH":  "[Na]O",
    "KOH":   "[K]O",
    "MeOH":  "CO",
    "EtOH":  "CCO",
}

_SHORTHAND_FRAGMENTS = {
    "CHO":   "C=O",
    "CH2OH": "CO",
    "CH3":   "C",
    "COOH":  "C(=O)O",
    "COCl":  "C(=O)Cl",
    "C(=O)OH": "C(=O)O",
    "NH2":   "N",
    "NO2":   "[N+](=O)[O-]",
    "SO3H":  "S(=O)(=O)O",
}


# Bare H not part of a real two-letter element (He, Hf, Hg, Ho, Hs — always
# require brackets anyway) and not already inside a [...] atom. Matches the
# formula-style hydrogen counts the policy glues onto an atom outside the
# brackets SMILES requires for explicit H: 'CH2', 'CHCl', a trailing 'c1H'.
_BARE_H_BRANCH_RE = re.compile(r"\(H\)")
_BARE_H_INLINE_RE = re.compile(r"(?<=[A-Za-z0-9\)\]])H(?![a-z])[0-9]?")
# Same mistake as _BARE_H_INLINE_RE but at the very START of the string (e.g.
# 'H[B-](F)(F)F' for what should be '[BH-](F)(F)F') — there's no preceding
# character for _BARE_H_INLINE_RE's lookbehind to match there, so a leading
# bare H silently passed through untouched and stayed a parse error.
_BARE_H_LEADING_RE = re.compile(r"^H(?![a-z])[0-9]?")


def _bracket_safe_sub(pattern: "re.Pattern", repl: str, smi: str) -> str:
    """Apply pattern.sub(repl, ...) only to the parts of `smi` OUTSIDE
    bracket atoms ([...]), so real bracket hydrogens ([C@@H], [nH], [H])
    are never touched."""
    out = []
    i = 0
    for m in re.finditer(r"\[[^\]]*\]", smi):
        out.append(pattern.sub(repl, smi[i:m.start()]))
        out.append(m.group())
        i = m.end()
    out.append(pattern.sub(repl, smi[i:]))
    return "".join(out)


def _fix_bare_hydrogens(smi: str) -> str:
    """Fix two recurring bare-hydrogen mistakes outside bracket atoms:
      - a lone '(H)' branch — an explicit hydrogen written without the
        brackets SMILES requires for it — becomes '([H])'.
      - an inline formula-style hydrogen count glued onto an atom ('CH2',
        'CHCl', a trailing ring-closure 'c1H') is stripped, since implicit
        valence already supplies those hydrogens: 'O=CH2' -> 'O=C'
        (formaldehyde), 'O=CHCl' -> 'O=CCl' (formyl chloride).
    Both only touch text outside [...] atoms. A leading bare H (string starts
    with 'H' immediately followed by another atom, e.g. 'H[B-](F)(F)F') is
    stripped the same way, before either bracket-safe pass runs.
    """
    smi = _BARE_H_LEADING_RE.sub("", smi)
    fixed = _bracket_safe_sub(_BARE_H_BRANCH_RE, "([H])", smi)
    fixed = _bracket_safe_sub(_BARE_H_INLINE_RE, "", fixed)
    return fixed


# 'Ph' (uppercase P, lowercase h) is never valid raw SMILES outside a bracket
# atom — 'h' isn't a legal follow-on character for organic-subset 'P' — so
# any bare occurrence is chemist's shorthand for a phenyl ring. Excludes
# 'Ph' immediately followed by a digit (e.g. 'Ph3P'): that's a *multiplier*
# ("three phenyl groups on the next atom"), a different rewrite (splitting
# into N branch groups) that a single substring swap would mangle.
_PH_RE = re.compile(r"Ph(?!\d)")


def _fix_ph_abbreviation(smi: str) -> str:
    """Replace bare 'Ph' with a self-contained benzene ring, using a
    ring-closure digit not already used anywhere else in the string.

    SMILES ring-closure digits pair by first-unmatched occurrence, not by
    nesting — reusing a digit that's already pending elsewhere in the string
    would silently bond the wrong atoms together. Picking an entirely
    unused digit sidesteps that regardless of where 'Ph' sits."""
    if "Ph" not in smi:
        return smi
    used = set(re.findall(r"\d", smi))
    free = next((d for d in "123456789" if d not in used), None)
    if free is None:
        return smi
    return _bracket_safe_sub(_PH_RE, f"c{free}ccccc{free}", smi)


def _bare_aromatic_n_positions(smi: str) -> list[int]:
    """Indices of lowercase aromatic 'n' characters in `smi` that are
    OUTSIDE any [...] bracket atom."""
    positions = []
    depth_open = False
    for i, ch in enumerate(smi):
        if ch == "[":
            depth_open = True
        elif ch == "]":
            depth_open = False
        elif ch == "n" and not depth_open:
            positions.append(i)
    return positions


def _fix_missing_ring_nh(smi: str) -> str:
    """A recurring kekulization failure: a five-membered aromatic ring
    nitrogen needs the explicit pyrrole-type H marker the policy forgot
    ('n1cncn1' should read '...[nH]...' on whichever ring nitrogen is the
    pyrrole-type one; RDKit can't infer that from bare lowercase 'n'
    alone). Try bracketing each bare aromatic 'n' as '[nH]' in turn and
    keep the first substitution that parses — bounded by ring size, and
    only attempted when the parse failure is actually a kekulization
    error (this is not a fix for other invalid-SMILES classes)."""
    if "kekulize" not in rdkit_parse_error(smi).lower():
        return smi
    for pos in _bare_aromatic_n_positions(smi):
        candidate = smi[:pos] + "[nH]" + smi[pos + 1:]
        if Chem.MolFromSmiles(candidate) is not None:
            return candidate
    return smi


def sanitize_smiles(smi: str) -> str:
    """Try to fix an invalid SMILES string. Returns the original if already valid."""
    smi = smi.strip()
    if not smi:
        return smi

    if Chem.MolFromSmiles(smi) is not None:
        return smi

    # Direct formula lookup
    if smi in _FORMULA_TO_SMILES:
        return _FORMULA_TO_SMILES[smi]

    # Bare/explicit-hydrogen mistakes — tried before the shorthand-fragment
    # table below because it's context-aware (bracket-safe) where that table
    # is a blind substring replace.
    fixed_h = _fix_bare_hydrogens(smi)
    if fixed_h != smi and Chem.MolFromSmiles(fixed_h) is not None:
        return fixed_h

    # 'Ph' phenyl shorthand embedded in an otherwise-real SMILES string.
    fixed_ph = _fix_ph_abbreviation(smi)
    if fixed_ph != smi and Chem.MolFromSmiles(fixed_ph) is not None:
        return fixed_ph

    # Missing pyrrole-type [nH] causing a kekulization failure.
    fixed_nh = _fix_missing_ring_nh(smi)
    if fixed_nh != smi and Chem.MolFromSmiles(fixed_nh) is not None:
        return fixed_nh

    # Try replacing shorthand fragments within larger SMILES
    fixed = smi
    for shorthand, replacement in _SHORTHAND_FRAGMENTS.items():
        if shorthand in fixed:
            candidate = fixed.replace(shorthand, replacement)
            if Chem.MolFromSmiles(candidate) is not None:
                return candidate

    # Try wrapping bare atoms that RDKit rejects
    if len(smi) <= 3 and smi.isalpha():
        bracketed = f"[{smi}]"
        if Chem.MolFromSmiles(bracketed) is not None:
            return bracketed

    return smi


def sanitize_reactants(reactants: list[str]) -> list[str]:
    """Sanitize a list of reactant SMILES."""
    return [sanitize_smiles(r) for r in reactants]


def strip_spectator_ion_fragments(smi: str) -> str:
    """Drop trivial single-heavy-atom ion fragments (a stray '.[Cl-]',
    '.[Na+]', ...) that got dot-glued onto an otherwise-real reactant.

    The model sometimes writes a byproduct counterion directly into a
    reactant string instead of the reagents list (e.g. 'Oc1ccc(Cl)cc1.[Cl-]'
    for what should just be 'Oc1ccc(Cl)cc1'). Left alone, that composite
    becomes its own permanent graph node — one no disconnection can ever
    fully explain, since nothing produces a free ion as a byproduct of a
    normal bond formation — and the search wastes its whole retry budget
    on an unwinnable "synthesize this stray ion" sub-goal.

    Only strips when the SMILES has BOTH a substantive fragment (>1 heavy
    atom) and a trivial one (<=1 heavy atom): a reactant that legitimately
    IS just an ion (e.g. bare 'Cl-' offered as a nucleophile) is untouched,
    and a multi-ion species with no substantive fragment at all (e.g. a
    genuine salt pairing) is untouched too.
    """
    if "." not in smi:
        return smi
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) < 2:
        return smi
    substantive = [f for f in frags if f.GetNumHeavyAtoms() > 1]
    trivial = [f for f in frags if f.GetNumHeavyAtoms() <= 1]
    if not substantive or not trivial:
        return smi
    return ".".join(Chem.MolToSmiles(f) for f in substantive)


def rdkit_parse_error(smi: str) -> str:
    """Best-effort capture of RDKit's own SMILES-parse/sanitization error text
    for `smi`, so the policy sees WHY a string failed (unclosed ring, bad
    valence, ...) instead of a generic hint. Empty string if `smi` actually
    parses or no error text was emitted."""
    import io
    import sys
    from rdkit import rdBase, RDLogger

    rdBase.LogToPythonStderr()
    RDLogger.EnableLog("rdApp.error")
    buf = io.StringIO()
    old_stderr = sys.stderr
    sys.stderr = buf
    try:
        Chem.MolFromSmiles(smi)
    finally:
        sys.stderr = old_stderr
        RDLogger.DisableLog("rdApp.error")
    return buf.getvalue().strip()


_PARSE_ERROR_HINTS = [
    ("kekulize", "this ring is not aromatic — rewrite it with explicit "
                 "single/double bonds and uppercase atoms instead of "
                 "lowercase aromatic notation"),
    ("unclosed ring", "a ring-closure digit was opened but never closed — "
                       "every ring-closure digit must appear exactly twice "
                       "in the string"),
    ("valence", "an atom's bond count exceeds its normal valence — recheck "
                "the bonds around that atom"),
    ("syntax error", "a bare, unbracketed atom symbol appears where it isn't "
                      "valid — hydrogens are implicit (inferred from valence) "
                      "or must be written inside brackets like [C@@H]; e.g. "
                      "formyl chloride is O=CCl (H implicit), not O=CHCl"),
]


def parse_error_hint(rdkit_error: str) -> str:
    """Map an rdkit_parse_error() message to a short, actionable correction
    instruction keyed on RDKit's own standard error vocabulary (kekulization,
    ring-closure, valence) — general across any molecule, not tied to a
    specific structure. Empty string if the error doesn't match a known class."""
    err_lower = rdkit_error.lower()
    for needle, hint in _PARSE_ERROR_HINTS:
        if needle in err_lower:
            return hint
    return ""


def stereo_insensitive_canon(smi: str) -> str:
    """Canonical SMILES with all stereo descriptors stripped — used to detect
    a reactant-set re-proposal that differs from a prior failure only in E/Z
    or chiral-center notation (a rendering jitter, not a new disconnection
    idea). Falls back to the stripped raw string if `smi` doesn't parse."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi.strip()
    return Chem.MolToSmiles(mol, isomericSmiles=False)
