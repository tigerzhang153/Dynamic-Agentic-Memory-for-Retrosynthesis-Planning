"""
Bond-indexed disconnection: the policy names the bond, RDKit builds the
reactants.

WHY THIS EXISTS. Asking a language model to re-emit a 28-atom fused
heteroaromatic scaffold by hand is the wrong task shape, and it is where
most proposals die. Measured over PaRoutes n1 targets 0-2, 73% of all
rejections trace to one mechanism — the model transcribing the UNTOUCHED
part of the molecule incorrectly:

    Fc1nc(Br)-c2c[nH]c3ncc(F)cc23     ring 1 opened, never closed
    Fc1cnc2[nH]ncc2Br                 ring 1 opened, never closed
    Fc1nc(Br)c2[nH]c3ncc(F)cc23n1     carbon given 6 bonds
    FC1=C(F)NC=C(...)C=N1             aromatic ring retyped as a tautomer

A mis-transcription that still parses is logged as `incomplete_coverage`
(the gaps are bare aromatic fragments — `cn`, `c`, `ncc(F)cn` — never whole
missing reagents); one that doesn't parse is logged as `invalid_smiles`.
Two categories, one cause. And it is all POST-instruction: coverage_rule()
STEP 3 already says "COPY that substring verbatim, character for
character", and SMILES rules 2 and 6 already cover ring-closure digits.
Prompting has plateaued against it.

So stop asking. The model says WHICH BOND to break and what to put on each
end; this module does the surgery with RDKit. The scaffold is then copied by
the toolchain rather than retyped by the model, and that entire failure
class cannot occur by construction — no ring-digit bookkeeping, no tautomer
drift, no coverage gap from transcription.

Not a replacement for free-form SMILES proposals, an addition. A pure
functional-group interconversion (nitro -> amine) breaks no skeletal bond at
all, and neither does a ring-forming step in the retro direction, so the
free-form path stays as the escape hatch. See prompts.disconnection_format().
"""
from __future__ import annotations

from typing import Iterable, Optional

from rdkit import Chem

# Cap strings are limited to small, unambiguous fragments. A cap is written
# as SMILES whose FIRST atom is the attachment point, so "O" is a hydroxyl,
# "Cl" a chloride, "OC" a methoxy, "N" an amine.
_MAX_CAP_HEAVY_ATOMS = 12


class DisconnectionError(ValueError):
    """Raised when a bond-indexed disconnection cannot be carried out —
    unknown atom index, no such bond, or a cap that won't parse. Carries a
    message written to be handed straight back to the policy as a rejection
    reason, since that is where it ends up."""


def atom_mapped_smiles(smiles: str) -> Optional[str]:
    """The molecule with 1-based atom map numbers, for showing the policy
    which index names which atom.

    1-based because RDKit treats map number 0 as "no map" and would drop it
    from the output, silently leaving one atom unlabelled. Callers convert
    back with the same offset — see _atom_index.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    return Chem.MolToSmiles(mol)


def _atom_index(mol: Chem.Mol, label: int) -> int:
    """Map a policy-supplied 1-based label back to an RDKit atom index."""
    idx = int(label) - 1
    if idx < 0 or idx >= mol.GetNumAtoms():
        raise DisconnectionError(
            f"atom index {label} is out of range — the molecule has "
            f"{mol.GetNumAtoms()} atoms, numbered 1..{mol.GetNumAtoms()}"
        )
    return idx


def _parse_cap(cap: str) -> Chem.Mol:
    frag = Chem.MolFromSmiles(cap)
    if frag is None:
        raise DisconnectionError(
            f"cap {cap!r} is not valid SMILES — write a cap as a small "
            f"fragment whose FIRST atom attaches to the broken bond "
            f'(e.g. "Cl", "O" for hydroxyl, "OC" for methoxy, "N" for amine)'
        )
    if frag.GetNumHeavyAtoms() > _MAX_CAP_HEAVY_ATOMS:
        raise DisconnectionError(
            f"cap {cap!r} has {frag.GetNumHeavyAtoms()} heavy atoms — caps are "
            f"leaving/attaching groups, not whole reactants (max "
            f"{_MAX_CAP_HEAVY_ATOMS})"
        )
    return frag


def apply_disconnection(
    product_smiles: str,
    break_bonds: Iterable[Iterable[int]],
    caps: Optional[dict] = None,
) -> list[str]:
    """Break the named bonds, cap the exposed ends, return the fragments.

    break_bonds: pairs of 1-based atom indices, as numbered by
        atom_mapped_smiles(product_smiles).
    caps: {atom_label: cap_smiles} for ends that gain a leaving group. An
        uncapped end simply picks up hydrogens from implicit valence, which
        is what a C-C or C-N disconnection to two neutral fragments wants.

    Returns canonical SMILES for each disconnected fragment. Breaking a ring
    bond legitimately yields ONE fragment rather than two, so the caller must
    not assume a split.
    """
    mol = Chem.MolFromSmiles(product_smiles)
    if mol is None:
        raise DisconnectionError(f"product SMILES does not parse: {product_smiles}")

    bonds = [list(b) for b in break_bonds]
    if not bonds:
        raise DisconnectionError("no bonds given to break")

    rw = Chem.RWMol(mol)
    endpoints: list[int] = []
    for pair in bonds:
        if len(pair) != 2:
            raise DisconnectionError(
                f"each entry of break_bonds must be a pair of atom indices, got {pair!r}"
            )
        i, j = _atom_index(mol, pair[0]), _atom_index(mol, pair[1])
        if rw.GetBondBetweenAtoms(i, j) is None:
            raise DisconnectionError(
                f"there is no bond between atoms {pair[0]} and {pair[1]} — "
                f"pick a bond that exists in the molecule"
            )
        rw.RemoveBond(i, j)
        endpoints.extend([i, j])

    # A bracket atom written with an explicit H count (a stereocenter like
    # [C@H], or [nH]) has RDKit's noImplicit flag set, which freezes its H
    # count exactly as written and blocks sanitization from ever
    # recomputing it. Removing a bond above vacates one unit of valence on
    # that atom; without clearing the flag here, SanitizeMol leaves it
    # under-valent as a genuine radical (GetNumRadicalElectrons() > 0)
    # instead of filling the gap with an implicit H — silently producing a
    # different, wrong molecule that still parses and canonicalizes cleanly.
    # Safe to clear unconditionally on every endpoint: a capped endpoint's
    # bond count is unchanged (old bond swapped 1:1 for the cap bond), so
    # recomputing there adds zero implicit Hs and is a no-op.
    for idx in endpoints:
        rw.GetAtomWithIdx(idx).SetNoImplicit(False)

    # Attach caps. Indices into `rw` stay valid for the original atoms
    # because caps are only ever appended after them.
    for label, cap in (caps or {}).items():
        # "H"/"[H]" is semantically identical to omitting the key — the
        # prompt tells the policy to leave an end uncapped for that (see
        # disconnection_format()), but models frequently write it out
        # explicitly anyway. Treating it as a no-op rather than routing it
        # through _parse_cap (which rejects bare "H" as not a valid
        # standalone-atom SMILES fragment) avoids burning a rejection on a
        # proposal that was chemically correct in intent.
        if cap is None or str(cap).strip().upper() in ("", "H", "[H]"):
            continue
        idx = _atom_index(mol, label)
        if idx not in endpoints:
            raise DisconnectionError(
                f"atom {label} is capped but is not an end of any broken bond "
                f"— only the two atoms of a bond you break can take a cap"
            )
        frag = _parse_cap(str(cap))
        offset = rw.GetNumAtoms()
        rw.InsertMol(frag)
        rw.AddBond(idx, offset, Chem.BondType.SINGLE)

    combined = rw.GetMol()
    try:
        Chem.SanitizeMol(combined)
    except Exception as exc:
        raise DisconnectionError(
            f"the disconnected fragments do not form valid molecules "
            f"({type(exc).__name__}: {str(exc)[:120]}) — check that each cap "
            f"suits the valence of the atom it attaches to"
        )

    frags = Chem.GetMolFrags(combined, asMols=True, sanitizeFrags=True)
    out: list[str] = []
    for f in frags:
        smi = Chem.MolToSmiles(f)
        # Atom maps were only ever a labelling device for the prompt; they
        # must not leak into reactant SMILES, where they would defeat
        # canonical-form dedup and pollute what gets written to memory.
        clean = Chem.MolFromSmiles(smi)
        if clean is not None:
            for atom in clean.GetAtoms():
                atom.SetAtomMapNum(0)
            smi = Chem.MolToSmiles(clean)
        out.append(smi)
    return out


def disconnection_from_step(step: dict) -> Optional[tuple[list, dict]]:
    """Pull a bond-indexed disconnection out of a proposal dict, or None if
    the proposal didn't use that path (in which case the caller falls back to
    the free-form `reactants` list)."""
    spec = step.get("disconnection")
    if not isinstance(spec, dict):
        return None
    bonds = spec.get("break_bonds")
    if not bonds:
        return None
    caps = spec.get("caps") or {}
    if not isinstance(caps, dict):
        caps = {}
    return bonds, caps
