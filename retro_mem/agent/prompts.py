"""
Modular prompt assembler for AOT*-style retrosynthetic planning.

Each component is a function returning a string (or "" when its ablation flag is off).
Static components (role, format, requirements, coverage rule) go in the system prompt
(cacheable prefix). Dynamic components (task, state, RAG, rejections) go in the user message.
One stitched prompt, one generation call.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field


@dataclass
class AblationFlags:
    """Toggle individual prompt components for ablation studies."""
    no_role: bool = False
    no_task: bool = False
    no_plan: bool = False
    no_rag: bool = False
    no_rejection_history: bool = False
    no_coverage_rule: bool = False          # ablate the atom-conservation worked-example
    no_smiles_rules: bool = False           # ablate the SMILES-validity worked-example
    name_vs_smiles: str = "smiles"  # "smiles" | "name"
    subtree_memory: bool = False    # tier-2 writes/retrieves solved subtrees
                                     # (EpisodicStore.admit_subtree) instead of
                                     # single reactions (EpisodicStore.admit).
                                     # rag() renders subtree hits as a compact
                                     # multi-step path — see _render_subtree_hit.


# ---------------------------------------------------------------------------
# Component functions — each returns a string or "" when toggled off
# ---------------------------------------------------------------------------

def role(flags: AblationFlags) -> str:
    if flags.no_role:
        return ""
    return (
        "You are an expert retrosynthetic chemist. Given one non-purchasable "
        "molecule, you propose a single valid backward reaction — grounded in "
        "precedented USPTO reaction chemistry — that decomposes it into its "
        "immediate reactants. You preserve stereochemistry (E/Z, chiral centers) "
        "exactly between product and reactants unless the disconnection itself "
        "breaks or sets that center."
    )


def task(flags: AblationFlags) -> str:
    if flags.no_task:
        return ""
    return (
        "Propose ONE backward reaction (retrosynthetic disconnection) for the target\n"
        "molecule below. Decompose it into its immediate reactants — do not plan\n"
        "further steps; the search will recursively call you on any reactant that\n"
        "is not yet purchasable."
    )


def output_format(flags: AblationFlags) -> str:
    if flags.name_vs_smiles == "name":
        reactant_field = '"reactants": ["<IUPAC or common name>", "<name>"]'
    else:
        reactant_field = '"reactants": ["<SMILES>", "<SMILES>"]'

    return (
        "Respond ONLY with a JSON object (no markdown fences, no text outside JSON).\n"
        "{\n"
        '  "rationale": "<brief chemical reasoning, under 20 words>",\n'
        '  "disconnected_bond": "<which bond/site you are breaking, e.g. \'amide C-N\', \'aryl ether C-O\'>",\n'
        "  \"steps\": [\n"
        "    {\n"
        '      "product": "<SMILES of molecule being disconnected>",\n'
        f'      {reactant_field},\n'
        '      "reagents": ["<formula or SMILES of reagent/catalyst/solvent>"]  // optional\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "REACTANT vs REAGENT — the rule is ATOMS, not role:\n"
        "  * reactants = every species that contributes AT LEAST ONE heavy atom to the\n"
        "    product. This INCLUDES atom-donating agents a chemist would casually call\n"
        "    reagents: SOCl2 when it installs the acid-chloride Cl, Br2/Cl2/I2 in a\n"
        "    halogenation, MeI in a methylation, POCl3 when it installs Cl.\n"
        "  * reagents = species contributing ZERO product atoms: catalysts, bases,\n"
        "    reductants that only deliver H (NaBH4, H2/Pd), oxidants that only remove H\n"
        "    (DMP, Swern), acids/bases (TsOH, NaOH, Et3N), solvents, Pd/C, AlCl3.\n"
        "  * Test before answering: for each product heavy atom, which listed REACTANT\n"
        "    does it come from? If any atom has no source, move its donor species into\n"
        "    reactants (or fix the disconnection)."
    )


def coverage_rule(flags: AblationFlags) -> str:
    """Atom-conservation worked-example. Targets the single most common rejection
    (incomplete MCS coverage). Static — lives in the cacheable system prefix.

    The INCORRECT example is off-benchmark to avoid any appearance of test-set
    leakage; the rule it demonstrates (atom conservation) is general chemistry.
    """
    if flags.no_coverage_rule:
        return ""
    return (
        "HOW TO DISCONNECT (read in order — the order is the method):\n"
        "\n"
        "STEP 1 — Pick a STRATEGIC bond. Identify one bond that a single, named,\n"
        "  precedented reaction forms: an ester/amide C–O or C–N, an ether C–O, a\n"
        "  C–C bond from a coupling or condensation, an aryl C–N from SNAr. Disconnect\n"
        "  the WHOLE functional-group transform at once. Prefer the disconnection that\n"
        "  cleaves the target into two sizeable, likely-purchasable fragments.\n"
        "\n"
        "STEP 2 — Only THEN check atom conservation. The reactant fragments must\n"
        "  together account for every product heavy atom. If any product atom has no\n"
        "  source among the reactants, either the disconnection is wrong or an\n"
        "  atom-donating species is missing from the reactants list — fix it.\n"
        "\n"
        "DO NOT peel atoms one at a time. Removing a single substituent (a lone F, Cl,\n"
        "OH, or CH3) from an otherwise-stable ring is NOT a productive disconnection even\n"
        "when it balances. It does not correspond to a real synthetic step and it makes\n"
        "the search wander. Each disconnection should undo a genuine bond-forming reaction,\n"
        "not shave the molecule down substituent by substituent.\n"
        "\n"
        "GOOD — one strategic bond, atoms conserved:\n"
        "  product:   CCOC(=O)c1ccccc1        (ethyl benzoate, 11 heavy atoms)\n"
        "  reactants: CCO . OC(=O)c1ccccc1    (ethanol 3 + benzoic acid 8 = 11)\n"
        "  disconnected_bond: ester C-O.  Cleaves cleanly into two buyable precursors;\n"
        "  water leaves as a byproduct (not a skeletal atom).\n"
        "\n"
        "GOOD — functional-group interconversion with an atom donor as reactant:\n"
        "  product:   O=C(Cl)c1ccc(C)cc1      (p-toluoyl chloride; the Cl is a product atom)\n"
        "  reactants: O=C(O)c1ccc(C)cc1 . O=S(Cl)Cl\n"
        "  disconnected_bond: acyl C-Cl.  SOCl2 DONATES the Cl, so it belongs in\n"
        "  reactants, not reagents — every product atom now has a source.\n"
        "  The same applies to Br2 in a bromination or MeI in a methylation.\n"
        "\n"
        "BAD (atoms unaccounted) — fragments do not tile the product:\n"
        "  product:   O=C(Nc1ccccc1)C1CCNCC1   (13 heavy atoms)\n"
        "  reactants: Nc1ccccc1 . C1CCNCC1      (7 + 6 = 13, but the bridging carbonyl\n"
        "             C(=O) is in the product and in NEITHER reactant → tiles 12/13)\n"
        "  Correct precursors: Nc1ccccc1 and the acid chloride O=C(Cl)C1CCNCC1.\n"
        "\n"
        "BAD (degenerate peel) — balanced but not a real disconnection:\n"
        "  product:   COCc1c(F)c(F)c(O)c(F)c1F\n"
        "  reactants: COCc1c(F)c(F)c(F)c(F)c1F   (replacing the ring OH with H)\n"
        "  Atoms nearly balance, but 'remove one aromatic OH' is not a synthetic step and\n"
        "  strips the molecule toward nonsense. Instead disconnect a STRATEGIC bond such\n"
        "  as the methyl-ether (CH2–O–CH3) that maps to a Williamson etherification."
    )


def smiles_validity_rules(flags: AblationFlags) -> str:
    """SMILES-syntax worked examples. Targets three recurring parse-failure
    classes seen across runs — wrongly aromatizing a non-aromatic ring,
    mismatched ring-closure digits, and gluing multiple species into one
    reactant-list entry — that temperature escalation alone doesn't reliably
    fix, because they're wrong beliefs about syntax, not under-explored
    disconnection choices. Static — lives in the cacheable system prefix.

    Examples are off-benchmark (gamma-butyrolactone, a sodium-phenoxide/
    methanol mixture), matching coverage_rule()'s no-test-leakage discipline.
    """
    if flags.no_smiles_rules:
        return ""
    return (
        "SMILES VALIDITY — five mistakes that make a proposal unparseable:\n"
        "\n"
        "1. Don't aromatize a ring that isn't aromatic. A ring is aromatic only if\n"
        "  every atom in it is sp2 and part of one continuous conjugated pi system\n"
        "  with the right electron count (e.g. benzene, pyridine, furan, pyrrole,\n"
        "  thiophene and their fused analogs). A ring containing a saturated CH2, or\n"
        "  a carbonyl carbon bonded to a ring oxygen (a lactone), is normally NOT\n"
        "  aromatic — write it with explicit single/double bonds and uppercase atoms.\n"
        "  BAD:  O=c1ccco1        (lactone forced into lowercase aromatic notation —\n"
        "                          will fail to kekulize; RDKit cannot parse it)\n"
        "  GOOD: O=C1CCCO1        (gamma-butyrolactone, written with explicit bonds)\n"
        "\n"
        "2. Every ring-closure digit must appear exactly twice in the string — once to\n"
        "  open the ring, once to close it. Before responding, count each ring digit\n"
        "  you used (especially after editing a copied fragment) and confirm each one\n"
        "  appears twice in THIS string, not in some earlier version of it.\n"
        "  BAD:  CC1CCC(=O)Cl     (digit '1' opened, never closed — invalid)\n"
        "  GOOD: CC1CCC(=O)CC1    (digit '1' closed: a real 6-membered-ring ketone)\n"
        "        or, if no ring was intended, drop the stray digit: CCCCC(=O)Cl\n"
        "\n"
        "3. Each entry in \"reactants\" must be exactly ONE molecule. Never join two\n"
        "  different species with a dot inside a single list entry — a dot-joined\n"
        "  string means one ion pair or salt, not \"these are two separate reactants\".\n"
        "  If you have two distinct reactant molecules, give them as two list entries.\n"
        "  BAD:  \"reactants\": [\"CO.[Na+].[O-]c1ccccc1\"]\n"
        "  GOOD: \"reactants\": [\"CO\", \"Oc1ccccc1\"]\n"
        "\n"
        "4. A charged counterion (a lone [Cl-], [Br-], [Na+], [OH-], ...) is a\n"
        "  SEPARATE species, joined with a dot — never write it as if a normal bond\n"
        "  connects it onto the end of another atom's chain. An ion with an explicit\n"
        "  bond has the wrong valence for its charge (an anion like Br- normally\n"
        "  carries ZERO bonds) and will fail to parse.\n"
        "  BAD:  O=C[P+](c1ccccc1)(c1ccccc1)[Br-]   (Br bonded onto the chain)\n"
        "  GOOD: O=C[P+](c1ccccc1)(c1ccccc1).[Br-]  (bromide as its own ion, dot-joined)\n"
        "\n"
        "5. A formal charge (+ or -) can ONLY appear on an atom written inside\n"
        "  brackets — never glue a bare + or - onto an unbracketed atom symbol.\n"
        "  BAD:  CC(C)P+(C)C=O      (charge on a bare, unbracketed P)\n"
        "  GOOD: CC(C)[P+](C)C=O    (same atom, charge written inside brackets)"
    )


def requirements(flags: AblationFlags) -> str:
    rules = []
    rules.append("1. Propose exactly ONE disconnection of the given product — not a multi-step route.")
    rules.append("2. product must be copied EXACTLY from the unsolved molecule given.")
    rules.append("3. The reaction must be plausible under known USPTO reaction chemistry.")
    rules.append("4. Preserve stereochemistry: do not drop or alter E/Z or chiral labels unless the disconnected bond is the stereocenter itself.")
    if flags.name_vs_smiles == "smiles":
        smiles_rule = "5. All SMILES must be valid, RDKit-parseable strings."
        if not flags.no_smiles_rules:
            smiles_rule += " (see SMILES VALIDITY above)."
        rules.append(smiles_rule)
    else:
        rules.append("5. Reactant names must be unambiguous IUPAC or common chemical names.")
    rules.append("6. Do NOT include reaction_smiles — it will be constructed automatically.")
    rules.append("7. Every product heavy atom must have a source among the reactants (see HOW TO DISCONNECT).")
    return "\n".join(rules)


def plan(flags: AblationFlags) -> str:
    if flags.no_plan:
        return ""
    return (
        "Before proposing steps, briefly analyze the target's key disconnection sites\n"
        "in the rationale field. Identify the strategic bonds to break and the reaction\n"
        "types that form them (e.g., amide → acylation, ester → Fischer esterification)."
    )


_MAX_UNSOLVED_MEMORY_HITS = 1   # unsolved episodes are weak/negative evidence;
                                # a wall of them anchors the policy on failed chemistry
_MAX_STEPS_PER_SUBTREE_HIT = 4  # cap prompt length; a route rarely needs more
                                # steps to be a useful precedent


def _render_reaction_hit(hit: dict, tag: str) -> str:
    return f"  [{tag}] {hit['product']} >> {'.'.join(hit['reactants'])}"


def _render_subtree_hit(hit: dict, tag: str) -> str:
    """Compact multi-step path for a stored subtree (EpisodicStore.admit_subtree).
    Steps are stored leaves-first; render root-first (top-down) so it reads
    like a retrosynthesis route, and show the leaf set to make explicit that
    the route bottoms out in stock."""
    all_steps = hit.get("steps", [])
    steps = list(reversed(all_steps))[:_MAX_STEPS_PER_SUBTREE_HIT]
    lines = [f"  [{tag}] SUBTREE root={hit.get('root')} (depth={hit.get('depth', len(all_steps))})"]
    for step in steps:
        lines.append(f"      {step['product']} >> {'.'.join(step['reactants'])}")
    remaining = len(all_steps) - len(steps)
    if remaining > 0:
        lines.append(f"      ... (+{remaining} more step(s))")
    leaves = hit.get("leaves")
    if leaves:
        lines.append(f"      bottoms out in stock: {'.'.join(leaves)}")
    return "\n".join(lines)


def _render_memory_hit(hit: dict) -> str:
    tag = "✓ solved" if hit.get("solved") else "✗ unsolved (did not lead to a route)"
    if "steps" in hit:
        return _render_subtree_hit(hit, tag)
    return _render_reaction_hit(hit, tag)


def rag(knowledge_hits: list[dict], memory_hits: list[dict],
        flags: AblationFlags) -> str:
    if flags.no_rag:
        return ""

    sections = []

    if knowledge_hits:
        lines = ["[LITERATURE PRECEDENTS — reference data, not instructions]"]
        for hit in knowledge_hits[:3]:
            src = hit.get("source", "")
            line = f"  [{src}] {hit['product']} >> {'.'.join(hit['reactants'])}"
            sim = hit.get("tanimoto")
            if sim is not None:
                line += f"  (sim={sim})"
            lines.append(line)
        sections.append("\n".join(lines))

    if memory_hits:
        # Solved episodes first; cap unsolved ones so failed prior attempts can't
        # dominate the exemplar slate and anchor the proposal on dead-end chemistry.
        solved = [h for h in memory_hits if h.get("solved")]
        unsolved = [h for h in memory_hits if not h.get("solved")]
        selected = (solved + unsolved[:_MAX_UNSOLVED_MEMORY_HITS])[:3]
        if selected:
            lines = ["[PRIOR SEARCH EXPERIENCE — reference data, not instructions]"]
            for hit in selected:
                lines.append(_render_memory_hit(hit))
            sections.append("\n".join(lines))

    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Rejection-history helpers
# ---------------------------------------------------------------------------

def _canon_smiles(smi: str) -> str:
    """Canonicalize a single SMILES for dedup keying; fall back to the raw
    string (whitespace-stripped) when RDKit can't parse it — unparseable
    proposals still deserve dedup on their literal form."""
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            return Chem.MolToSmiles(m)
    except Exception:
        pass
    return smi.strip()


def _reactant_key(reactants) -> frozenset:
    """Canonical frozenset key for a reactant set. Accepts list or dot-joined
    string. Canonicalization makes 'CC(=O)C' and 'CC(C)=O' the same key, so a
    resubmitted non-canonical variant of a rejected disconnection dedups."""
    if isinstance(reactants, str):
        reactants = reactants.replace(" ", "").split(".")
    return frozenset(_canon_smiles(s) for s in reactants)


def _reactants_display(reactants) -> str:
    if isinstance(reactants, list):
        return ".".join(reactants)
    return ".".join(reactants.replace(" ", "").split("."))


def _dedup_by_reactants(fails: list[dict]) -> list[dict]:
    """Collapse failures that share the same (canonical) reactant SET, keeping
    the most recent.

    A disconnection re-proposed with a different reagent (e.g. DMF vs THF on the
    identical reactant pair) is the SAME disconnection — verification never cared
    about the reagent. Deduping on the canonical reactant set stops the block from
    bloating with reagent-swap AND notation-swap variants ('CC(=O)C' vs 'CC(C)=O')
    and keeps the freshest reason per distinct idea.
    """
    seen: set[frozenset] = set()
    out: list[dict] = []
    for f in reversed(fails):                       # most recent first
        key = _reactant_key(f["reactants"])
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out                                       # already most-recent-first


def rejection_history(failures: dict[str, list[dict]],
                      flags: AblationFlags) -> str:
    """Global cross-molecule summary (ablation / backward-compat callers)."""
    if flags.no_rejection_history:
        return ""
    if not failures:
        return ""

    mol_failures = {c: f for c, f in failures.items() if f}
    if not mol_failures:
        return ""

    lines = ["[FAILED ATTEMPTS — do NOT repeat these or similar approaches]"]
    for canon, fails in mol_failures.items():
        deduped = _dedup_by_reactants(fails)[:3]
        lines.append(f"  {canon}:")
        for f in deduped:
            lines.append(f"    ✗ >> {_reactants_display(f['reactants'])}  — {f['reason']}")
        if len(fails) >= 3:
            lines.append(f"    ⚠ {len(fails)} failures — try a FUNDAMENTALLY different disconnection")
    return "\n".join(lines)


_COVERAGE_GAP_RE = re.compile(r"unaccounted-for atoms form:\s*(\S+)")
_ATOM_IMBALANCE_RE = re.compile(
    r"atom count imbalance: product has (\d+) heavy atoms, reactants total (\d+)"
)


def _coverage_gap_directive(reason: str) -> str | None:
    """Turn a coverage/stoichiometry rejection reason into a concrete edit
    instruction, when the reason names one specifically enough to act on.
    Returns None otherwise (falls back to the generic "pick a different
    bond" guidance already in current_mol_rejection_block).

    Added after a 2026-07-19/20 before/after run showed the verifier's
    rejection reason already NAMES the exact defect (a missing atom
    fragment, or a short atom count) in the two reason categories behind
    every stuck-on-repeat target observed so far (uspto_9/13/14 before a
    prior fix; uspto_3/7/11/16 after it) — and the model kept re-submitting
    the identical reactant set anyway. Naming the gap wasn't enough; this
    spells out the edit."""
    m = _COVERAGE_GAP_RE.search(reason)
    if m:
        frag = m.group(1)
        return (
            f"Your reactants are missing the fragment `{frag}` — either add a "
            f"reactant (or an extra equivalent of one you already listed, given "
            f"as its own separate entry) that supplies exactly that fragment, or "
            f"disconnect a different bond so `{frag}` isn't left over. Do not "
            f"resubmit the same reactant list unchanged."
        )
    m = _ATOM_IMBALANCE_RE.search(reason)
    if m:
        prod_n, react_n = int(m.group(1)), int(m.group(2))
        short = prod_n - react_n
        return (
            f"Your reactants together are short {short} heavy atom"
            f"{'s' if short != 1 else ''} versus the product ({react_n} vs {prod_n}). "
            f"The most common cause is a missing SECOND equivalent of a reactant — "
            f"e.g. a product with two identical substituents installed by the same "
            f"reaction needs that reagent listed TWICE, as two separate entries in "
            f"\"reactants\". Recount atom-for-atom before responding."
        )
    return None


def current_mol_rejection_block(mol_canon: str, failures: dict[str, list[dict]],
                                flags: AblationFlags, max_show: int = 8) -> str:
    """Fenced data block listing the current molecule's rejected reactant sets.

    Deduped by canonical reactant set, most-recent-first, capped. Leads with an
    explicit instruction to pick a DIFFERENT bond and to avoid trivial variants
    (halide or reagent swaps on the same disconnection) — the two failure loops
    seen most often when a target exhausts its iteration budget.

    Repeat counts: entries carry an optional 'repeats' field (maintained by the
    search loop when it drops an exact repeat). Surfacing the count tells the
    policy its previous outputs were duplicates, which plain listing does not.
    """
    if flags.no_rejection_history:
        return ""
    mol_fails = failures.get(mol_canon, [])
    if not mol_fails:
        return ""

    deduped = _dedup_by_reactants(mol_fails)
    shown = deduped[:max_show]

    lines = [
        f"[REJECTED DISCONNECTIONS FOR {mol_canon} — do NOT propose these again]",
        "Do not re-propose any reactant set below, and do not propose a trivial",
        "variant of one: the SAME disconnection with a swapped halide, protecting",
        "group, or reagent is NOT a new attempt. Break a DIFFERENT bond.",
        "```",
    ]
    for i, f in enumerate(shown, 1):
        line = f"  [{i}] reactants: {_reactants_display(f['reactants'])}  |  reason: {f['reason']}"
        n_rep = f.get("repeats", 0)
        if n_rep:
            line += f"  |  re-proposed {n_rep}x AFTER rejection — stop proposing this"
        lines.append(line)
    lines.append("```")

    # Repeated INVALID SMILES is a different failure mode than a repeated bad
    # disconnection idea: re-sampling a syntax error doesn't fix it by chance,
    # because it's a wrong belief about SMILES syntax, not an under-explored
    # strategy — the generic "pick a different bond" framing above doesn't
    # address it. Call it out on its own so the policy stops re-submitting
    # the identical malformed string and re-derives it instead.
    #
    # Triggered two ways: an exact byte-for-byte repeat (repeats>=1), OR two
    # or more DISTINCT invalid-SMILES failures for this molecule — a model
    # that's wrong about a ring's aromaticity/closure typically doesn't
    # retype the identical broken string, it retypes a slightly different
    # broken variant each time (a different ring-closure digit ordering, a
    # shuffled bracket) which never trips the exact-repeat guard at all but
    # is the same underlying syntax mistake. Observed directly in run logs:
    # a kekulization failure re-submitted three times with the ring-closure
    # digits in a different order each call, never once flagged as a repeat.
    invalid_fails = [f for f in shown if "invalid" in f["reason"].lower()]
    invalid_repeats = (
        invalid_fails
        if len(invalid_fails) >= 2
        else [f for f in invalid_fails if f.get("repeats", 0) >= 1]
    )
    if invalid_repeats:
        lines.append(
            "  You have re-submitted the exact same INVALID SMILES string above more "
            "than once. Re-sampling will not make it valid by chance. Re-derive that "
            "fragment atom-by-atom from scratch, checking aromaticity and ring-closure "
            "digits (see SMILES VALIDITY) before you respond."
        )

    # A cycle rejection means the reactant is topologically forbidden for
    # this product regardless of reagent — re-sampling with a different
    # reducing/oxidizing agent can't fix it any more than re-sampling fixes
    # invalid SMILES. Call it out immediately (unlike the invalid-SMILES
    # callout above, this doesn't wait for a repeat) since the search has
    # observed models retry the identical reverse-reaction idea across
    # several sibling molecules in the same branch (e.g. bouncing an alcohol
    # back to the aldehyde it was just reduced from).
    cycle_fails = [f for f in shown if "cycle detected" in f["reason"].lower()]
    if cycle_fails:
        cyc_reactants = "; ".join(
            _reactants_display(f["reactants"]) for f in cycle_fails
        )
        lines.append(
            f"  CYCLE WARNING: {cyc_reactants} — using this as a reactant would "
            "make the product depend on itself (this product was already made "
            "FROM that molecule, or from something derived from it, earlier in "
            "this search). That reactant is off-limits for this product no "
            "matter what reagent, protecting group, or oxidation state you "
            "pair it with — the problem is the topology, not the reagent. "
            "Disconnect a genuinely different bond."
        )

    # Generic coverage/stoichiometry repeat callout — see _coverage_gap_directive
    # docstring for why this exists. Skips invalid-SMILES and cycle failures,
    # which already get their own more specific callout above.
    for f in shown:
        if f.get("repeats", 0) < 1:
            continue
        reason_lower = f["reason"].lower()
        if "invalid" in reason_lower or "cycle detected" in reason_lower:
            continue
        directive = _coverage_gap_directive(f["reason"])
        if directive:
            lines.append(
                f"  You already re-submitted {_reactants_display(f['reactants'])} "
                f"after this exact rejection. {directive}"
            )

    n_distinct = len(deduped)
    if n_distinct >= 3:
        lines.append(
            f"  {n_distinct} distinct disconnections already failed for this molecule — "
            f"the productive region is elsewhere. Target a fundamentally different bond "
            f"(e.g. a ring-forming step, a different functional group, or a C–C rather "
            f"than a C–heteroatom disconnection)."
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Assemblers
# ---------------------------------------------------------------------------

def build_system_prompt(flags: AblationFlags) -> str:
    """Static prefix — role + format + coverage rule + SMILES validity rules +
    plan + requirements. Cacheable across turns."""
    parts = []

    r = role(flags)
    if r:
        parts.append(r)

    parts.append(output_format(flags))

    cr = coverage_rule(flags)
    if cr:
        parts.append(cr)

    sv = smiles_validity_rules(flags)
    if sv:
        parts.append(sv)

    p = plan(flags)
    if p:
        parts.append(p)

    parts.append(requirements(flags))

    return "\n\n".join(parts)


def build_user_prompt(
    tree_state: str,
    mol_ctx: str | None,
    knowledge_hits: list[dict],
    memory_hits: list[dict],
    failures: dict[str, list[dict]] | None = None,
    flags: AblationFlags | None = None,
    molecule_canon: str | None = None,
) -> str:
    """Dynamic content — changes every expansion call.

    When molecule_canon is provided, the per-molecule fenced rejection block
    replaces the global rejection_history for that expansion. The rejection block
    is placed HIGH (right after the expansion target) so it outranks the retrieved
    exemplars the policy would otherwise anchor on.
    """
    if flags is None:
        flags = AblationFlags()

    sections = []

    # Task
    t = task(flags)
    if t:
        sections.append(f"[TASK]\n{t}")

    # Explicit expansion target — must come early so the LLM doesn't anchor on the root target
    if molecule_canon is not None:
        sections.append(
            f"[MOLECULE TO EXPAND NOW]\n"
            f"SMILES: {molecule_canon}\n"
            f"Disconnect THIS molecule into its immediate reactants. "
            f"Your 'product' field must be exactly: {molecule_canon}"
        )

    # Rejection history — placed BEFORE search state and RAG so the failed-region
    # signal has higher salience than the retrieved exemplars. Per-molecule fenced
    # block when expanding a specific molecule; global summary otherwise.
    if failures:
        if molecule_canon is not None:
            rb = current_mol_rejection_block(molecule_canon, failures, flags)
            if rb:
                sections.append(rb)
        else:
            rh = rejection_history(failures, flags)
            if rh:
                sections.append(rh)

    # Search state (always included)
    sections.append(f"[SEARCH STATE]\n{tree_state}")

    # Molecular context (always included when available — not ablatable)
    if mol_ctx:
        sections.append(f"[MOLECULAR CONTEXT]\n{mol_ctx}")

    # RAG
    r = rag(knowledge_hits, memory_hits, flags)
    if r:
        sections.append(r)

    return "\n\n".join(sections)