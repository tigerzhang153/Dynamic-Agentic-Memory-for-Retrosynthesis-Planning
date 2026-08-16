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
    no_bond_disconnection: bool = False     # ablate the bond-indexed disconnection path
                                             # (operators/disconnect.py), forcing every
                                             # proposal back through free-form reactant
                                             # SMILES — the condition that produced the
                                             # 73%-of-rejections transcription failures
    no_route_context: bool = False          # ablate the ancestor chain + already-available
                                             # set (see route_context) — the condition in
                                             # which the policy cannot see where in the
                                             # route it is, and so cannot anticipate a
                                             # cycle rejection or reuse a solved fragment
    no_retraction: bool = False             # ablate the "unsynthesizable" escape hatch
                                             # (see output_format), forcing the policy to
                                             # invent a disconnection for every molecule
                                             # it is handed, including artifacts of an
                                             # earlier bad disconnection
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

    disconnection_field = (
        ""
        if flags.no_bond_disconnection
        else '      "disconnection": {"break_bonds": [[<n>, <n>]], "caps": {"<n>": "<SMILES>"}},\n'
             "                       // PREFERRED — see NAME THE BOND below\n"
    )
    retraction_field = (
        ""
        if flags.no_retraction
        else '  "unsynthesizable": false,'
             '            // set true ONLY to retract — see RETRACTING below\n'
    )
    return (
        "Respond ONLY with a JSON object (no markdown fences, no text outside JSON).\n"
        "{\n"
        '  "rationale": "<brief chemical reasoning, under 20 words>",\n'
        '  "disconnected_bond": "<which bond/site you are breaking, e.g. \'amide C-N\', \'aryl ether C-O\'>",\n'
        f'{retraction_field}'
        "  \"steps\": [\n"
        "    {\n"
        '      "product": "<SMILES of molecule being disconnected>",\n'
        f'{disconnection_field}'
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
        + retraction_rule(flags)
    )


def retraction_rule(flags: AblationFlags) -> str:
    """The "this molecule should not exist" escape hatch.

    Every molecule the search hands the policy is assumed to be a real
    synthetic intermediate, and the policy has no way to say otherwise: the
    only shapes a response can take are a disconnection or a parse failure. So
    when an upstream disconnection emits an artifact — an N-F bond, a geminal
    diol, an O-Br, a fragment left over from a cap placed on the wrong atom —
    the policy dutifully invents chemistry for it, and the search follows.
    Observed on paroutes n1_0 and n1_1: single artifact molecules (FNF, BrOBr,
    OCO) absorbed 15 and 13 iterations respectively, roughly a third of each
    target's entire budget, before their branches were retired on repeat
    counts rather than on anything anyone learned.

    An empty "steps" list does NOT already serve this purpose — the search
    treats it as a non-event and simply re-prompts (the model emitted exactly
    that on FF twice, and nothing happened). Retraction has to be an explicit,
    positively-stated signal to be actionable, and the graph already has the
    machinery to act on it (AOGraph.kill_or_node retires the node and lets the
    parent pick a different disconnection).
    """
    if flags.no_retraction:
        return ""
    return (
        "\n\nRETRACTING A MOLECULE THAT SHOULD NOT EXIST:\n"
        "Occasionally the molecule you are asked to expand is not a real compound at\n"
        "all — it is the wreckage of an earlier bad disconnection. Signs: a bond no\n"
        "stable molecule has (N-F, O-Br, O-O outside a peroxide, N-N outside a\n"
        "hydrazine/azo), a geminal diol or other hydrate written as a discrete\n"
        "species, an element in an impossible valence, or a fragment that is plainly\n"
        "a piece of a molecule rather than a molecule.\n"
        "Do NOT invent a synthesis for such a species. Respond instead with:\n"
        '  {"unsynthesizable": true, "rationale": "<what is wrong with it>"}\n'
        "and no \"steps\". The search will retract the step that produced it and try a\n"
        "different disconnection further up the route.\n"
        "Use this ONLY when the molecule itself is impossible. A molecule that is\n"
        "merely large, strained, expensive, or hard to make is a normal target —\n"
        "disconnect it."
    )


def disconnection_format(flags: AblationFlags) -> str:
    """The bond-indexed proposal path — see operators/disconnect.py.

    Presented as the PREFERRED option rather than the only one: a pure
    functional-group interconversion (nitro -> amine) and a retro
    ring-formation break no skeletal bond, so free-form reactants must stay
    available. But for the disconnection types that dominate real routes
    (amide, ester, ether, SNAr, cross-coupling) naming the bond removes the
    need to retype the scaffold at all, which is where 73% of rejections
    were coming from."""
    if flags.no_bond_disconnection:
        return ""
    return (
        "PREFERRED OUTPUT — NAME THE BOND, DON'T RETYPE THE MOLECULE:\n"
        "\n"
        "The molecule to expand is also given to you with every atom numbered\n"
        "(as [C:7], [n:12], ... in ATOM-NUMBERED FORM). Whenever your disconnection\n"
        "breaks one or more actual bonds, say WHICH bonds instead of writing out\n"
        "reactant SMILES:\n"
        "  \"disconnection\": {\n"
        "    \"break_bonds\": [[11, 12]],        // pairs of atom numbers\n"
        "    \"caps\": {\"12\": \"Cl\"}             // what to attach to an exposed end\n"
        "  }\n"
        "A cap is a small fragment whose FIRST atom attaches at the break:\n"
        '  "Cl" chloride,  "Br" bromide,  "O" hydroxyl,  "N" amine,\n'
        '  "OC" methoxy,  "B(O)O" boronic acid,  "[Mg]Br" Grignard.\n'
        "Leave an end uncapped to let it pick up hydrogen — that is what a plain\n"
        "C-C or C-N split into two neutral fragments wants.\n"
        "\n"
        "  Worked example — amide disconnection of O=C(Nc1ccccc1)C1CCNCC1,\n"
        "  numbered [O:1]=[C:2]([NH:3][c:4]1...)[CH:10]1CCNCC1 :\n"
        '    "disconnection": {"break_bonds": [[2, 3]], "caps": {"2": "Cl"}}\n'
        "  gives exactly O=C(Cl)C1CCNCC1 and Nc1ccccc1 — the acid chloride and the\n"
        "  aniline — with the piperidine and benzene rings copied by the tooling,\n"
        "  not retyped by you.\n"
        "\n"
        "WHY THIS MATTERS: copying a fused polycyclic scaffold by hand is where\n"
        "proposals fail. A dropped ring-closure digit or a shifted aromatic bond\n"
        "produces either an unparseable string or, worse, a different molecule that\n"
        "parses fine and is silently wrong. Naming the bond makes both impossible.\n"
        "\n"
        "USE \"reactants\" INSTEAD only when no skeletal bond is broken:\n"
        "  * functional-group interconversion (nitro -> amine, ester -> aldehyde,\n"
        "    alcohol -> ketone) — the skeleton is unchanged;\n"
        "  * a step that FORMS a ring in the forward direction, so the retro step\n"
        "    opens it into a precursor you cannot express as caps;\n"
        "  * any case where the precursor genuinely isn't the product minus a bond.\n"
        "You may give both fields; the bond-indexed one is used when present."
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
        "STEP 3 — For the portion of the target NOT involved in the disconnected bond\n"
        "  (a fused ring system, an unrelated distal substituent), COPY that substring\n"
        "  of the target's SMILES verbatim into the reactant, character for character,\n"
        "  rather than re-deriving it from memory. On a large or multiply-fused ring\n"
        "  system this is the single biggest source of errors: re-typing a complex\n"
        "  heterocycle from scratch tends to drop a ring atom, add a substituent that\n"
        "  wasn't there, or swap one halogen for another, none of which you'll notice by\n"
        "  eye. Only the atoms actually adjacent to the broken bond should differ from\n"
        "  the target's own SMILES.\n"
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
    """SMILES-syntax worked examples. Targets recurring parse-failure classes
    seen across runs — wrongly aromatizing a non-aromatic ring, mismatched
    ring-closure digits, gluing multiple species into one reactant-list
    entry, and (rule 6) placing a ring-closure digit on the wrong atom,
    which produces a DIFFERENT, still-valid molecule rather than a parse
    error — that temperature escalation alone doesn't reliably fix, because
    they're wrong beliefs about syntax, not under-explored disconnection
    choices. Static — lives in the cacheable system prefix.

    Rule 6 added after a run observed the model editing a target's
    'NC1CCCc2...cncc21' substituent into a reactant by moving the ring digit
    onto the N itself ('N1CCCc2...cncc21') — turning an exocyclic amine into
    a ring atom. RDKit parses both strings fine, so this survives
    invalid-SMILES checks entirely; it only surfaces later as an
    "incomplete coverage" rejection, and the model re-submitted the
    identical string twice more even after that rejection named the exact
    missing atoms — a generic "add the missing fragment" framing doesn't
    fix a misplaced ring digit, so this needs its own explicit rule.

    Examples are off-benchmark (gamma-butyrolactone, a sodium-phenoxide/
    methanol mixture, a saturated-ring amine), matching coverage_rule()'s
    no-test-leakage discipline.
    """
    if flags.no_smiles_rules:
        return ""
    return (
        "SMILES VALIDITY — six mistakes that make a proposal unparseable, or\n"
        "worse, silently valid but WRONG (a different molecule than intended):\n"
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
        "  GOOD: CC(C)[P+](C)C=O    (same atom, charge written inside brackets)\n"
        "\n"
        "6. A ring-closure digit belongs on the RING atom, not on a substituent\n"
        "  hanging off the ring. Putting the digit one atom too early/late doesn't\n"
        "  break parsing — it silently makes that substituent part of the ring\n"
        "  instead, which is a DIFFERENT molecule. When copying a fused-ring\n"
        "  fragment from the target into a reactant, keep every ring-closure digit\n"
        "  on the exact same atom it was on in the target — do not shift it onto an\n"
        "  adjacent exocyclic atom (an NH, O, or substituent carbon attached to the\n"
        "  ring, but not part of it).\n"
        "  BAD:  N1CCCc2ccccc21     (digit '1' on the exocyclic N — N is now IN the\n"
        "                            ring, fusing it into the ring system)\n"
        "  GOOD: NC1CCCc2ccccc21    (digit '1' on the adjacent ring carbon — N is an\n"
        "                            exocyclic amine substituent, as intended)\n"
        "\n"
        "7. A diazonium salt (Ar-N2+, formed by diazotizing an aromatic amine) needs\n"
        "  the formal + charge on the RING-ATTACHED nitrogen, written inside brackets.\n"
        "  Writing it as a neutral N#N glued straight onto the ring gives that ring-\n"
        "  attached nitrogen 4 bonds (triple + single), which exceeds neutral\n"
        "  nitrogen's valence and fails to parse.\n"
        "  BAD:  N#Nc1ccccc1        (neutral terminal N glued onto the ring — invalid\n"
        "                            valence on the ring-attached N)\n"
        "  GOOD: c1ccccc1[N+]#N     (aryldiazonium: + charge on the ring-attached N,\n"
        "                            terminal N stays neutral)\n"
        "\n"
        "8. If a reactant is a named electrophile or specialty reagent whose exact\n"
        "  SMILES you're not confident of (Selectfluor, NIS, a proprietary\n"
        "  fluorinating/oxidizing agent, ...), write its plain common or trade name\n"
        "  as the string instead of guessing a SMILES for it. Names are looked up\n"
        "  automatically; a wrong guess just fails outright, but a real name still\n"
        "  resolves. Never invent a bracket atom out of a trade name — a name is not\n"
        "  an element symbol.\n"
        "  BAD:  \"reactants\": [\"F[SelectF]\"]     ('SelectF' is not a valid element)\n"
        "  GOOD: \"reactants\": [\"Selectfluor\"]    (resolved automatically by name)"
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


_MAX_AVAILABLE_SHOWN = 12   # keep the reuse list scannable. Once a branch
                            # bottoms out, the solved set fills with small
                            # stock reagents (water, Br2, MsCl); showing all of
                            # them would bury the large fragments that are
                            # actually worth routing back to, which is the only
                            # reason this block exists.


def _heavy_atoms(smi: str) -> int:
    """Heavy-atom count, 0 when unparseable — ordering only, never gating."""
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles(smi)
        return m.GetNumHeavyAtoms() if m is not None else 0
    except Exception:
        return 0


def route_context(ancestor_path: list[str] | None, available: list[str] | None,
                  flags: AblationFlags) -> str:
    """Where this molecule sits in the route, and what the search already holds.

    Two facts the policy was being penalized for not knowing, neither of which
    was anywhere in its prompt:

    * ANCESTORS. add_and_node raises GraphCycleError when a proposed reactant
      already sits above the product, but nothing showed that relationship, so
      the policy learned each cycle only from the rejection block afterwards —
      one wasted call at a time. A molecule whose most obvious disconnection IS
      its own parent burns its entire budget this way: observed on paroutes
      n1_1, where a methyl ester grafted from its own acid answered "hydrolyse
      it" three times running (one cycle rejection, two exact repeats) and was
      retired without ever trying the ether bond the reference route needs.
    * AVAILABLE. A reactant that is already a solved node is free; an equally
      plausible alternative starts a fresh subtree. Undifferentiated, the
      policy chooses on chemical taste alone, and in the same run it opened new
      subtrees while holding both halves of the step it actually needed.

    Deliberately the ancestor CHAIN and the solved SET, not the whole graph.
    Dumping every node costs ~2,000 tokens against ~70 for these two, buries
    the rejection block the assembler places high on purpose, and repeats the
    mistake _MAX_UNSOLVED_MEMORY_HITS exists to prevent — a wall of search
    history anchors the policy instead of informing it.
    """
    if flags.no_route_context:
        return ""

    lines: list[str] = []

    if ancestor_path and len(ancestor_path) > 1:
        lines.append("[ROUTE SO FAR — the target, down to the molecule you are expanding]")
        for depth, smi in enumerate(ancestor_path):
            indent = "  " * (depth + 1)
            if depth == len(ancestor_path) - 1:
                lines.append(f"{indent}{smi}   <-- EXPAND THIS ONE")
            else:
                lines.append(f"{indent}{smi}")
        lines.append(
            "Every molecule above the marked one is an ANCESTOR. Naming any of them as"
        )
        lines.append(
            "a reactant would make the product depend on itself and will be rejected as"
        )
        lines.append(
            "a cycle, whatever reagent you pair it with. In particular: do not simply"
        )
        lines.append(
            "undo the step that produced this molecule."
        )

    if available:
        ordered = sorted(available, key=_heavy_atoms, reverse=True)
        shown = ordered[:_MAX_AVAILABLE_SHOWN]
        if lines:
            lines.append("")
        lines.append("[ALREADY AVAILABLE — purchasable, or already solved by this search]")
        for smi in shown:
            lines.append(f"  {smi}")
        remaining = len(ordered) - len(shown)
        if remaining > 0:
            lines.append(f"  ... and {remaining} more")
        lines.append(
            "These are already routed to purchasable material. A disconnection that"
        )
        lines.append(
            "reuses one of them is worth more than an equally good one that does not."
        )

    return "\n".join(lines)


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
# Matches a gap fragment that's just 1-2 bare atom symbols with no ring
# digits or brackets — the signature left behind by a misplaced ring-closure
# digit (rule 6 in smiles_validity_rules): moving a digit off an exocyclic
# atom drops exactly that atom (plus whatever was attached to it) from the
# copied fragment, which surfaces here as a SMALL coverage gap rather than
# as an invalid-SMILES failure, because both the intended and the mis-copied
# string parse fine. Covers both aliphatic ("C", "N", "Cl") and aromatic
# ("c", "n", "cn") atom symbols — _uncovered_fragment_smiles() emits real
# canonical fragment SMILES, and on a heteroaromatic target the dropped
# atoms are just as often lowercase ring atoms ("cn", "cncn") as they are
# uppercase ones; a run against paroutes_n1_0 showed exactly this (gaps
# reported as "cn", "c", "cncn") going unmatched by an uppercase-only regex.
_SHORT_BARE_FRAGMENT_RE = re.compile(r"^([A-Za-z][a-z]?){1,2}$")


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
    spells out the edit.

    Originally only attached after an exact repeat (gating on the failure's
    'repeats' field); current_mol_rejection_block() now attaches it to every
    matching failure it shows, since the missing fragment/atom count is
    known from the FIRST rejection — no reason to wait for a wasted retry.
    Not yet isolated-run-validated at the new firing point (see the
    _stale_limit/_repeat_limit tuning history in loop_mistral.py for why
    that matters here)."""
    m = _COVERAGE_GAP_RE.search(reason)
    if m:
        frag = m.group(1)
        directive = (
            f"Your reactants are missing the fragment `{frag}` — either add a "
            f"reactant (or an extra equivalent of one you already listed, given "
            f"as its own separate entry) that supplies exactly that fragment, or "
            f"disconnect a different bond so `{frag}` isn't left over. Do not "
            f"resubmit the same reactant list unchanged."
        )
        if _SHORT_BARE_FRAGMENT_RE.match(frag):
            directive += (
                f" A gap this small (`{frag}`, 1-2 bare atoms) is frequently NOT "
                f"a missing reactant at all — it is the signature of a misplaced "
                f"ring-closure digit when copying a fused-ring fragment from the "
                f"target (see SMILES VALIDITY rule 6). Before adding anything new, "
                f"re-check that every ring-closure digit in your reactant sits on "
                f"the exact same atom it sat on in the target."
            )
        return directive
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
    # Coverage/stoichiometry directives (see _coverage_gap_directive) are
    # attached inline to every matching failure shown, not just ones that
    # have already been repeated — the verifier already names the exact
    # missing fragment or atom shortfall on the FIRST rejection, so there's
    # no reason to withhold the concrete fix-it instruction until the model
    # has wasted a retry re-submitting the identical set. This mirrors how
    # the cycle-detection callout below already fires unconditionally rather
    # than waiting for a repeat.
    for i, f in enumerate(shown, 1):
        line = f"  [{i}] reactants: {_reactants_display(f['reactants'])}  |  reason: {f['reason']}"
        n_rep = f.get("repeats", 0)
        if n_rep:
            line += f"  |  re-proposed {n_rep}x AFTER rejection — stop proposing this"
        lines.append(line)
        reason_lower = f["reason"].lower()
        if "invalid" not in reason_lower and "cycle detected" not in reason_lower:
            directive = _coverage_gap_directive(f["reason"])
            if directive:
                lines.append(f"      → {directive}")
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

    df = disconnection_format(flags)
    if df:
        parts.append(df)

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
    molecule_mapped: str | None = None,
    ancestor_path: list[str] | None = None,
    available: list[str] | None = None,
) -> str:
    """Dynamic content — changes every expansion call.

    When molecule_canon is provided, the per-molecule fenced rejection block
    replaces the global rejection_history for that expansion. The rejection block
    is placed HIGH (right after the expansion target) so it outranks the retrieved
    exemplars the policy would otherwise anchor on.

    ancestor_path / available carry the route context (see route_context), placed
    between the expansion target and the rejection block: both describe THIS
    molecule, and both need to outrank the retrieved exemplars, but the ancestor
    chain is what makes the cycle entries in the rejection block interpretable,
    so it comes first.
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
        lines = [
            "[MOLECULE TO EXPAND NOW]",
            f"SMILES: {molecule_canon}",
        ]
        # Atom-numbered form backs the bond-indexed path (see
        # disconnection_format). Numbers are 1-based and correspond to
        # break_bonds / caps keys exactly as written here.
        if molecule_mapped and not flags.no_bond_disconnection:
            lines.append(f"ATOM-NUMBERED FORM: {molecule_mapped}")
        lines.append(
            f"Disconnect THIS molecule into its immediate reactants. "
            f"Your 'product' field must be exactly: {molecule_canon}"
        )
        sections.append("\n".join(lines))

    # Route context — ancestor chain + already-solved set. Above the rejection
    # block because it is what makes that block's cycle entries interpretable:
    # "X is an ancestor" only means something once the policy can see the chain.
    rc = route_context(ancestor_path, available, flags)
    if rc:
        sections.append(rc)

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