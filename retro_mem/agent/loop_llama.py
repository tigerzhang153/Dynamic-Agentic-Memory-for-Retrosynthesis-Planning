"""
LLM policy — Groq/Llama backend.
Uses shared prompts.py assembler and resolve.py for reactant resolution.

A near-exact port of loop_mistral.py's RetroAgent onto the Groq client. Every
downstream mechanism — the bond-indexed disconnection path, template
application and exact-match grafting, the verify gate, rejection
categorization, temperature escalation, the exact/near-repeat guards, cycle
trapping, route context and the retraction escape hatch, PaRoutes
terminal_check support, the Tango* chem_scorer, and the SMILES post-hoc
corrector — is unchanged, so a backend comparison measures the model rather
than the scaffolding around it. Only three things differ, all forced by the
SDK or by Groq's serving limits:

  * Client construction: groq.Groq keyed on GROQ_API_KEY, and the
    OpenAI-shaped `chat.completions.create` in place of Mistral's
    `chat.complete`. `random_seed` is spelled `seed`, and response_format is a
    plain dict rather than a ResponseFormat object.
  * n_samples is pinned at 1. Groq rejects n>1 outright rather than degrading,
    so self-consistency is unavailable on this backend; the parameter is kept
    in the signature for call-site parity and validated up front instead of
    failing mid-run.
  * Backoff starts at 60s rather than 30s. Groq's free-tier limits are
    per-minute request/token windows, so a 30s wait lands inside the same
    window that just rejected the call and burns a retry for nothing.

`.content` can come back None on a truncated completion, which loop_mistral
never has to handle; that case is treated as a parse failure rather than
crashing on .strip().
"""
from __future__ import annotations
import json
import os
import math
import re
import time
from typing import Optional

from groq import Groq

from ..tree.graph import AOGraph, GraphCycleError
from ..tree.serializer import serialize_frontier
from ..tree.node import ANDNode, canonicalize
from ..memory.tier1 import KnowledgeStore
from ..memory.tier2 import EpisodicStore
from ..operators.mol_context import molecular_context
from ..operators.sanitize_smiles import (
    sanitize_smiles, rdkit_parse_error, parse_error_hint, stereo_insensitive_canon,
    strip_spectator_ion_fragments,
)
from ..operators.verify import verify_step
from ..operators.template_apply import apply_template
from ..operators.disconnect import (
    DisconnectionError, apply_disconnection, atom_mapped_smiles,
    disconnection_from_step,
)
from ..reagents import REAGENT_FORMULAS, reagent_smiles_set
from .prompts import AblationFlags, build_system_prompt, build_user_prompt
from .resolve import resolve_reactants, resolve_species
from .smiles_corrector import correct_invalid_smiles

from dotenv import load_dotenv
load_dotenv()


# Ordered (needle, category) pairs — first substring match wins. Mirrors the
# rejection-reason strings verify_step/_integrate_steps produce verbatim, so
# categorization stays correct if those strings are ever reworded together.
_REJECTION_CATEGORIES = [
    ("invalid SMILES", "invalid_smiles"),
    ("unresolvable chemical name", "unresolvable_name"),
    ("invalid reactant SMILES", "invalid_smiles"),
    ("invalid product SMILES", "invalid_smiles"),
    ("reactant identical to product", "null_reaction"),
    ("atom count imbalance", "atom_count_imbalance"),
    ("incomplete coverage", "incomplete_coverage"),
    ("leaving-group budget", "leaving_group_budget"),
    ("no_corpus_precedent", "no_corpus_precedent"),
    ("cycle detected", "cycle"),
    ("duplicate reactant set", "duplicate_reactant_set"),
    ("product not in graph scope", "out_of_scope"),
    ("no reactants provided", "no_reactants"),
]


def _categorize_rejection(reason: str) -> str:
    for needle, category in _REJECTION_CATEGORIES:
        if needle in reason:
            return category
    return "other"


_FIXED_SEED = 42  # base seed; _expand() derives a per-call seed from this so
                  # run-to-run reproducibility is preserved (same call sequence
                  # -> same seeds) WITHOUT reusing the literal same seed on every
                  # retry of the same molecule. Reusing one constant seed across
                  # every call meant a stuck molecule's retries paired a
                  # near-identical prompt (only the rejection block grew) with
                  # identical RNG state, so at the low end of the temperature
                  # ramp (_compute_temperature) the model sampled the exact same
                  # completion call after call — observed directly in run logs as
                  # multi-call streaks of byte-identical "[exact repeat, dropped]"
                  # proposals that should have been broken up by re-sampling.


def _ucb_select(and_nodes: list[ANDNode], c: float = 1.0) -> Optional[ANDNode]:
    if not and_nodes:
        return None
    best, best_score = None, -float("inf")
    total_visits = sum(a.visits for a in and_nodes) or 1
    for a in and_nodes:
        exploit = a.value
        explore = c * math.sqrt(math.log(total_visits) / max(1, a.visits))
        score = exploit + explore
        if score > best_score:
            best_score, best = score, a
    return best


class RetroAgent:
    def __init__(
        self,
        building_blocks: set[str],
        memory: Optional[EpisodicStore] = None,
        knowledge: Optional[KnowledgeStore] = None,
        max_iterations: int = 50,
        llm_model: str = "llama-3.3-70b-versatile",
        branch_control: str = "ucb",
        flags: Optional[AblationFlags] = None,
        terminal_check: Optional[callable] = None,
        n_samples: int = 1,
        use_smiles_corrector: bool = False,
        chem_scorer: Optional[callable] = None,
        alpha: float = 1.0,
    ):
        """terminal_check, when given, overrides building_blocks/reagents as the
        stock-membership predicate for AOGraph (e.g. retro_mem.stock.in_stock_or_reagent
        via retro_mem.stock.get_terminal_check).

        n_samples: kept in the signature for call-site parity with the other
        backends, but Groq accepts only n=1 — it rejects anything higher with
        a 400 rather than silently capping, so self-consistency is simply not
        available here. Passing n_samples>1 raises immediately instead of
        letting a long benchmark run fail on its first completion call, which
        is how the equivalent Mistral-tier limitation originally surfaced (a
        full 20-target run in which every target errored out and zero real
        completions were obtained).

        use_smiles_corrector: when a proposed product/reactant SMILES fails
        to parse (and sanitize_smiles()'s fixed pattern table can't fix it),
        run it through smiles_corrector.correct_invalid_smiles() — a bounded
        LLM correct-then-verify loop (EMNLP 2025 "How to Make LLMs Generate
        100% Valid Molecules?", Algorithm 1) — before giving up on it.
        Off by default: it's an extra LLM call per invalid-SMILES failure,
        and per that paper's own findings, LLM self-correction narrows
        validity failures but is not a free win (it can drift from the
        originally intended molecule) — verify_step() still gates whatever
        it produces exactly as it would any other proposal, but this is
        deliberately opt-in rather than always-on.

        chem_scorer / alpha: passed straight through to AOGraph — a
        molecule -> [0,1] proximity-to-goal score and the weight it carries
        against the in-stock fraction. See AOGraph.evaluate_and_node and
        retro_mem.operators.similarity. Defaults (None / 1.0) reproduce the
        previous behaviour exactly; alpha MUST be < 1.0 for a scorer to have
        any effect."""
        self.building_blocks = building_blocks
        self.terminal_check = terminal_check
        self.chem_scorer = chem_scorer
        self.alpha = alpha
        self._reagent_smiles = reagent_smiles_set()
        self.memory = memory or EpisodicStore()
        self.knowledge = knowledge
        self.max_iterations = max_iterations
        self.llm_model = llm_model
        self.branch_control = branch_control
        if n_samples != 1:
            raise ValueError(
                f"loop_llama: Groq serves one completion per request; "
                f"n_samples={n_samples} would 400 on every call. Use the "
                f"Mistral backend for self-consistency, or leave n_samples=1."
            )
        self.n_samples = n_samples
        self.use_smiles_corrector = use_smiles_corrector
        self.flags = flags or AblationFlags()
        self._client = Groq(api_key=os.environ["GROQ_API_KEY"])
        self._system_prompt = build_system_prompt(self.flags)
        self.iteration_log: list[dict] = []
        self._failures: dict[str, list[dict]] = {}
        self._rejection_counts: dict[str, int] = {}
        self._exact_repeats = 0
        self._retractions = 0
        self._expand_calls: dict[str, int] = {}
        self._stale_limit = 5     # _expand() calls allowed per molecule before giving up.
                                   # Tried raising this to 8 to give stuck molecules more
                                   # rolls at high temperature (see git history) — measured
                                   # regression on a 20-target run (12/20 -> 8/20). max_iterations
                                   # is a FIXED per-target budget, so a higher per-molecule
                                   # ceiling doesn't add attempts, it just delays _exhausted()
                                   # from killing an unproductive branch and letting the parent
                                   # pivot to a different disconnection — costly when the model
                                   # has converged on a wrong idea rather than being one lucky
                                   # sample away (uspto_8 went from 4 iterations/solved to 36
                                   # iterations/unsolved re-trying the same broken disconnection).
                                   # Reverted; re-tune only alongside evidence from an isolated run.
        self._cycle_limit = 2     # cycle rejections allowed on one molecule before it
                                   # is retired outright — see _cycle_trapped. Set to 2
                                   # rather than 1 so a single unlucky proposal that
                                   # happens to name an ancestor still gets one more
                                   # try; a SECOND is evidence the molecule itself sits
                                   # in a topological trap rather than that the policy
                                   # guessed badly once.
        self._repeat_limit = 3    # raw exact-repeats allowed before giving up — safety
                                   # valve for a loop that never produces a new idea.
                                   # Was 6. Lowered after observing (2026-07-19/20
                                   # before/after run) that once temperature hits its
                                   # 0.7 cap AND a repeat has already occurred, further
                                   # calls at the same molecule still frequently
                                   # reproduce the identical completion (uspto_11:
                                   # repeated 5x total, 2 of them AFTER temperature
                                   # had already capped) — sampling diversity has a
                                   # ceiling lower than _repeat_limit=6 assumed, so
                                   # calls 4-6 were mostly wasted budget that could
                                   # instead let the parent OR-node pivot to a
                                   # different disconnection sooner (see solve()'s
                                   # [budget fallback] path, which is exactly the
                                   # mechanism that let uspto_3/7/11/16 solve under
                                   # the OLDER, less temperature-aggressive ramp).
        self._last_call_time = 0.0
        self._min_call_interval = 0.0  # ratchets up on 429s (see _expand) so
                                        # later calls in the same run stop
                                        # re-triggering the same rate limit
                                        # immediately after a backoff wait.

    def _compute_temperature(self, mol_canon: str, base: float = 0.3) -> float:
        """Base temperature plus a small bump per prior _expand() CALL for
        this molecule (not per failure — see _exhausted for why that
        distinction matters with n_samples>1). Escalating per call keeps
        the ramp identical regardless of n_samples: with n_samples>1 a single
        call can yield several failures at once, so scaling off failure count
        would reach the 0.7 ceiling in far fewer calls than n_samples=1 does,
        cutting how many higher-temperature attempts a stuck molecule
        actually gets before the search gives up on it.

        A separate, larger bump is added per EXACT repeat observed so far
        (raw or resolved-set — see the two "[exact repeat, dropped]" sites in
        _integrate_steps). A repeat is direct evidence that the current
        temperature was too low to escape the model's top-of-distribution
        completion for this prompt; ramping only per-call left a molecule
        that repeats early stuck near the 0.3 base for several more calls
        before the gentle per-call ramp caught up, which is exactly the
        streak-of-identical-proposals pattern seen in run logs."""
        n = self._expand_calls.get(mol_canon, 0)
        n_repeats = sum(f.get("repeats", 0) for f in self._failures.get(mol_canon, []))
        return min(base + 0.1 * n + 0.1 * n_repeats, 0.7)

    def _exhausted(self, canon: str) -> bool:
        """True once a molecule should be abandoned: either it has been
        given _stale_limit _expand() CALLS (escalation checkpoints) without
        solving, or the model has exact-repeated a prior proposal
        _repeat_limit times without producing anything new.

        Gating on calls-made rather than distinct-failure count matters once
        n_samples>1: _integrate_steps admits every candidate from every
        choice in a single response, so one call can add up to n_samples
        distinct failures at once. Counting distinct failures against
        _stale_limit would let a molecule exhaust its budget in far fewer
        calls than n_samples=1 needs for the same limit — silently skipping
        most of the temperature-escalation ramp (see _compute_temperature)
        instead of giving the molecule _stale_limit real chances at rising
        temperature. Repeats are still counted directly (not per-call): a
        repeat is zero new information regardless of how many calls it took
        to arrive, so it should count the same way no matter how it's batched."""
        if self._expand_calls.get(canon, 0) >= self._stale_limit:
            return True
        if self._cycle_trapped(canon):
            return True
        return self._repeat_exhausted(canon)

    def _cycle_trapped(self, canon: str) -> bool:
        """True once a molecule has collected _cycle_limit cycle rejections.

        A cycle means the reactant is topologically forbidden for this product
        no matter what reagent is paired with it, so re-sampling cannot escape
        — unlike a coverage or SMILES failure, there is nothing for the policy
        to fix. It arises when a template graft installs a functional-group
        interconversion in the direction that re-adds what the parent just
        removed (observed on paroutes_n1_1: a graft proposed target -> its own
        methyl ester, and the only sensible disconnection of that ester is back
        to the acid, which is now an ancestor). The policy is right and the
        graph says no, so it repeats until the repeat guard kills it — several
        wasted calls to reach an outcome that was determined at the first
        rejection.

        The escape is retracting the node, not re-prompting it: see solve(),
        where this triggers kill_or_node so the PARENT gets to pick a
        different disconnection."""
        cycles = sum(
            1 for f in self._failures.get(canon, [])
            if _categorize_rejection(f["reason"]) == "cycle"
        )
        return cycles >= self._cycle_limit

    def _repeat_exhausted(self, canon: str) -> bool:
        """True if a molecule has purely repeated itself past _repeat_limit
        — the one exhaustion condition that stays valid even when solve()
        falls back past the normal per-molecule call cap (see the
        [budget fallback] comment there): a molecule that only ever
        regurgitates an already-rejected idea gains nothing from more
        budget, no matter how much remains."""
        total_repeats = sum(
            f.get("repeats", 0) for f in self._failures.get(canon, [])
        )
        return total_repeats >= self._repeat_limit

    def solve(self, target_smiles: str) -> dict:
        self._failures = {}   # per-target: failures from a previous call must not bleed in
        self._rejection_counts = {}
        self._exact_repeats = 0
        self._retractions = 0
        self._expand_calls = {}
        graph = AOGraph(target_smiles, self.building_blocks,
                        reagents=self._reagent_smiles,
                        terminal_check=self.terminal_check,
                        alpha=self.alpha,
                        chem_scorer=self.chem_scorer)
        if graph.is_solved():
            return {"solved": True, "iterations": 0, "graph": graph, "route": [],
                    "memory_metrics": self.memory.metrics(),
                    "rejection_counts": dict(self._rejection_counts),
                    "exact_repeats": self._exact_repeats,
                    "retractions": self._retractions}

        self._expand(graph, target_smiles)

        for iteration in range(self.max_iterations):
            if graph.is_solved():
                break

            # Retire cycle-trapped molecules before selection, so the budget
            # goes to the parent's alternative disconnections instead of being
            # spent re-prompting a node whose correct answer the graph forbids
            # (see _cycle_trapped). Done here rather than inside the rejection
            # handler because killing an OR node mid-integration would
            # invalidate the AND-node bookkeeping _integrate_steps is holding.
            for or_node in list(graph.unsolved_or_nodes()):
                if self._cycle_trapped(or_node.canon) and not graph.is_or_dead(or_node.canon):
                    print(f"  [cycle-trapped] retiring {or_node.canon} — "
                          f"{self._cycle_limit} cycle rejections, re-prompting "
                          f"cannot escape a topological dead end")
                    graph.kill_or_node(or_node.canon)

            expandable = graph.expandable_and_nodes()
            selected = _ucb_select(expandable) if expandable else None

            if selected is None:
                all_unsolved = graph.unsolved_or_nodes()
                unsolved = [n for n in all_unsolved if not self._exhausted(n.canon)]
                if not unsolved:
                    # [budget fallback] Every live molecule has hit the
                    # per-molecule call cap (_stale_limit), but the target's
                    # overall max_iterations budget isn't spent yet. AOT*
                    # (arXiv:2509.20988) has no per-molecule retry ceiling at
                    # all — it relies solely on the global search budget,
                    # which is a real part of why it out-explores a tighter
                    # per-node cap. Keep spending the remaining budget on the
                    # least-tried still-live molecule instead of forfeiting
                    # the target outright the moment one molecule's short
                    # retry cap is reached. Only the repeat guard still
                    # applies here: re-sampling an exact repeat gains nothing
                    # regardless of how much budget remains.
                    unsolved = [n for n in all_unsolved
                                if not self._repeat_exhausted(n.canon)]
                    if not unsolved:
                        print("  [stuck] all unsolved molecules exceeded failure limit")
                        break
                mol = min(unsolved, key=lambda n: self._expand_calls.get(n.canon, 0))
                self._expand(graph, mol.canon)
            else:
                reactants = [r for r in selected.unsolved_reactants()
                             if not self._exhausted(r.canon)]
                if not reactants:
                    # Every reactant of this AND-node has exhausted its retry
                    # budget — retire the branch (kill_or_node cascades: the
                    # reactant dies, this AND-node dies with it) so the parent
                    # product can get a fresh disconnection instead of this
                    # dead-end crowding out expandable_and_nodes() forever.
                    for r in selected.unsolved_reactants():
                        graph.kill_or_node(r.canon)
                    selected.visits += 1
                    continue
                target_mol = min(reactants, key=lambda n: n.visits)
                self._expand(graph, target_mol.canon)
                selected.visits += 1

            self.iteration_log.append({
                "iteration": iteration + 1,
                **graph.stats(),
            })

        route: list[dict] = []
        if graph.is_solved():
            route = graph.extract_route()
            self._write_solved_memory(graph, route)

        return {
            "solved": graph.is_solved(),
            "iterations": len(self.iteration_log),
            "graph": graph,
            "route": route,
            "memory_metrics": self.memory.metrics(),
            "rejection_counts": dict(self._rejection_counts),
            "exact_repeats": self._exact_repeats,
            "retractions": self._retractions,
        }

    def _write_solved_memory(self, graph: AOGraph, route: list[dict]) -> None:
        """Persist a newly solved graph to tier-2.

        Subtree mode (flags.subtree_memory) admits one entry per solved OR
        node reachable from the route — the full route rooted at the target,
        plus every solved intermediate on its own — so a precedent for a
        sub-molecule is retrievable even when it wasn't the search target.
        Reaction mode (default) keeps the existing per-step mark_solved."""
        if self.flags.subtree_memory:
            roots = {step["product"] for step in route} | {graph.root.canon}
            for root in roots:
                subtree_steps = graph.extract_subtree(root)
                if subtree_steps:
                    self.memory.admit_subtree(
                        root_smiles=root,
                        steps=subtree_steps,
                        source_target=graph.root.canon,
                    )
        else:
            for step in route:
                self.memory.mark_solved(step["product"], step["reactants"])

    def _record_failure(self, product_canon: str, reactants: list[str], reason: str):
        if product_canon not in self._failures:
            self._failures[product_canon] = []
        self._failures[product_canon].append({"reactants": reactants, "reason": reason})
        category = _categorize_rejection(reason)
        self._rejection_counts[category] = self._rejection_counts.get(category, 0) + 1
        print(f"  [rejected] {product_canon} >> {reactants}  — {reason}")

    def _expand(self, graph: AOGraph, molecule_smiles: str) -> None:
        mol_canon = canonicalize(molecule_smiles) or molecule_smiles
        mol_ctx = molecular_context(molecule_smiles)

        knowledge_hits = []
        if self.knowledge:
            knowledge_hits = self.knowledge.retrieve(
                molecule_smiles, top_k=3, min_similarity=0.5, rerank_pool=10,
            )

        # Template-derived candidates: a RetroRules hit's SMARTS is real,
        # atom-mapped chemistry, not just an exemplar to imitate. Run it
        # against this molecule directly — any match is atom-balanced by
        # construction, sidestepping the invalid-SMILES/incomplete-coverage
        # failure modes an LLM-generated proposal is prone to.
        #
        # Searched separately from knowledge_hits above, with a much wider
        # net (top_k=8, min_similarity=0.3 vs 3/0.5): a template that fails
        # to apply or fails verify_step costs nothing (verify_step is the
        # safety net either way), so there's no reason to limit template
        # mining to the same tight, high-precision slice that's right for
        # the LLM's RAG context — that one stays narrow on purpose so the
        # prompt isn't diluted with noisy few-shot examples.
        template_hits = []
        if self.knowledge:
            template_hits = self.knowledge.retrieve(
                molecule_smiles, top_k=8, min_similarity=0.3, rerank_pool=25,
                source="retrorules",
            )

        template_steps = []
        for hit in template_hits:
            smarts = hit.get("template_smarts", "")
            if not smarts:
                continue
            for reactants in apply_template(smarts, molecule_smiles):
                template_steps.append({
                    "product": molecule_smiles,
                    "reactants": reactants,
                    "reagents": [],
                })
                print(f"  [template-proposal] {molecule_smiles} >> {reactants}")

        # Exact-match grafting: if a corpus record's product is the EXACT
        # same molecule as the one being expanded (not just similar), that
        # record's own reactant SMILES are a real, already-valid
        # disconnection for THIS molecule — no LLM generation, and no SMARTS
        # template needed either. This is the one case template_steps above
        # can never cover: an ord/uspto-sourced hit carries no
        # template_smarts (only retrorules hits do), so without this its
        # exact precedent would only ever be shown as RAG context, never
        # usable as a candidate in its own right. Checked against both hit
        # lists gathered above — no extra retrieval call.
        graft_steps = []
        seen_graft_sets: set[frozenset] = set()
        for hit in knowledge_hits + template_hits:
            if canonicalize(hit.get("product", "")) != mol_canon:
                continue
            reactants = hit.get("reactants", [])
            key = frozenset(reactants)
            if not reactants or key in seen_graft_sets:
                continue
            seen_graft_sets.add(key)
            graft_steps.append({
                "product": molecule_smiles,
                "reactants": reactants,
                "reagents": [],
            })
            print(f"  [exact-match graft] {molecule_smiles} >> {reactants}  "
                  f"(source={hit.get('source')})")

        # Integrate grounded (template + graft) candidates immediately rather
        # than folding them into combined_steps below — the LLM call further
        # down has two early-return paths (parse/rate-limit failure) that
        # would otherwise silently drop these along with the failed call,
        # even though they never depended on the LLM succeeding.
        grounded_accepted = 0
        grounded_steps = template_steps + graft_steps
        if grounded_steps:
            grounded_accepted = self._integrate_steps(graph, grounded_steps)

        if grounded_accepted > 0:
            # A template- or exact-match-derived, already-valid disconnection
            # landed in the graph for this molecule this call — skip the
            # free-form LLM proposal entirely rather than asking it to
            # (possibly-hallucinated) propose something for a node that's
            # already covered. Saves tokens and removes hallucination surface
            # exactly where a grounded alternative exists. Not a dead end for
            # exploration diversity: a later UCB revisit re-runs this same
            # template/graft search, which now yields only duplicate reactant
            # sets (rejected as such by add_and_node) and so falls through to
            # the LLM on that visit instead. _expand_calls is deliberately NOT
            # incremented on this path — it tracks LLM attempts specifically,
            # for the temperature ramp and _stale_limit/_exhausted() checks.
            print(f"  [grounded-only] {molecule_smiles}: {grounded_accepted} "
                  f"template/exact-match step(s) accepted, skipping LLM call")
            return

        memory_hits = self.memory.retrieve(molecule_smiles, top_k=3)

        tree_state = serialize_frontier(graph)
        # Temperature reads the count of PRIOR calls, then this call is
        # recorded — so the escalation ramp (_compute_temperature) and the
        # exhaustion check (_exhausted) both see calls-made in lockstep.
        temperature = self._compute_temperature(mol_canon)
        self._expand_calls[mol_canon] = self._expand_calls.get(mol_canon, 0) + 1
        ancestor_path = graph.ancestor_path(mol_canon)
        prompt = build_user_prompt(
            tree_state, mol_ctx, knowledge_hits, memory_hits,
            failures=self._failures, flags=self.flags,
            molecule_canon=mol_canon,
            molecule_mapped=atom_mapped_smiles(mol_canon),
            ancestor_path=ancestor_path,
            # Ancestors are excluded from the reuse list, not just from the
            # chain: an ancestor OR-node can be solved via a SIBLING
            # disconnection while this branch is still open, and listing it as
            # "already available" would recommend exactly the reactant the
            # cycle rule forbids two paragraphs earlier.
            available=graph.available_molecules(exclude=set(ancestor_path) | {mol_canon}),
        )

        # Deterministic per-(molecule, call) seed — see _FIXED_SEED comment.
        # self._expand_calls[mol_canon] was just incremented above to reflect
        # THIS call, so this is stable across a run for a given call sequence.
        call_seed = _FIXED_SEED + self._expand_calls[mol_canon]

        # Self-throttle: if a recent 429 forced a backoff, keep a minimum gap
        # before the NEXT call too, instead of resetting to full speed and
        # immediately re-triggering the same limit.
        elapsed = time.time() - self._last_call_time
        if elapsed < self._min_call_interval:
            time.sleep(self._min_call_interval - elapsed)

        for attempt in range(5):
            try:
                # No n= : Groq serves one completion per request (see
                # __init__, which rejects n_samples>1 up front), so unlike the
                # other backends there is no conditional to make here.
                response = self._client.chat.completions.create(
                    model=self.llm_model,
                    max_tokens=2048,
                    temperature=temperature,
                    seed=call_seed,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": self._system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                )
                self._last_call_time = time.time()
                break
            except Exception as e:
                if "429" in str(e) or "rate" in str(e).lower():
                    # 60s base, not loop_mistral.py's 30s: Groq's free-tier
                    # limits are per-MINUTE request/token windows, so a 30s
                    # wait lands back inside the same window that just
                    # rejected the call and spends a retry to learn nothing.
                    wait = 60 * (attempt + 1)
                    print(f"  [rate limit] waiting {wait}s...")
                    time.sleep(wait)
                    self._min_call_interval = min(self._min_call_interval + 10, 60)
                    self._last_call_time = time.time()
                else:
                    print(f"  [LLM error] {e}")
                    return
        else:
            print("  [LLM error] rate limit exceeded after 5 retries")
            return

        # Self-consistency: gather every candidate's steps into one combined
        # list. _integrate_steps already verifies/records each entry
        # independently and admits every one that passes (AOGraph supports
        # multiple AND-node children per OR-node, picked via UCB) — so this
        # needs no separate "choose the best candidate" logic. One bad
        # candidate no longer costs a full retry round-trip when another
        # candidate in the same call would have worked.
        combined_steps: list[dict] = []
        retraction_reason: Optional[str] = None
        for choice in response.choices:
            raw = choice.message.content
            if raw is None:
                # A completion truncated at max_tokens can come back with
                # `.content` unset. loop_mistral.py never has to handle this;
                # here it must not crash on .strip(), so treat it exactly like
                # a parse failure — no steps, no retraction, molecule stays on
                # the frontier for another call.
                print("  [parse error] empty completion (max_tokens exhausted)")
                continue
            raw = raw.strip()
            try:
                raw_clean = re.sub(r"```json|```", "", raw).strip()
                match = re.search(r'\{.*\}', raw_clean, re.DOTALL)
                if not match:
                    print(f"  [parse error] no JSON found in: {raw_clean[:100]}")
                    continue
                data = json.loads(match.group())
            except json.JSONDecodeError:
                print(f"  [parse error] could not parse LLM response")
                continue
            if not self.flags.no_retraction and data.get("unsynthesizable"):
                # Noted, not acted on until every choice has been read. Groq
                # returns a single choice today, so the loop has one pass — but
                # the rule that a real disconnection beats a retraction is kept
                # identical to the other backends rather than short-circuited
                # on a serving detail that could change.
                retraction_reason = (
                    str(data.get("rationale", "")).strip() or "no reason given"
                )
            for step in data.get("steps", []):
                print(f"  [proposal] {step.get('product')} >> {step.get('reactants')}")
                combined_steps.append(step)

        if retraction_reason is not None and not combined_steps:
            self._retract(graph, mol_canon, retraction_reason)
            return

        self._integrate_steps(graph, combined_steps)

    def _retract(self, graph: AOGraph, mol_canon: str, reason: str) -> None:
        """Act on the policy's "this molecule should not exist" verdict.

        Retirement, not rejection: nothing was proposed to reject. kill_or_node
        marks the molecule dead, which kills every AND node consuming it and,
        if that leaves a product with no live disconnection, cascades upward —
        exactly the unwind an artifact branch wants, since every step below the
        bad disconnection was built on it. The root is exempt inside
        kill_or_node, so the cascade bottoms out by handing the target back for
        a different disconnection rather than forfeiting it.

        Refusals are reported rather than silently swallowed: kill_or_node
        no-ops on the root, on terminals and on already-solved nodes, and a
        retraction that quietly did nothing would otherwise look identical in
        the log to one that unwound half the graph.
        """
        if mol_canon == graph.root.canon:
            print(f"  [retraction refused] {mol_canon} is the target — it must be "
                  f"disconnected, not retracted")
            return
        if graph.is_terminal(mol_canon):
            print(f"  [retraction refused] {mol_canon} is purchasable")
            return

        graph.kill_or_node(mol_canon)
        if graph.is_or_dead(mol_canon):
            self._retractions += 1
            print(f"  [retracted] {mol_canon} — {reason}")
        else:
            print(f"  [retraction refused] {mol_canon} — {reason}")

    def _is_reagent(self, canon_smiles: str) -> bool:
        """Check if a resolved SMILES is a known reagent (not a structural reactant)."""
        return canon_smiles in self._reagent_smiles

    def _call_llm_for_correction(self, system_prompt: str, user_prompt: str) -> str:
        """Small, bounded auxiliary call used only by the SMILES post-hoc
        corrector (agent/smiles_corrector.py) — separate from the main
        disconnection-proposal call in _expand(), with its own low
        token/temperature budget since this is a narrow syntax-repair task,
        not creative search. Shares _last_call_time/_min_call_interval with
        _expand() so it can't trip the same rate limit independently."""
        elapsed = time.time() - self._last_call_time
        if elapsed < self._min_call_interval:
            time.sleep(self._min_call_interval - elapsed)
        for attempt in range(3):
            try:
                response = self._client.chat.completions.create(
                    model=self.llm_model,
                    max_tokens=256,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                self._last_call_time = time.time()
                content = response.choices[0].message.content
                return content.strip() if content else ""
            except Exception as e:
                if "429" in str(e) or "rate" in str(e).lower():
                    wait = 15 * (attempt + 1)
                    print(f"  [corrector rate limit] waiting {wait}s...")
                    time.sleep(wait)
                    # Ceiling matches _expand's (60s, not loop_mistral.py's
                    # 30s). min() against the lower value would RESET a throttle
                    # the main loop had already ratcheted past — the shared
                    # field has to agree on its maximum from both writers.
                    self._min_call_interval = min(self._min_call_interval + 5, 60)
                    self._last_call_time = time.time()
                else:
                    raise
        raise RuntimeError("corrector: rate limit exceeded after retries")

    def _integrate_steps(self, graph: AOGraph, steps: list[dict]) -> int:
        """Returns the number of steps that became GENUINELY NEW AND-nodes —
        passed verify_step, weren't a duplicate/cycle, and weren't merely a
        revival of an already-tried-then-died disconnection (see graph.py's
        add_and_node) — callers use this to tell "proposed" from "actual new
        progress" (see _expand()'s grounded-only short-circuit; counting
        revivals here would let a molecule whose only viable disconnection
        keeps dying downstream loop forever without ever reaching the LLM)."""
        mode = self.flags.name_vs_smiles
        accepted = 0

        for step in steps:
            product = step.get("product", "")
            raw_reactants = step.get("reactants", [])
            raw_reagents = step.get("reagents", [])

            # --- Bond-indexed disconnection (preferred path) ---
            # Derive the reactants with RDKit from the bond the policy named,
            # instead of trusting it to retype the untouched scaffold — the
            # single biggest source of rejections (see operators/disconnect.py).
            # Indices are numbered against the CANONICAL product, which is what
            # atom_mapped_smiles() was built from in _expand(), so resolve the
            # product first and only then cut.
            spec = (
                None if self.flags.no_bond_disconnection
                else disconnection_from_step(step)
            )
            if spec is not None:
                mapped_product = sanitize_smiles(product)
                mapped_canon = canonicalize(mapped_product)
                if mapped_canon is None:
                    print(f"  [skip] invalid product SMILES: {product}")
                    continue
                bonds, caps = spec
                try:
                    derived = apply_disconnection(mapped_canon, bonds, caps)
                except DisconnectionError as exc:
                    # A bad bond spec is a real failure of this proposal and
                    # must consume a failure slot like any other, or the
                    # policy can re-emit it forever. Keyed on the bond spec so
                    # the repeat guard recognizes a resubmitted identical one.
                    self._record_failure(
                        mapped_canon, [f"bonds={bonds} caps={caps}"],
                        f"invalid disconnection spec: {exc}",
                    )
                    continue
                print(f"  [bond-disconnection] {mapped_canon} "
                      f"break={bonds} caps={caps} >> {derived}")
                raw_reactants = derived

            if not product or not raw_reactants:
                continue

            product = sanitize_smiles(product)
            product_canon = canonicalize(product)
            if product_canon is None and self.use_smiles_corrector:
                corrected = correct_invalid_smiles(
                    product, self._call_llm_for_correction,
                    context=f"Product of a retrosynthetic disconnection (target: {graph.root.canon})",
                )
                if corrected is not None:
                    print(f"  [corrected product SMILES] {product!r} -> {corrected!r}")
                    product = corrected
                    product_canon = corrected
            if product_canon is None:
                print(f"  [skip] invalid product SMILES: {product}")
                continue

            # --- Exact-repeat guard on the RAW proposal, before resolution ---
            # A malformed/unresolvable reactant string never reaches the
            # resolved-set guard below (it `continue`s out first), so a model
            # that re-proposes the identical bad SMILES burns a fresh failure
            # slot every time instead of being recognized as a repeat. Catch
            # that here by comparing raw strings directly.
            raw_key = frozenset(r.strip() for r in raw_reactants)
            prior_raw_sets = {
                frozenset(str(r).strip() for r in f["reactants"])
                for f in self._failures.get(product_canon, [])
            }
            if raw_key in prior_raw_sets:
                print(f"  [exact repeat, dropped] {product_canon} >> {raw_reactants}")
                self._exact_repeats += 1
                for f in self._failures.get(product_canon, []):
                    if frozenset(str(r).strip() for r in f["reactants"]) == raw_key:
                        f["repeats"] = f.get("repeats", 0) + 1
                continue

            # --- Resolve reactants (structural precursors) ---
            resolved, failed = resolve_reactants(raw_reactants, mode=mode)
            if failed:
                # Check: are the "failed" reactants actually reagents the model
                # put in the wrong list?  Reclassify them silently.
                still_failed = []
                for f in failed:
                    canon = resolve_species(f)
                    if canon is not None and self._is_reagent(canon):
                        raw_reagents.append(f)
                        print(f"  [reclassify] '{f}' moved from reactants to reagents")
                    else:
                        still_failed.append(f)

                if still_failed and self.use_smiles_corrector and mode == "smiles":
                    # Only for genuine SMILES-syntax failures (mode=="smiles"
                    # means the model was asked for SMILES, so a resolution
                    # failure here is RDKit rejecting the string outright —
                    # not a name-lookup miss, which correct_invalid_smiles()
                    # has nothing to do with).
                    still_broken = []
                    for f in still_failed:
                        corrected = correct_invalid_smiles(
                            f, self._call_llm_for_correction,
                            context=f"Reactant for disconnection of {product_canon}",
                        )
                        if corrected is not None:
                            print(f"  [corrected reactant SMILES] {f!r} -> {corrected!r}")
                            resolved.append(corrected)
                        else:
                            still_broken.append(f)
                    still_failed = still_broken

                if still_failed:
                    # Mode-specific diagnosis: in "smiles" mode the model was told
                    # to emit SMILES, so a resolution failure IS an invalid-SMILES
                    # syntax error (RDKit couldn't parse it) — say so explicitly
                    # rather than "unresolvable", which reads like an unknown-
                    # chemical problem and gives the model nothing to fix.
                    if mode == "smiles":
                        detail = (
                            "invalid SMILES — RDKit could not parse (check valence, "
                            "explicit hydrogens, and bracket-atom syntax): "
                            f"{', '.join(still_failed)}"
                        )
                        # Append RDKit's own parse error per string so the
                        # policy sees WHAT broke (unclosed ring, bad valence,
                        # ...) instead of only the generic hint above.
                        parse_errors = [
                            (s, err) for s in still_failed
                            if (err := rdkit_parse_error(s))
                        ]
                        if parse_errors:
                            detail += "  [" + "; ".join(
                                f"{s!r}: {err}" for s, err in parse_errors
                            ) + "]"
                            # Class-specific correction instruction, deduped —
                            # the raw RDKit error alone wasn't enough to stop
                            # the model re-submitting the identical string.
                            hints = []
                            for _, err in parse_errors:
                                hint = parse_error_hint(err)
                                if hint and hint not in hints:
                                    hints.append(hint)
                            if hints:
                                detail += "  FIX: " + " ".join(hints)
                    else:
                        detail = (
                            "unresolvable chemical name (name lookup failed): "
                            f"{', '.join(still_failed)}"
                        )
                    self._record_failure(product_canon, raw_reactants, detail)
                    continue

            # Drop a stray dot-glued counterion (e.g. 'Ar-Cl.[Cl-]') from any
            # reactant that also has a substantive fragment — see docstring
            # for why this composite would otherwise become a permanent,
            # unwinnable graph node.
            resolved = [strip_spectator_ion_fragments(r) for r in resolved]

            # --- Resolve reagents (logged but never gated on) ---
            resolved_reagents = []
            for rg in raw_reagents:
                canon = resolve_species(rg)
                if canon is not None:
                    resolved_reagents.append(canon)
                else:
                    resolved_reagents.append(rg)
            if resolved_reagents:
                print(f"  [reagents] {resolved_reagents}")

            # --- Exact-repeat guard: drop before verify if already known-failed ---
            resolved_set = frozenset(resolved)
            prior_sets = {
                frozenset(f["reactants"])
                for f in self._failures.get(product_canon, [])
            }
            if resolved_set in prior_sets:
                print(f"  [exact repeat, dropped] {product_canon} >> {resolved}")
                self._exact_repeats += 1
                for f in self._failures.get(product_canon, []):
                    if frozenset(f["reactants"]) == resolved_set:
                        f["repeats"] = f.get("repeats", 0) + 1
                continue

            # --- Near-repeat guard: same connectivity as a prior failure,
            # differing only in stereo descriptors (E/Z or chiral-center
            # notation jitter, not a new disconnection idea) ---
            stereo_free_set = frozenset(stereo_insensitive_canon(r) for r in resolved)
            prior_stereo_free_sets = {
                frozenset(stereo_insensitive_canon(r) for r in f["reactants"])
                for f in self._failures.get(product_canon, [])
            }
            if stereo_free_set in prior_stereo_free_sets:
                print(f"  [near-repeat (stereo variant), dropped] {product_canon} >> {resolved}")
                self._exact_repeats += 1
                for f in self._failures.get(product_canon, []):
                    if frozenset(stereo_insensitive_canon(r) for r in f["reactants"]) == stereo_free_set:
                        f["repeats"] = f.get("repeats", 0) + 1
                continue

            # --- Verify only reactants (reagents excluded from atom balance) ---
            ok, reason, reactants = verify_step(
                product_canon, resolved, knowledge=self.knowledge
            )
            if not ok:
                self._record_failure(product_canon, resolved, reason)
                continue

            rxn_smiles = f"{product_canon}>>{'.'.join(reactants)}"

            try:
                parent_or = graph.get_or_create_or(product_canon)
            except ValueError:
                self._record_failure(product_canon, reactants, "product not in graph scope")
                continue

            # Snapshot which reactants are dead BEFORE add_and_node — it may
            # revive them (see graph.py) if this disconnection reaches them
            # again via a fresh/different parent path. Our OWN call-budget
            # bookkeeping (_expand_calls) is a separate ledger the graph
            # can't see or reset; without clearing it here, a revived-in-the-
            # graph molecule would still read as _exhausted() on this side
            # and get filtered right back out, silently reproducing the same
            # stuck loop the graph-level revival was meant to fix.
            was_dead = [r for r in reactants if graph.is_or_dead(r)]

            # Snapshot existing reactant-sets BEFORE add_and_node too — it may
            # return a REVIVED dead-but-previously-accepted AND-node rather
            # than a genuinely new one (see graph.py's add_and_node). Without
            # this, `accepted` can't tell "new ground" from "the exact same
            # dead end resurrected" — and the caller (_expand's grounded-only
            # LLM short-circuit) needs that distinction: if a molecule's only
            # viable disconnection keeps dying downstream and getting
            # revived, counting the revival as "accepted" makes the search
            # skip the LLM and re-graft that same dead disconnection forever,
            # never trying anything else.
            pre_existing_sets = {
                frozenset(c.canon for c in existing.children)
                for existing in parent_or.children
            }

            try:
                and_node = graph.add_and_node(parent_or, rxn_smiles, reactants)
            except GraphCycleError as e:
                self._record_failure(product_canon, reactants, f"cycle detected: {e}")
                continue
            if and_node is None:
                self._record_failure(product_canon, reactants, "duplicate reactant set already tried for this product")
                continue

            for canon in was_dead:
                self._expand_calls.pop(canon, None)

            graph.backpropagate(and_node)
            is_revival = frozenset(c.canon for c in and_node.children) in pre_existing_sets
            if not is_revival:
                accepted += 1

            if not self.flags.subtree_memory:
                self.memory.admit(
                    product_smiles=product_canon,
                    reactant_smiles=reactants,
                    source_target=graph.root.canon,
                )

        return accepted
