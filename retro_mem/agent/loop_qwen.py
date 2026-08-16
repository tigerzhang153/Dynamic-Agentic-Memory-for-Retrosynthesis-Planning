"""
LLM policy — Qwen backend (DashScope international compatible-mode endpoint).
Uses shared prompts.py assembler and resolve.py for reactant resolution.

A near-exact port of loop_mistral.py's RetroAgent onto an OpenAI-compatible
client pointed at DashScope instead of the Mistral SDK — every downstream
mechanism (verify-gate integration, rejection categorization, temperature
escalation, exact-repeat/near-repeat guards, PaRoutes terminal_check
support, the SMILES post-hoc corrector) is unchanged. Only the client
construction and the two raw completion-call sites differ, both because the
SDK differs (openai vs mistralai) and because Qwen3 reasoning models spend
a large fraction of their completion-token budget on internal
<reasoning_content> BEFORE emitting the visible JSON body (~71% of
completion tokens on a trivial smoke-test prompt, measured on qwen3.8-max)
— a paroutes-eval run at max_iterations=50 took 3+ hours to clear a single
target with this on. Both completion-call sites pass
extra_body={"enable_thinking": False} to skip that phase; max_tokens stays
raised above loop_mistral.py's 2048 as headroom, not because it's needed by
reasoning anymore. response_format's json_object mode already keeps
reasoning_content out of `.content` — no extra parsing needed there.

NOTE: not every DashScope Qwen3 model accepts enable_thinking=False.
qwen3.8-2.4t-a95b (tried as a default here briefly) rejects it outright —
400s with "InvalidParameter: The value of the enable_thinking parameter is
restricted to True" — i.e. thinking is mandatory on that model/tier, which
brings the full reasoning-overhead cost back. qwen3.7-plus and qwen3.8-max
both confirmed to accept the False value (qwen3.7-plus verified directly
against the live endpoint). If you swap llm_model to something else,
confirm it accepts enable_thinking=False before assuming this call shape
still applies — the API's 400 is unambiguous, not silently ignored.
"""
from __future__ import annotations
import json
import os
import math
import re
import time
from typing import Optional

from openai import OpenAI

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

DASHSCOPE_INTL_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"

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


_FIXED_SEED = 42  # see loop_mistral.py's identical constant — base seed;
                   # _expand() derives a per-call seed from this so
                   # run-to-run reproducibility is preserved (same call
                   # sequence -> same seeds) WITHOUT reusing the literal
                   # same seed on every retry of the same molecule.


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
        llm_model: str = "qwen3.7-plus",
        branch_control: str = "ucb",
        flags: Optional[AblationFlags] = None,
        terminal_check: Optional[callable] = None,
        n_samples: int = 1,
        use_smiles_corrector: bool = False,
        max_tokens: int = 6144,
        chem_scorer: Optional[callable] = None,
        alpha: float = 1.0,
    ):
        """terminal_check, when given, overrides building_blocks/reagents as the
        stock-membership predicate for AOGraph (e.g. retro_mem.stock.in_stock_or_reagent
        via retro_mem.stock.get_terminal_check).

        n_samples: completions requested per LLM call (self-consistency).
        Defaults to 1 — parity with loop_mistral.py's default; DashScope's
        n>1 support for this account/model hasn't been confirmed, so this
        stays conservative until verified. Only raise if confirmed to work.

        max_tokens: 6144 by default (vs loop_mistral.py's 2048) — extra
        headroom for this backend. The default model, qwen3.7-plus, is a
        Qwen3 reasoning model that, left to its default, spends a large
        share of its completion budget on internal reasoning_content before
        the visible JSON body (measured ~71% on a trivial prompt, on
        qwen3.8-max); both completion-call sites disable that via
        extra_body={"enable_thinking": False} (see module docstring — a
        paroutes-eval run took 3+ hours per target with thinking on), so
        this headroom is no longer load-bearing against truncation, just
        conservative. NOT every Qwen3 model on DashScope accepts
        enable_thinking=False — see module docstring's NOTE before changing
        llm_model to something untested.

        use_smiles_corrector: see loop_mistral.py's identical parameter —
        unchanged behavior, just routed through this backend's client.

        chem_scorer / alpha: see loop_mistral.py's identical parameters —
        passed straight through to AOGraph unchanged."""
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
        self.n_samples = n_samples
        self.use_smiles_corrector = use_smiles_corrector
        self.max_tokens = max_tokens
        self.flags = flags or AblationFlags()
        self._client = OpenAI(
            base_url=DASHSCOPE_INTL_BASE_URL,
            api_key=os.environ["QWEN_API"],
        )
        self._system_prompt = build_system_prompt(self.flags)
        self.iteration_log: list[dict] = []
        self._failures: dict[str, list[dict]] = {}
        self._rejection_counts: dict[str, int] = {}
        self._exact_repeats = 0
        self._retractions = 0
        self._expand_calls: dict[str, int] = {}
        self._stale_limit = 5     # see loop_mistral.py's identical field for
                                   # the tuning history behind this value —
                                   # kept in sync rather than re-tuned blind.
        self._cycle_limit = 2     # see loop_mistral.py's identical field.
        self._repeat_limit = 3    # see loop_mistral.py's identical field.
        self._last_call_time = 0.0
        self._min_call_interval = 0.0  # ratchets up on 429s (see _expand) so
                                        # later calls in the same run stop
                                        # re-triggering the same rate limit
                                        # immediately after a backoff wait.

    def _compute_temperature(self, mol_canon: str, base: float = 0.3) -> float:
        """See loop_mistral.py's identical method for the full rationale —
        unchanged: base + per-call ramp + larger per-repeat bump, capped at 0.7."""
        n = self._expand_calls.get(mol_canon, 0)
        n_repeats = sum(f.get("repeats", 0) for f in self._failures.get(mol_canon, []))
        return min(base + 0.1 * n + 0.1 * n_repeats, 0.7)

    def _exhausted(self, canon: str) -> bool:
        """See loop_mistral.py's identical method."""
        if self._expand_calls.get(canon, 0) >= self._stale_limit:
            return True
        if self._cycle_trapped(canon):
            return True
        return self._repeat_exhausted(canon)

    def _cycle_trapped(self, canon: str) -> bool:
        """See loop_mistral.py's identical method."""
        cycles = sum(
            1 for f in self._failures.get(canon, [])
            if _categorize_rejection(f["reason"]) == "cycle"
        )
        return cycles >= self._cycle_limit

    def _repeat_exhausted(self, canon: str) -> bool:
        """See loop_mistral.py's identical method."""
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

            # Retire cycle-trapped molecules before selection — see
            # loop_mistral.py's identical block for the full rationale.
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
                    # [budget fallback] — see loop_mistral.py's identical
                    # comment block for the full rationale.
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
        """See loop_mistral.py's identical method."""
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

        # Template-derived candidates, exact-match grafting, and the
        # grounded-only short-circuit below — see loop_mistral.py's identical
        # block for the full rationale (atom-balanced/already-valid by
        # construction, sidesteps LLM hallucination entirely when a corpus
        # hit is available; template search is separate from knowledge_hits
        # above with a much wider net since a failed template
        # application/verify costs nothing).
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

        grounded_accepted = 0
        grounded_steps = template_steps + graft_steps
        if grounded_steps:
            grounded_accepted = self._integrate_steps(graph, grounded_steps)

        if grounded_accepted > 0:
            print(f"  [grounded-only] {molecule_smiles}: {grounded_accepted} "
                  f"template/exact-match step(s) accepted, skipping LLM call")
            return

        memory_hits = self.memory.retrieve(molecule_smiles, top_k=3)

        tree_state = serialize_frontier(graph)
        temperature = self._compute_temperature(mol_canon)
        self._expand_calls[mol_canon] = self._expand_calls.get(mol_canon, 0) + 1
        ancestor_path = graph.ancestor_path(mol_canon)
        prompt = build_user_prompt(
            tree_state, mol_ctx, knowledge_hits, memory_hits,
            failures=self._failures, flags=self.flags,
            molecule_canon=mol_canon,
            molecule_mapped=atom_mapped_smiles(mol_canon),
            ancestor_path=ancestor_path,
            # See loop_mistral._expand for why ancestors are excluded here too.
            available=graph.available_molecules(exclude=set(ancestor_path) | {mol_canon}),
        )

        extra_kwargs = {"n": self.n_samples} if self.n_samples > 1 else {}

        # Deterministic per-(molecule, call) seed — see _FIXED_SEED comment.
        call_seed = _FIXED_SEED + self._expand_calls[mol_canon]

        # Self-throttle — see loop_mistral.py's identical block.
        elapsed = time.time() - self._last_call_time
        if elapsed < self._min_call_interval:
            time.sleep(self._min_call_interval - elapsed)

        for attempt in range(5):
            try:
                response = self._client.chat.completions.create(
                    model=self.llm_model,
                    max_tokens=self.max_tokens,
                    temperature=temperature,
                    seed=call_seed,
                    response_format={"type": "json_object"},
                    extra_body={"enable_thinking": False},
                    messages=[
                        {"role": "system", "content": self._system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    **extra_kwargs,
                )
                self._last_call_time = time.time()
                break
            except Exception as e:
                if "429" in str(e) or "rate" in str(e).lower():
                    wait = 30 * (attempt + 1)
                    print(f"  [rate limit] waiting {wait}s...")
                    time.sleep(wait)
                    self._min_call_interval = min(self._min_call_interval + 5, 30)
                    self._last_call_time = time.time()
                else:
                    print(f"  [LLM error] {e}")
                    return
        else:
            print("  [LLM error] rate limit exceeded after 5 retries")
            return

        # Self-consistency — see loop_mistral.py's identical block.
        combined_steps: list[dict] = []
        retraction_reason: Optional[str] = None
        for choice in response.choices:
            raw = choice.message.content
            if raw is None:
                # A reasoning model can in principle exhaust max_tokens on
                # reasoning_content alone, leaving `.content` unset — treat
                # exactly like a parse failure rather than crashing on
                # raw.strip().
                print("  [parse error] empty completion (max_tokens likely exhausted by reasoning)")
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
                # See loop_mistral._expand — held until every candidate is read,
                # since a real disconnection from a sibling beats a retraction.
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
        """See loop_mistral._retract — identical semantics."""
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
        """See loop_mistral.py's identical method — small, bounded auxiliary
        call used only by the SMILES post-hoc corrector."""
        elapsed = time.time() - self._last_call_time
        if elapsed < self._min_call_interval:
            time.sleep(self._min_call_interval - elapsed)
        for attempt in range(3):
            try:
                response = self._client.chat.completions.create(
                    model=self.llm_model,
                    max_tokens=1024,   # raised vs loop_mistral.py's 256 for
                                        # the same reasoning-overhead reason
                                        # as the main call's max_tokens.
                    temperature=0.0,
                    response_format={"type": "json_object"},
                    extra_body={"enable_thinking": False},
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
                    self._min_call_interval = min(self._min_call_interval + 5, 30)
                    self._last_call_time = time.time()
                else:
                    raise
        raise RuntimeError("corrector: rate limit exceeded after retries")

    def _integrate_steps(self, graph: AOGraph, steps: list[dict]) -> int:
        """Returns the number of steps that actually became new AND-nodes —
        see loop_mistral.py's identical method."""
        mode = self.flags.name_vs_smiles
        accepted = 0

        for step in steps:
            product = step.get("product", "")
            raw_reactants = step.get("reactants", [])
            raw_reagents = step.get("reagents", [])

            # --- Bond-indexed disconnection (preferred path) ---
            # See loop_mistral.py's identical block for the full rationale —
            # derive reactants with RDKit from the bond the policy named,
            # instead of trusting it to retype the untouched scaffold.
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
                still_failed = []
                for f in failed:
                    canon = resolve_species(f)
                    if canon is not None and self._is_reagent(canon):
                        raw_reagents.append(f)
                        print(f"  [reclassify] '{f}' moved from reactants to reagents")
                    else:
                        still_failed.append(f)

                if still_failed and self.use_smiles_corrector and mode == "smiles":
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
                    if mode == "smiles":
                        detail = (
                            "invalid SMILES — RDKit could not parse (check valence, "
                            "explicit hydrogens, and bracket-atom syntax): "
                            f"{', '.join(still_failed)}"
                        )
                        parse_errors = [
                            (s, err) for s in still_failed
                            if (err := rdkit_parse_error(s))
                        ]
                        if parse_errors:
                            detail += "  [" + "; ".join(
                                f"{s!r}: {err}" for s, err in parse_errors
                            ) + "]"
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

            resolved = [strip_spectator_ion_fragments(r) for r in resolved]

            resolved_reagents = []
            for rg in raw_reagents:
                canon = resolve_species(rg)
                if canon is not None:
                    resolved_reagents.append(canon)
                else:
                    resolved_reagents.append(rg)
            if resolved_reagents:
                print(f"  [reagents] {resolved_reagents}")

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

            was_dead = [r for r in reactants if graph.is_or_dead(r)]

            # See loop_mistral.py's identical block — distinguishes a
            # genuinely new AND-node from a revived dead-but-previously-
            # accepted one, so _expand()'s grounded-only short-circuit can't
            # loop forever re-grafting the same dead disconnection.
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
