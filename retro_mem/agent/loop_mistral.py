"""
LLM policy — Mistral AI backend.
Uses shared prompts.py assembler and resolve.py for reactant resolution.
"""
from __future__ import annotations
import json
import os
import math
import re
import time
from typing import Optional

from mistralai.client import Mistral

from ..tree.graph import AOGraph
from ..tree.serializer import serialize_frontier
from ..tree.node import ANDNode, canonicalize
from ..memory.tier1 import KnowledgeStore
from ..memory.tier2 import EpisodicStore
from ..operators.mol_context import molecular_context
from ..operators.sanitize_smiles import sanitize_smiles
from ..operators.verify import verify_step
from ..reagents import REAGENT_FORMULAS, reagent_smiles_set
from .prompts import AblationFlags, build_system_prompt, build_user_prompt
from .resolve import resolve_reactants, resolve_species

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
    ("cycle detected", "cycle_or_duplicate"),
    ("product not in graph scope", "out_of_scope"),
    ("no reactants provided", "no_reactants"),
]


def _categorize_rejection(reason: str) -> str:
    for needle, category in _REJECTION_CATEGORIES:
        if needle in reason:
            return category
    return "other"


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
        max_iterations: int = 20,
        llm_model: str = "mistral-large-latest",
        branch_control: str = "ucb",
        flags: Optional[AblationFlags] = None,
        terminal_check: Optional[callable] = None,
    ):
        """terminal_check, when given, overrides building_blocks/reagents as the
        stock-membership predicate for AOGraph (e.g. retro_mem.stock.in_stock_or_reagent
        via retro_mem.stock.get_terminal_check)."""
        self.building_blocks = building_blocks
        self.terminal_check = terminal_check
        self._reagent_smiles = reagent_smiles_set()
        self.memory = memory or EpisodicStore()
        self.knowledge = knowledge
        self.max_iterations = max_iterations
        self.llm_model = llm_model
        self.branch_control = branch_control
        self.flags = flags or AblationFlags()
        self._client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
        self._system_prompt = build_system_prompt(self.flags)
        self.iteration_log: list[dict] = []
        self._failures: dict[str, list[dict]] = {}
        self._rejection_counts: dict[str, int] = {}
        self._exact_repeats = 0
        self._stale_limit = 5

    def _compute_temperature(self, mol_canon: str, base: float = 0.3) -> float:
        """Base temperature plus a small bump per prior failure for this molecule."""
        n = len(self._failures.get(mol_canon, []))
        return min(base + 0.1 * n, 0.7)

    def solve(self, target_smiles: str) -> dict:
        self._failures = {}   # per-target: failures from a previous call must not bleed in
        self._rejection_counts = {}
        self._exact_repeats = 0
        graph = AOGraph(target_smiles, self.building_blocks,
                        reagents=self._reagent_smiles,
                        terminal_check=self.terminal_check)
        if graph.is_solved():
            return {"solved": True, "iterations": 0, "graph": graph, "route": [],
                    "memory_metrics": self.memory.metrics(),
                    "rejection_counts": dict(self._rejection_counts),
                    "exact_repeats": self._exact_repeats}

        self._expand(graph, target_smiles)

        for iteration in range(self.max_iterations):
            if graph.is_solved():
                break

            expandable = graph.expandable_and_nodes()
            selected = _ucb_select(expandable) if expandable else None

            if selected is None:
                unsolved = [n for n in graph.unsolved_or_nodes()
                            if len(self._failures.get(n.canon, [])) < self._stale_limit]
                if not unsolved:
                    print("  [stuck] all unsolved molecules exceeded failure limit")
                    break
                mol = unsolved[0]
                self._expand(graph, mol.canon)
            else:
                reactants = [r for r in selected.unsolved_reactants()
                             if len(self._failures.get(r.canon, [])) < self._stale_limit]
                if not reactants:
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

        memory_hits = self.memory.retrieve(molecule_smiles, top_k=3)

        tree_state = serialize_frontier(graph)
        temperature = self._compute_temperature(mol_canon)
        prompt = build_user_prompt(
            tree_state, mol_ctx, knowledge_hits, memory_hits,
            failures=self._failures, flags=self.flags,
            molecule_canon=mol_canon,
        )

        for attempt in range(5):
            try:
                response = self._client.chat.complete(
                    model=self.llm_model,
                    max_tokens=2048,
                    temperature=temperature,
                    messages=[
                        {"role": "system", "content": self._system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                )
                raw = response.choices[0].message.content.strip()
                break
            except Exception as e:
                if "429" in str(e) or "rate" in str(e).lower():
                    wait = 30 * (attempt + 1)
                    print(f"  [rate limit] waiting {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"  [LLM error] {e}")
                    return
        else:
            print("  [LLM error] rate limit exceeded after 5 retries")
            return

        try:
            raw_clean = re.sub(r"```json|```", "", raw).strip()
            match = re.search(r'\{.*\}', raw_clean, re.DOTALL)
            if not match:
                print(f"  [parse error] no JSON found in: {raw_clean[:100]}")
                return
            data = json.loads(match.group())
            for step in data.get("steps", []):
                print(f"  [proposal] {step.get('product')} >> {step.get('reactants')}")
        except json.JSONDecodeError:
            print(f"  [parse error] could not parse LLM response")
            return

        self._integrate_steps(graph, data.get("steps", []))

    def _is_reagent(self, canon_smiles: str) -> bool:
        """Check if a resolved SMILES is a known reagent (not a structural reactant)."""
        return canon_smiles in self._reagent_smiles

    def _integrate_steps(self, graph: AOGraph, steps: list[dict]) -> None:
        mode = self.flags.name_vs_smiles

        for step in steps:
            product = step.get("product", "")
            raw_reactants = step.get("reactants", [])
            raw_reagents = step.get("reagents", [])

            if not product or not raw_reactants:
                continue

            product = sanitize_smiles(product)
            product_canon = canonicalize(product)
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
                    else:
                        detail = (
                            "unresolvable chemical name (name lookup failed): "
                            f"{', '.join(still_failed)}"
                        )
                    self._record_failure(product_canon, raw_reactants, detail)
                    continue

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

            and_node = graph.add_and_node(parent_or, rxn_smiles, reactants)
            if and_node is None:
                self._record_failure(product_canon, reactants, "cycle detected, or duplicate reactant set already tried for this product")
                continue

            graph.backpropagate(and_node)

            if not self.flags.subtree_memory:
                self.memory.admit(
                    product_smiles=product_canon,
                    reactant_smiles=reactants,
                    source_target=graph.root.canon,
                )
