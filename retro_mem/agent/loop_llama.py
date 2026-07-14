"""
LLM policy — Groq/Llama backend.
Uses shared prompts.py assembler and resolve.py for reactant resolution.
"""
from __future__ import annotations
import json
import os
import math
import re
import time
from typing import Optional

from groq import Groq

from ..tree.graph import AOGraph
from ..tree.serializer import serialize_frontier
from ..tree.node import ANDNode, canonicalize
from ..memory.tier1 import KnowledgeStore
from ..memory.tier2 import EpisodicStore
from ..operators.mol_context import molecular_context
from ..operators.sanitize_smiles import sanitize_smiles
from ..operators.verify import verify_step
from .prompts import AblationFlags, build_system_prompt, build_user_prompt
from .resolve import resolve_reactants

from dotenv import load_dotenv
load_dotenv()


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
        llm_model: str = "llama-3.3-70b-versatile",
        branch_control: str = "ucb",
        flags: Optional[AblationFlags] = None,
    ):
        self.building_blocks = building_blocks
        self.memory = memory or EpisodicStore()
        self.knowledge = knowledge
        self.max_iterations = max_iterations
        self.llm_model = llm_model
        self.branch_control = branch_control
        self.flags = flags or AblationFlags()
        self._client = Groq(api_key=os.environ["GROQ_API_KEY"])
        self._system_prompt = build_system_prompt(self.flags)
        self.iteration_log: list[dict] = []
        self._failures: dict[str, list[dict]] = {}
        self._stale_limit = 5

    def _compute_temperature(self, mol_canon: str, base: float = 0.3) -> float:
        """Base temperature plus a small bump per prior failure for this molecule."""
        n = len(self._failures.get(mol_canon, []))
        return min(base + 0.1 * n, 0.7)

    def solve(self, target_smiles: str) -> dict:
        self._failures = {}   # per-target: failures from a previous call must not bleed in
        graph = AOGraph(target_smiles, self.building_blocks)
        if graph.is_solved():
            return {"solved": True, "iterations": 0, "graph": graph,
                    "memory_metrics": self.memory.metrics()}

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

        return {
            "solved": graph.is_solved(),
            "iterations": len(self.iteration_log),
            "graph": graph,
            "memory_metrics": self.memory.metrics(),
        }

    def _record_failure(self, product_canon: str, reactants: list[str], reason: str):
        if product_canon not in self._failures:
            self._failures[product_canon] = []
        self._failures[product_canon].append({"reactants": reactants, "reason": reason})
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
                response = self._client.chat.completions.create(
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
                if "429" in str(e):
                    wait = 60 * (attempt + 1)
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
            data = json.loads(raw_clean)
            for step in data.get("steps", []):
                print(f"  [proposal] {step.get('product')} >> {step.get('reactants')}")
        except json.JSONDecodeError:
            print(f"  [parse error] could not parse LLM response")
            return

        self._integrate_steps(graph, data.get("steps", []))

    def _integrate_steps(self, graph: AOGraph, steps: list[dict]) -> None:
        """Validate and add proposed steps to the graph."""
        mode = self.flags.name_vs_smiles

        for step in steps:
            product = step.get("product", "")
            raw_reactants = step.get("reactants", [])

            if not product or not raw_reactants:
                continue

            # Canonicalize product (sanitize first for common LLM mistakes)
            product = sanitize_smiles(product)
            product_canon = canonicalize(product)
            if product_canon is None:
                # Don't consume a failure — bad SMILES from the LLM is not a chemistry failure
                print(f"  [skip] invalid product SMILES: {product}")
                continue

            # Resolve reactants (name → SMILES or SMILES → canonical)
            resolved, failed = resolve_reactants(raw_reactants, mode=mode)
            if failed:
                self._record_failure(product_canon, raw_reactants,
                                     f"unresolvable reactant(s): {', '.join(failed)}")
                continue

            # RDKit + corpus verification gate
            ok, reason, reactants = verify_step(
                product_canon, resolved, knowledge=self.knowledge
            )
            if not ok:
                self._record_failure(product_canon, resolved, reason)
                continue

            rxn_smiles = f"{product_canon}>>{'.'.join(reactants)}"

            # Graph integration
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

            self.memory.admit(
                product_smiles=product_canon,
                reactant_smiles=reactants,
                source_target=graph.root.canon,
            )
