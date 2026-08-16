"""
AND-OR graph — canonical node registry + solution predicate + AOT* evaluation.
"""
from __future__ import annotations
from typing import Callable, Optional
from .node import ORNode, ANDNode, canonicalize, is_single_heavy_atom


class GraphCycleError(Exception):
    """Raised by add_and_node when a proposed reactant is an ancestor of the
    product being disconnected — the disconnection would make the product
    depend on itself. Kept distinct from the plain None-return "duplicate
    reactant set" case so callers can report the two failure modes with
    different, actionable messages instead of one conflated string."""


class AOGraph:
    def __init__(self, target_smiles: str, building_blocks: set[str],
                 reagents: set[str] | None = None,
                 terminal_check: Optional[Callable[[str], bool]] = None,
                 alpha: float = 1.0,
                 chem_scorer: Optional[Callable[[str], float]] = None):
        """terminal_check, when given, overrides building_blocks/reagents as the
        stock-membership predicate (e.g. ZINC InChIKey lookup via
        retro_mem.stock.in_stock_or_reagent) — see retro_mem.stock.get_terminal_check.

        chem_scorer: molecule -> [0,1] "how close to a goal molecule is this",
        supplying evaluate_and_node's f_chem term (see
        retro_mem.operators.similarity.StockSimilarityScorer). None keeps the
        previous constant-0.5 stub.

        alpha weights f_avail against f_chem. It defaults to 1.0, which zeroes
        f_chem entirely — that default predates chem_scorer and is kept so
        existing callers are unaffected, but any caller passing a chem_scorer
        almost certainly wants alpha < 1.0 too, or the scorer it just built
        will be multiplied by zero."""
        self.building_blocks: set[str] = {
            canonicalize(s) for s in building_blocks if canonicalize(s)
        }
        reagent_canon: set[str] = set()
        if reagents:
            reagent_canon = {
                canonicalize(s) for s in reagents if canonicalize(s)
            }
        self.reagents: set[str] = reagent_canon
        self.terminals: set[str] = self.building_blocks | self.reagents
        self._terminal_check = terminal_check
        self.alpha = alpha
        self._chem_scorer = chem_scorer
        root = ORNode(target_smiles)
        self.root = root
        self._or_nodes: dict[str, ORNode] = {root.canon: root}
        self._and_nodes: list[ANDNode] = []
        # Root is never marked terminal at construction — the target must always
        # be decomposed by at least one retrosynthetic step, even if it happens
        # to appear in the building-block stock (e.g. when using the ZINC stock
        # which covers most commercially available compounds).

    def is_terminal(self, canon: str) -> bool:
        if is_single_heavy_atom(canon):
            return True
        if self._terminal_check is not None:
            return self._terminal_check(canon)
        return canon in self.terminals

    # ------------------------------------------------------------------
    # Node access (ensures one OR node per canonical SMILES)
    # ------------------------------------------------------------------
    def get_or_create_or(self, smiles: str) -> ORNode:
        canon = canonicalize(smiles)
        if canon is None:
            raise ValueError(f"Invalid SMILES: {smiles}")
        if canon not in self._or_nodes:
            node = ORNode(smiles)
            self._or_nodes[canon] = node
            if self.is_terminal(canon):
                node.solved = True
        return self._or_nodes[canon]

    def _ancestors(self, or_node: ORNode) -> set[str]:
        """Collect canonical SMILES of all ancestors of an OR node."""
        ancestors: set[str] = set()
        visited: set[str] = set()
        stack = [or_node]
        while stack:
            node = stack.pop()
            if node.canon in visited:
                continue
            visited.add(node.canon)
            ancestors.add(node.canon)
            for and_node in self._and_nodes:
                if node in and_node.children and and_node.parent.canon not in visited:
                    stack.append(and_node.parent)
        return ancestors

    def ancestor_path(self, canon: str) -> list[str]:
        """Ordered chain root -> ... -> canon, as canonical SMILES.

        _ancestors() answers "is X above Y" for cycle detection and returns an
        unordered set, which is the wrong shape for showing the policy where it
        is: a set of five SMILES with no ordering tells it nothing about which
        molecule it came from. This walks DOWN from the root instead, so the
        result reads as the partial route.

        The graph is a DAG, not a tree — a shared intermediate can be reached
        several ways — so "the" path isn't unique. BFS gives the shortest one,
        which is the one worth showing: it is the fewest steps between the
        target and the molecule at hand.

        Returns [] when canon isn't in the graph, and [canon] for the root.
        """
        if canon not in self._or_nodes:
            return []
        if canon == self.root.canon:
            return [canon]

        predecessor: dict[str, str] = {}
        queue = [self.root]
        seen = {self.root.canon}
        while queue:
            node = queue.pop(0)
            for and_node in node.children:
                for child in and_node.children:
                    if child.canon in seen:
                        continue
                    seen.add(child.canon)
                    predecessor[child.canon] = node.canon
                    if child.canon == canon:
                        path = [canon]
                        while path[-1] in predecessor:
                            path.append(predecessor[path[-1]])
                        return list(reversed(path))
                    queue.append(child)
        return [canon]  # in the registry but not reachable from the root

    def available_molecules(self, exclude: Optional[set[str]] = None) -> list[str]:
        """Live molecules the search has already secured — purchasable, or
        solved by a disconnection that bottoms out in stock.

        Shown to the policy so it can REUSE them. A fragment already sitting in
        the graph as a solved node costs nothing to route to again, while an
        equally reasonable-looking alternative fragment starts a fresh subtree;
        the policy currently cannot tell the two apart because nothing in the
        prompt distinguishes them.
        """
        skip = exclude or set()
        return sorted(
            n.canon for n in self._or_nodes.values()
            if n.solved and not n.dead and n.canon not in skip
        )

    def add_and_node(self, parent: ORNode, reaction_smiles: str,
                     reactant_smiles: list[str]) -> Optional[ANDNode]:
        """Add a reaction step; returns None if any reactant SMILES is invalid
        or duplicates an already-tried reactant set for this parent
        (order-independent — same disconnection re-proposed). Raises
        GraphCycleError if a reactant would be an ancestor of the product
        (the disconnection would make the product depend on itself) — kept
        distinct from the None-return cases so callers can report it with
        its own actionable message."""
        ancestors = self._ancestors(parent)

        reactants = []
        for s in reactant_smiles:
            try:
                r = self.get_or_create_or(s)
            except ValueError:
                return None
            if r.canon in ancestors:
                raise GraphCycleError(
                    f"reactant {r.canon!r} is an ancestor of product {parent.canon!r}"
                )
            reactants.append(r)

        new_set = frozenset(r.canon for r in reactants)
        for existing in parent.children:
            if frozenset(c.canon for c in existing.children) == new_set:
                if existing.dead and not existing.solved:
                    # This exact disconnection was abandoned earlier — almost
                    # always because ONE of its reactants died via an
                    # unrelated cascade elsewhere in the graph (kill_or_node
                    # propagates upward through every ancestor, not just the
                    # branch that actually exhausted its budget), not because
                    # this disconnection itself was ever shown to be wrong.
                    # A model re-proposing it is offering the same good idea
                    # again; permanently refusing it just because a shared
                    # OR-node happened to die on some other path forces an
                    # unwinnable "propose it -> duplicate-rejected" loop.
                    # Revive it and its reactants instead of blocking.
                    existing.dead = False
                    for r in existing.children:
                        r.dead = False
                    self.backpropagate(existing)
                    return existing
                return None

        and_node = ANDNode(reaction_smiles=reaction_smiles, parent=parent,
                           children=reactants)
        # A reactant reused from elsewhere in the graph may already be marked
        # dead (exhausted under a DIFFERENT parent's cascade). This new
        # disconnection needs it again — a molecule being unreachable via one
        # abandoned path doesn't mean a different, fresher path to it should
        # be born already unusable (expandable_and_nodes() would silently
        # exclude it the moment every live reactant is dead, admitting the
        # step but making it invisible to the search from that point on).
        for r in reactants:
            r.dead = False
        parent.children.append(and_node)
        self._and_nodes.append(and_node)
        # Seed reward and propagate upward immediately so UCB can see the value.
        self.backpropagate(and_node)
        return and_node

    # ------------------------------------------------------------------
    # Evaluation — R(a) = α·f_avail(a) + (1-α)·f_chem(a)
    # ------------------------------------------------------------------
    def evaluate_and_node(self, node: ANDNode) -> float:
        """Composite reward: R(a) = α·f_avail(a) + (1−α)·f_chem(a).

        f_avail: fraction of reactant OR-nodes already in stock (terminal).
        f_chem:  mean chemical proximity of this disconnection's reactants to
                 the nearest goal molecule, via self._chem_scorer.

        f_avail alone is a step function — zero for every disconnection until
        one lands directly on stock — so on its own it gives UCB nothing to
        rank the middle of a search with. f_chem is what makes "this branch is
        getting warmer" expressible; see retro_mem.operators.similarity.

        Averaged over reactants rather than taking the best or worst: max
        would let one conveniently-buyable fragment mask a partner that is
        still far from anything (exactly the split a bad disconnection
        produces), while min collapses to the hardest fragment and stops
        distinguishing between branches whose other reactants differ. The mean
        keeps both sides of a disconnection in the score.
        """
        if not node.children:
            return 0.0

        # f_avail: fraction of reactants that are terminal (purchasable) leaves
        n_avail = sum(1 for c in node.children if self.is_terminal(c.canon))
        f_avail = n_avail / len(node.children)

        if self._chem_scorer is None:
            # Preserved stub for callers that pass no scorer. Inert at the
            # default alpha=1.0.
            f_chem = 0.5
        else:
            scores = [self._chem_scorer(c.canon) for c in node.children]
            f_chem = sum(scores) / len(scores)

        return self.alpha * f_avail + (1.0 - self.alpha) * f_chem

    # ------------------------------------------------------------------
    # Dead-branch retirement (AOT* "mark non-expandable")
    # ------------------------------------------------------------------
    def kill_or_node(self, canon: str) -> None:
        """Mark a molecule dead and propagate the consequence upward.

        Called by the agent when a molecule has exhausted its distinct
        disconnections without any leading to stock. Killing an OR node marks
        every AND node that consumes it as dead; if that leaves a product OR
        node with no live disconnection, the product is killed too, recursively.
        Terminal (purchasable) and already-solved molecules are never killed.

        The graph's root is exempt from ever being marked dead — it must
        always remain eligible for a fresh disconnection attempt (see the
        "root is never terminal" note in __init__), even once every
        disconnection tried so far has dead-ended. Without this exemption, a
        root whose only AND-node children all die would itself become
        unreachable via unsolved_or_nodes(), permanently giving up on the
        target instead of letting the search try a different bond.
        """
        or_node = self._or_nodes.get(canon)
        if or_node is None or or_node.solved or or_node.dead:
            return
        if self.is_terminal(canon):
            return
        if or_node is self.root:
            return
        or_node.dead = True

        for and_node in self._and_nodes:
            if and_node.dead:
                continue
            if or_node in and_node.children:
                and_node.dead = True
                product = and_node.parent
                if (product.children
                        and all(a.dead for a in product.children)
                        and not product.solved
                        and not self.is_terminal(product.canon)):
                    self.kill_or_node(product.canon)

    def is_or_dead(self, canon: str) -> bool:
        node = self._or_nodes.get(canon)
        return node is not None and node.dead

    # ------------------------------------------------------------------
    # Solution check & value backprop (AOT*)
    # ------------------------------------------------------------------
    def backpropagate(self, node: ANDNode) -> None:
        """Evaluate the newly added AND node, update its value, then propagate
        both the value estimate and solved status up the ancestor chain.

        Ancestors are visited once each (via _ancestors on the parent OR node),
        avoiding the previous behaviour of re-visiting every AND node in the
        graph on each call and inflating unrelated visit counts.
        """
        # Evaluate and set the new node's reward.
        node.reward = self.evaluate_and_node(node)
        node.value = (node.visits * node.value + node.reward) / (node.visits + 1)
        node.visits += 1

        if all(c.solved for c in node.children):
            node.solved = True
            node.value = 1.0

        parent = node.parent
        if any(a.solved for a in parent.children):
            parent.solved = True

        # Propagate up the ancestor chain of the parent OR node. Each ancestor
        # AND node is updated exactly once with this reward signal.
        ancestor_canons = self._ancestors(parent)
        reward = node.reward
        for a in self._and_nodes:
            if a is node:
                continue
            # An AND node is on the ancestor chain if its product OR node is an
            # ancestor of (or is) the parent we just modified.
            if a.parent.canon in ancestor_canons:
                a.value = (a.visits * a.value + reward) / (a.visits + 1)
                a.visits += 1
                if all(c.solved for c in a.children):
                    a.solved = True
                    a.value = 1.0
                    a_parent = a.parent
                    if any(child.solved for child in a_parent.children):
                        a_parent.solved = True

    def is_solved(self) -> bool:
        return self.root.solved

    def unsolved_or_nodes(self) -> list[ORNode]:
        """Unsolved molecules that are still live (not retired as dead)."""
        return [n for n in self._or_nodes.values()
                if not n.solved and not n.dead]

    def expandable_and_nodes(self, max_depth: int = 10) -> list[ANDNode]:
        """AND nodes with unsolved reactants that are still expandable: not
        solved, not dead, and with at least one unsolved reactant that is itself
        not dead (i.e. a live subgoal remains)."""
        out = []
        for a in self._and_nodes:
            if a.solved or a.dead:
                continue
            unsolved = a.unsolved_reactants()
            if not unsolved:
                continue
            if all(r.dead for r in unsolved):
                continue
            out.append(a)
        return out

    def extract_route(self) -> list[dict]:
        """Extract the solved synthesis route as ordered steps (building blocks first).
        Returns [] if the graph is not solved."""
        if not self.is_solved():
            return []
        return self.extract_subtree(self.root.canon)

    def extract_subtree(self, root_canon: str) -> list[dict]:
        """Extract ordered steps (building blocks first) for the solved subtree
        rooted at an arbitrary OR node — the same bottom-up walk as
        extract_route(), generalized to start below the graph root so an
        intermediate that solved along the way can be enumerated on its own.
        Returns [] if root_canon is unknown or not itself solved."""
        or_node = self._or_nodes.get(root_canon)
        if or_node is None or not or_node.solved:
            return []

        steps: list[dict] = []
        visited: set[str] = set()

        def _walk(node: ORNode):
            if node.canon in visited:
                return
            visited.add(node.canon)
            if self.is_terminal(node.canon):
                return
            for and_node in node.children:
                if and_node.solved:
                    for child in and_node.children:
                        _walk(child)
                    steps.append({
                        "product": node.canon,
                        "reactants": [c.canon for c in and_node.children],
                        "reaction_smiles": and_node.reaction_smiles,
                    })
                    break

        _walk(or_node)
        return steps

    def stats(self) -> dict:
        return {
            "or_nodes": len(self._or_nodes),
            "and_nodes": len(self._and_nodes),
            "solved": self.is_solved(),
            "unsolved_molecules": len(self.unsolved_or_nodes()),
            "dead_molecules": sum(1 for n in self._or_nodes.values() if n.dead),
        }