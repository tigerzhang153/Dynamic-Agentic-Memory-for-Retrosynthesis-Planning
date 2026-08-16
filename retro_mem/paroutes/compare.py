"""
Convert PaRoutes reference-route JSON trees into the same flat step-list
shape AOGraph.extract_route()/extract_subtree() produce, and compare a
predicted route against a reference route.

PaRoutes route tree shape (AiZynthFinder convention — confirmed against the
real ref_routes_n1.json/ref_routes_n5.json files):
    mol node:      {"smiles": str, "type": "mol", "in_stock": bool,
                     "children": [reaction_node]}   # children omitted at leaves
    reaction node: {"type": "reaction", "children": [mol_node, ...]}
                   # one mol_node child per reactant
"""
from __future__ import annotations

from ..tree.node import canonicalize


def route_tree_to_steps(tree: dict) -> list[dict]:
    """Flatten a PaRoutes mol/reaction tree into ordered steps (building
    blocks first), matching AOGraph.extract_subtree()'s output shape:
    [{"product": canon, "reactants": [canon, ...], "reaction_smiles": str}].

    Re-canonicalizes each node's own 'smiles' rather than trusting it
    verbatim, so comparison against AOGraph output (always RDKit-canonical)
    isn't sensitive to whatever canonicalization PaRoutes itself used.
    """
    steps: list[dict] = []

    def _walk(mol_node: dict) -> str:
        raw = mol_node.get("smiles", "")
        canon = canonicalize(raw) or raw
        children = mol_node.get("children") or []
        if not children:
            return canon
        reaction_node = children[0]
        reactant_nodes = reaction_node.get("children") or []
        reactant_canons = [_walk(r) for r in reactant_nodes]
        steps.append({
            "product": canon,
            "reactants": reactant_canons,
            "reaction_smiles": f"{canon}>>{'.'.join(reactant_canons)}",
        })
        return canon

    _walk(tree)
    return steps


def _step_key(step: dict) -> tuple[str, frozenset[str]]:
    return step["product"], frozenset(step["reactants"])


def compare_routes(predicted_steps: list[dict], reference_steps: list[dict]) -> dict:
    """Compare a predicted route (AOGraph.extract_route() output) against a
    reference route (route_tree_to_steps() output) as sets of
    (product, reactant-set) steps — order-independent, since a route is a
    DAG of disconnections, not a sequence with one canonical ordering.

    Returns both the summary metrics (exact_match, precision/recall/F1) AND
    the actual step-level breakdown (matched / predicted_only /
    reference_only, each a list of step dicts) so a caller can print or
    export a side-by-side comparison, not just the aggregate numbers. Keys
    are deduped first if the same (product, reactant-set) appears more than
    once on a side (can happen with AOGraph.extract_route() output when a
    sub-molecule is reached via more than one path).
    """
    pred_by_key = {_step_key(s): s for s in predicted_steps}
    ref_by_key = {_step_key(s): s for s in reference_steps}
    pred_keys = set(pred_by_key)
    ref_keys = set(ref_by_key)

    matched_keys = pred_keys & ref_keys
    predicted_count = len(pred_keys)
    reference_count = len(ref_keys)
    matched_count = len(matched_keys)

    precision = matched_count / predicted_count if predicted_count else 0.0
    recall = matched_count / reference_count if reference_count else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "exact_match": pred_keys == ref_keys,
        "matched_steps": matched_count,
        "predicted_step_count": predicted_count,
        "reference_step_count": reference_count,
        "step_precision": round(precision, 4),
        "step_recall": round(recall, 4),
        "step_f1": round(f1, 4),
        "matched": [pred_by_key[k] for k in matched_keys],
        "predicted_only": [pred_by_key[k] for k in pred_keys - ref_keys],
        "reference_only": [ref_by_key[k] for k in ref_keys - pred_keys],
    }


def trace_divergence(graph, reference_steps: list[dict]) -> list[dict]:
    """Walk the reference route top-down and, at every molecule PaRoutes
    itself decomposes, check what the agent's search graph actually did AT
    THAT EXACT NODE — not just a post-hoc diff of two final step-sets.

    Unlike compare_routes() (which needs a fully solved predicted route),
    this is driven by the reference tree and reads directly from `graph`
    (an AOGraph, e.g. result["graph"] from RetroAgent.solve()), so it works
    on unsolved/partial searches too — that's the point: it shows exactly
    where the search went a different way than precedent, even when it
    never reached a stock-terminated route at all.

    Only sees ACCEPTED disconnections (AND-nodes that passed verify_step and
    made it into the graph) — proposals the LLM made but that were rejected
    by the verify gate aren't visible here, only in the agent's own
    _failures log, which isn't currently returned by solve(). That's enough
    to answer "did the agent's search find the precedented step," just not
    "did the LLM ever *propose* the precedented step and get it rejected."

    Returns one entry per reference step, each:
      product, reference_reactants, status, attempted
    where status is one of:
      "matched"       — an accepted AND-node's reactant set equals the
                         reference's for this exact product
      "diverged"      — the product was expanded (has accepted AND-node
                         children) but none match the reference
      "not_expanded"  — the product exists in the graph (e.g. as an
                         unsolved reactant of some other step) but the
                         search never got around to proposing anything for it
      "not_reached"   — the product never appears in the graph at all — the
                         agent's accepted path diverged upstream and never
                         produces this exact intermediate
    """
    trace: list[dict] = []
    for ref_step in reference_steps:
        product = ref_step["product"]
        ref_reactants = frozenset(ref_step["reactants"])
        or_node = graph._or_nodes.get(product)

        if or_node is None:
            trace.append({
                "product": product,
                "reference_reactants": ref_step["reactants"],
                "status": "not_reached",
                "attempted": [],
            })
            continue

        attempted = [
            {"reactants": [c.canon for c in and_node.children], "solved": and_node.solved}
            for and_node in or_node.children
        ]
        if not attempted:
            status = "not_expanded"
        elif any(frozenset(a["reactants"]) == ref_reactants for a in attempted):
            status = "matched"
        else:
            status = "diverged"

        trace.append({
            "product": product,
            "reference_reactants": ref_step["reactants"],
            "status": status,
            "attempted": attempted,
        })
    return trace


def print_divergence_trace(trace: list[dict]) -> None:
    """Human-readable rendering of trace_divergence()'s output — one line
    per reference step plus a tally, so it's clear at a glance where (and
    how far into) the search matched precedent before it went a different
    way or ran out of budget."""
    icons = {
        "matched": "[=]",
        "diverged": "[x]",
        "not_expanded": "[.]",
        "not_reached": "[ ]",
    }
    counts = {"matched": 0, "diverged": 0, "not_expanded": 0, "not_reached": 0}

    print(f"Divergence trace vs reference route ({len(trace)} reference steps):")
    for entry in trace:
        counts[entry["status"]] += 1
        icon = icons[entry["status"]]
        product = entry["product"]
        ref = " + ".join(entry["reference_reactants"])

        if entry["status"] == "matched":
            print(f"  {icon} {product}  <-  {ref}")
        elif entry["status"] == "diverged":
            tried = "; ".join(" + ".join(a["reactants"]) for a in entry["attempted"])
            print(f"  {icon} {product}")
            print(f"      reference: {ref}")
            print(f"      agent tried instead: {tried}")
        elif entry["status"] == "not_expanded":
            print(f"  {icon} {product}  (reached, but search never expanded it — reference: {ref})")
        else:
            print(f"  {icon} {product}  (never reached — reference: {ref})")

    total = len(trace)
    print(
        f"  -> {counts['matched']}/{total} matched, {counts['diverged']}/{total} diverged, "
        f"{counts['not_expanded']}/{total} not expanded, {counts['not_reached']}/{total} not reached"
    )
