"""
Serializes AND-OR graph state for LLM consumption.
Shows unsolved molecules and what has already been tried so the LLM doesn't repeat itself.
"""
from __future__ import annotations
from .graph import AOGraph


def serialize_frontier(graph: AOGraph, max_nodes: int = 5) -> str:
    unsolved = graph.unsolved_or_nodes()[:max_nodes]
    lines = [
        f"Target: {graph.root.canon}",
        f"Status: {'SOLVED' if graph.is_solved() else 'IN PROGRESS'}",
        f"Nodes expanded: {len(graph._and_nodes)}",
        "",
        "Unsolved molecules (need disconnection):",
    ]
    for n in unsolved:
        lines.append(f"  - {n.canon}")
        if n.children:
            lines.append(f"    Already tried (do NOT propose these again):")
            for a in n.children:
                reactant_str = ".".join(c.canon for c in a.children)
                lines.append(f"      {n.canon} >> {reactant_str}")
        else:
            lines.append(f"    (not yet expanded — propose a disconnection)")

    if len(graph.unsolved_or_nodes()) > max_nodes:
        lines.append(f"  ... and {len(graph.unsolved_or_nodes()) - max_nodes} more")

    lines.append("")
    lines.append("Propose a NEW disconnection not listed above.")
    return "\n".join(lines)