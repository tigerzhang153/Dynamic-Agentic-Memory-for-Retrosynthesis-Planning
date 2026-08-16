"""
Export experiment results to JSON and CSV.
"""
from __future__ import annotations
import csv
import json
from datetime import datetime, timezone
from pathlib import Path


def export_results(
    results: list[dict],
    backend: str,
    output_dir: str = "results",
) -> tuple[Path, Path]:
    """Export experiment results to JSON + CSV.

    Args:
        results: list of per-target dicts from run_stream()
                 (must include 'graph' key from run_single for route extraction)
        backend: identifier string (e.g. "llama", "gemini", "openrouter")
        output_dir: directory to write files into

    Returns:
        (json_path, csv_path)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    base = f"{backend}_{timestamp}"

    # --- JSON (full detail) ---
    json_records = []
    for r in results:
        rejection_counts = r.get("rejection_counts", {})
        memory_metrics = r.get("memory_metrics", {})
        record = {
            "name": r["name"],
            "target_smiles": r.get("target_smiles", ""),
            "solved": r["solved"],
            "iterations": r["iterations"],
            "store_size_after": r.get("store_size_after", 0),
            "hit_rate": round(r.get("hit_rate", 0), 4),
            "route": r.get("route", []),
            "route_steps": len(r.get("route", [])),
            "rejection_counts": rejection_counts,
            "total_rejections": sum(rejection_counts.values()),
            "exact_repeats": r.get("exact_repeats", 0),
            "memory_metrics": memory_metrics,
            "memory_rejected_verify": memory_metrics.get("rejected_verify", 0),
            "memory_rejected_dedup": memory_metrics.get("rejected_dedup", 0),
            "memory_evicted": memory_metrics.get("evicted", 0),
            "memory_admitted": memory_metrics.get("admitted", 0),
            # Optional ground-truth route comparison (e.g. retro_mem.paroutes
            # .compare_routes() output) — None for callers that don't supply
            # a reference route, so existing callers/schema are unaffected.
            "ground_truth": r.get("ground_truth"),
        }
        json_records.append(record)

    json_path = out / f"{base}.json"
    json_path.write_text(json.dumps({
        "backend": backend,
        "timestamp": timestamp,
        "summary": {
            "total": len(json_records),
            "solved": sum(1 for r in json_records if r["solved"]),
            "avg_iterations": round(
                sum(r["iterations"] for r in json_records) / max(1, len(json_records)), 2
            ),
        },
        "targets": json_records,
    }, indent=2))

    # --- CSV (summary table) ---
    csv_path = out / f"{base}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "target", "smiles", "solved", "iterations", "route_steps",
            "route_summary", "store_size", "hit_rate",
            "total_rejections", "exact_repeats", "top_rejection_reason",
            "memory_rejected_verify", "memory_rejected_dedup", "memory_evicted",
            "memory_admitted", "ground_truth_exact_match", "ground_truth_step_f1",
        ])
        for r in json_records:
            route_summary = " → ".join(
                f"{' + '.join(s['reactants'])} → {s['product']}"
                for s in r["route"]
            ) if r["route"] else ""
            top_reason = max(
                r["rejection_counts"], key=r["rejection_counts"].get, default=""
            )
            ground_truth = r.get("ground_truth") or {}
            writer.writerow([
                r["name"],
                r["target_smiles"],
                r["solved"],
                r["iterations"],
                r["route_steps"],
                route_summary,
                r["store_size_after"],
                r["hit_rate"],
                r["total_rejections"],
                r["exact_repeats"],
                top_reason,
                r["memory_rejected_verify"],
                r["memory_rejected_dedup"],
                r["memory_evicted"],
                r["memory_admitted"],
                ground_truth.get("exact_match", ""),
                ground_truth.get("step_f1", ""),
            ])

    print(f"\n[export] JSON: {json_path}")
    print(f"[export] CSV:  {csv_path}")
    return json_path, csv_path
