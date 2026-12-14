"""Run controlled multi-seed comparisons for the five paper baselines.

Every algorithm receives the same seed sequence and workload setup. The
parameter values remain the explicitly documented experiment assumptions in
experiment_setup.py; the paper's Table 4 leaves many of them unspecified.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import subprocess
import sys
from pathlib import Path

ALGORITHMS = {
    "FPTAS-FACC + FASRA": ("fptas", "lr-pdh"),
    "LRU + FASRA": ("lru", "lr-pdh"),
    "LFU + FASRA": ("lfu", "lr-pdh"),
    "FPTAS-FACC + POS": ("fptas", "profit-only"),
    "FPTAS-FACC + GRA": ("fptas", "greedy"),
}


def run_one(root: Path, slots: int, seed: int, cache: str, selection: str):
    command = [
        sys.executable, "main.py", "--slots", str(slots), "--seed", str(seed),
        "--cache-algorithm", cache, "--selection-algorithm", selection,
        "--quiet",
    ]
    completed = subprocess.run(
        command, cwd=root, text=True, capture_output=True, check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"Simulation failed for cache={cache}, selection={selection}, seed={seed}.\n"
            f"STDOUT:\n{completed.stdout[-4000:]}\nSTDERR:\n{completed.stderr[-4000:]}"
        )
    profit = None
    metrics = None
    lines = completed.stdout.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("Total profit:"):
            profit = float(line.split(":", 1)[1].strip())
        elif line.strip() == "Metrics:" and index + 1 < len(lines):
            import ast
            metrics = ast.literal_eval(lines[index + 1].strip())
    if profit is None or metrics is None:
        raise RuntimeError("Could not parse simulation summary output")
    result = {
        "total_profit": profit,
        "average_profit_per_slot": profit / slots,
        "average_latency": metrics["average_latency"],
        "compute_utilization": metrics["average_compute_utilization"],
        "bandwidth_utilization": metrics["average_bandwidth_utilization"],
        "cache_utilization": metrics["average_cache_utilization"],
        "successful_requests": metrics["successful_requests"],
        "admission_ratio": metrics["admission_ratio"],
        "cache_replacement_cost": metrics["total_cache_replacement_cost"],
        "cache_installations": metrics["cache_installations"],
        "cache_evictions": metrics["cache_evictions"],
        "cache_replacement_events": metrics["cache_replacement_events"],
        "cache_replacement_rate_per_epoch": metrics["cache_replacement_rate_per_epoch"],
        "cache_hit_ratio": metrics["cache_hit_ratio"],
        "cache_hits": metrics["cache_hits"],
        "cache_misses": metrics["cache_misses"],
        "cache_cost_download": metrics["cache_cost_download"],
        "cache_cost_installation": metrics["cache_cost_installation"],
        "cache_cost_eviction": metrics["cache_cost_eviction"],
        "cache_cost_interruption": metrics["cache_cost_interruption"],
    }
    for class_id, ratio in metrics["class_completion_ratios"].items():
        result[f"class_{class_id}_completion_ratio"] = ratio
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, default=10000)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--output-dir", default="experiment_results")
    args = parser.parse_args()
    if args.slots <= 0 or args.runs <= 0:
        parser.error("--slots and --runs must be positive")

    root = Path(__file__).resolve().parent
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = []

    for algorithm, (cache, selection) in ALGORITHMS.items():
        print(f"Running {algorithm} ...", flush=True)
        for run_index in range(args.runs):
            seed = args.base_seed + run_index
            metrics = run_one(root, args.slots, seed, cache, selection)
            raw_rows.append({"algorithm": algorithm, "seed": seed, **metrics})
            print(f"  seed {seed}: profit={metrics['total_profit']:.4f}", flush=True)

    raw_path = output_dir / "baseline_comparison_runs.csv"
    fields = sorted({key for row in raw_rows for key in row})
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(raw_rows)

    metric_fields = [field for field in fields if field not in {"algorithm", "seed"}]
    summary_rows = []
    for algorithm in ALGORITHMS:
        subset = [row for row in raw_rows if row["algorithm"] == algorithm]
        summary = {"algorithm": algorithm, "runs": len(subset)}
        for metric in metric_fields:
            values = [float(row[metric]) for row in subset if row.get(metric) not in (None, "")]
            if values:
                summary[f"{metric}_mean"] = statistics.fmean(values)
                summary[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
            else:
                summary[f"{metric}_mean"] = ""
                summary[f"{metric}_std"] = ""
        summary_rows.append(summary)

    summary_path = output_dir / "baseline_comparison_summary.csv"
    summary_fields = sorted({key for row in summary_rows for key in row})
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nWrote {raw_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
