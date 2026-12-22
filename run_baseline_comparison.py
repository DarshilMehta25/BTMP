"""Run controlled multi-seed comparisons for the five paper baselines.

Every algorithm receives the same seed sequence and workload setup aligned with
the audited five-class parameter matrix.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import csv
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

ALGORITHMS = {
    "FPTAS-FACC + FASRA": ("fptas", "lr-pdh"),
    "DisCNN": ("mums", "discnn"),
    "AirMUA": ("profit-only", "airmua"),
    "IMPAC": ("profit-only", "impac"),
    "RAPTOR": ("profit-only", "raptor"),
}


def run_one(
    root: Path,
    slots: int,
    seed: int,
    cache: str,
    selection: str,
    fairness_profile: str = "equal",
    allocation_mode: str = "independent",
    arrival_rate: float = 0.10,
    cache_capacity: float = 500.0,
    compute_capacity: float = 800.0,
    bandwidth_capacity: float = 200.0,
    lyapunov_v: float = 10.0,
    epsilon: float = 0.1,
    lr_iterations: int = 10,
):
    command = [
        sys.executable,
        "main.py",
        "--slots", str(slots),
        "--seed", str(seed),
        "--cache-algorithm", cache,
        "--selection-algorithm", selection,
        "--fairness-profile", fairness_profile,
        "--allocation-mode", allocation_mode,
        "--arrival-rate", str(arrival_rate),
        "--cache-capacity", str(cache_capacity),
        "--compute-capacity", str(compute_capacity),
        "--bandwidth-capacity", str(bandwidth_capacity),
        "--V", str(lyapunov_v),
        "--epsilon", str(epsilon),
        "--lr-iterations", str(lr_iterations),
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
            metrics = ast.literal_eval(lines[index + 1].strip())
    if profit is None or metrics is None:
        raise RuntimeError("Could not parse simulation summary output")
    result = {
        "total_profit": profit,
        "average_profit_per_slot": profit / slots,
        # "average_latency": metrics["average_latency"],
        "mean_epoch_algorithm_runtime_ms": metrics["mean_epoch_algorithm_runtime_ms"],
        "mean_epoch_service_time_s": metrics["mean_epoch_service_time_s"],
        # New per-slot measurements for time-resolution plots.
        "mean_slot_algorithm_runtime_ms": metrics["mean_slot_algorithm_runtime_ms"],
        "mean_slot_service_time_s": metrics["mean_slot_service_time_s"],
        "mean_response_time_ms": metrics["mean_response_time_ms"],
        "p95_response_time_ms": metrics["p95_response_time_ms"],
        "response_time_sample_count": metrics["response_time_sample_count"],
        "slot_completion_ratio": metrics["slot_completion_ratio"],
        "slot_deadline_failures": metrics["slot_deadline_failures"],
        "request_deadline_failures": metrics["request_deadline_failures"],
        "compute_utilization": metrics["average_compute_utilization"],
        "bandwidth_utilization": metrics["average_bandwidth_utilization"],
        "cache_utilization": metrics["average_cache_utilization"],
        "successful_requests": metrics["successful_requests"],
        "execution_failures": metrics["execution_failures"],
        "admission_ratio": metrics["admission_ratio"],
        "overall_success_ratio": metrics["overall_success_ratio"],
        "execution_success_ratio": metrics["execution_success_ratio"],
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


def _run_task(task):
    algorithm, cache, selection, seed, kwargs = task
    metrics = run_one(
        seed=seed,
        cache=cache,
        selection=selection,
        **kwargs,
    )
    return {"algorithm": algorithm, "seed": seed, **metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, default=10000)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--fairness-profile", choices=("equal", "heterogeneous"), default="equal")
    parser.add_argument("--allocation-mode", choices=("independent", "paired"), default="independent")
    parser.add_argument("--arrival-rate", type=float, default=0.10)
    parser.add_argument("--cache-capacity", type=float, default=500.0)
    parser.add_argument("--compute-capacity", type=float, default=800.0)
    parser.add_argument("--bandwidth-capacity", type=float, default=200.0)
    parser.add_argument("--V", type=float, default=10.0)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--lr-iterations", type=int, default=10)
    parser.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2))))
    parser.add_argument("--output-dir", default="experiment_results")
    args = parser.parse_args()
    if args.slots <= 0 or args.runs <= 0:
        parser.error("--slots and --runs must be positive")

    root = Path(__file__).resolve().parent
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    run_kwargs = {
        "root": root,
        "slots": args.slots,
        "fairness_profile": args.fairness_profile,
        "allocation_mode": args.allocation_mode,
        "arrival_rate": args.arrival_rate,
        "cache_capacity": args.cache_capacity,
        "compute_capacity": args.compute_capacity,
        "bandwidth_capacity": args.bandwidth_capacity,
        "lyapunov_v": args.V,
        "epsilon": args.epsilon,
        "lr_iterations": args.lr_iterations,
    }

    tasks = []
    for algorithm, (cache, selection) in ALGORITHMS.items():
        for run_index in range(args.runs):
            seed = args.base_seed + run_index
            tasks.append((algorithm, cache, selection, seed, run_kwargs))

    print(
        f"Running {len(tasks)} simulations "
        f"({len(ALGORITHMS)} algorithms x {args.runs} seeds x {args.slots} slots, "
        f"profile={args.fairness_profile}, workers={args.workers}) ...",
        flush=True,
    )

    raw_rows = []
    if args.workers <= 1:
        for task in tasks:
            row = _run_task(task)
            raw_rows.append(row)
            print(f"  {row['algorithm']} seed {row['seed']}: profit={row['total_profit']:.4f}", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(_run_task, tasks):
                raw_rows.append(row)
                print(f"  {row['algorithm']} seed {row['seed']}: profit={row['total_profit']:.4f}", flush=True)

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
                mean_val = statistics.fmean(values)
                std_val = statistics.stdev(values) if len(values) > 1 else 0.0
                # Two-sided 95% Student-t critical values (small-sample correction).
                # Values cover df=1..30; beyond df=30 use the df=30 value,
                # which is conservative for larger samples.
                t_critical_95 = {
                    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
                    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
                    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
                    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
                    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
                    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
                }
                dfree = len(values) - 1
                critical = t_critical_95.get(dfree, 2.042)
                ci95_val = critical * std_val / math.sqrt(len(values)) if len(values) > 1 else 0.0
                summary[f"{metric}_mean"] = mean_val
                summary[f"{metric}_std"] = std_val
                summary[f"{metric}_ci95"] = ci95_val
            else:
                summary[f"{metric}_mean"] = ""
                summary[f"{metric}_std"] = ""
                summary[f"{metric}_ci95"] = ""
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
