"""Run controlled parameter-sweep comparisons across all baselines including DisCNN."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import os
from pathlib import Path

from run_baseline_comparison import ALGORITHMS, run_one


SWEEP_DEFINITIONS = [
    ("arrival_rate", [0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00]),
    ("cache_capacity", [250.0, 350.0, 450.0, 500.0, 650.0]),
    ("compute_bandwidth_capacity", [(320.0, 80.0), (480.0, 120.0), (640.0, 160.0), (800.0, 200.0), (960.0, 240.0)]),
    ("fairness_profile", ["equal", "heterogeneous"]),
    ("V", [1.0, 5.0, 10.0, 20.0, 50.0]),
    ("epsilon", [0.05, 0.10, 0.20, 0.30]),
    ("lr_iterations", [2, 4, 6, 8, 10]),
]


def _run_sweep_task(task):
    sweep_name, sweep_val, algorithm, cache, selection, seed, kwargs = task
    metrics = run_one(seed=seed, cache=cache, selection=selection, **kwargs)
    return {
        "parameter": sweep_name,
        "value": sweep_val,
        "algorithm": algorithm,
        "seed": seed,
        **metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, default=1000)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2))))
    parser.add_argument("--output-dir", default="experiment_results_sweeps")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    out_dir = root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for param_name, values in SWEEP_DEFINITIONS:
        for val in values:
            for algorithm, (cache, selection) in ALGORITHMS.items():
                for run_idx in range(args.runs):
                    seed = args.base_seed + run_idx
                    kwargs = {
                        "root": root,
                        "slots": args.slots,
                        "fairness_profile": "equal",
                        "allocation_mode": "independent",
                        "arrival_rate": 0.10,
                        "cache_capacity": 500.0,
                        "compute_capacity": 800.0,
                        "bandwidth_capacity": 200.0,
                        "lyapunov_v": 10.0,
                        "epsilon": 0.1,
                        "lr_iterations": 10,
                    }
                    if param_name == "arrival_rate":
                        kwargs["arrival_rate"] = float(val)
                    elif param_name == "cache_capacity":
                        kwargs["cache_capacity"] = float(val)
                    elif param_name == "compute_bandwidth_capacity":
                        kwargs["compute_capacity"] = float(val[0])
                        kwargs["bandwidth_capacity"] = float(val[1])
                    elif param_name == "fairness_profile":
                        kwargs["fairness_profile"] = str(val)
                    elif param_name == "V":
                        kwargs["lyapunov_v"] = float(val)
                    elif param_name == "epsilon":
                        kwargs["epsilon"] = float(val)
                    elif param_name == "lr_iterations":
                        kwargs["lr_iterations"] = int(val)
                    tasks.append((param_name, val, algorithm, cache, selection, seed, kwargs))

    print(
        f"Running {len(tasks)} parameter-sweep simulations "
        f"({args.slots} slots x {args.runs} seeds, workers={args.workers}) ...",
        flush=True,
    )

    rows = []
    if args.workers <= 1:
        for t in tasks:
            rows.append(_run_sweep_task(t))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(_run_sweep_task, tasks):
                rows.append(row)

    out_path = out_dir / "parameter_sweep_runs.csv"
    fields = sorted({k for r in rows for k in r})
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
