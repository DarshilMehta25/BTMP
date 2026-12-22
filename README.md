# BTMP — Fairness-Aware Configuration Caching and Resource Optimization

## Five-Class Audited Parameter & Real-World Simulation Package

This package implements the five-class, ten-configuration, ten-device Mobile Edge Computing (MEC) simulation aligned with `BTMP_5Class_Complete_Audited_Parameter_Citation_Matrix.pdf` and the source paper's Table 4, Section C.2, and Appendix B.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python main.py --slots 10000 --seed 42 --quiet --json-out final_proposed_seed42_metrics.json
python run_baseline_comparison.py --slots 10000 --runs 10 --base-seed 42 --output-dir experiment_results
python run_baseline_comparison.py --slots 10000 --runs 5 --base-seed 42 --fairness-profile heterogeneous --output-dir experiment_results_heterogeneous
python plot_results.py --data-dir experiment_results --output-dir final_assumed_graphs
```

## Parameter summary (Five-Class Matrix alignment)

- **Service classes (`K`)**: `5` classes (`Class_1`..`Class_5`), `2` configurations per class (`10` total: `C_1`..`C_10`), `2` end devices per class (`10` total: `ED_1`..`ED_10`).
- **Configuration storage (`MB`)**: `[20, 25, 25, 30, 20, 30, 25, 35, 20, 30]`.
- **Configuration accuracy profiles**: `[0.92, 0.98, 0.92, 0.98, 0.87, 0.93, 0.82, 0.88, 0.82, 0.88]`.
- **Edge server capacities**: cache `S = 120` MB-equivalent, compute `F = 100` normalized units, bandwidth `W = 100` normalized units (`c_f = c_w = 0.01`).
- **Allocation discretization**: `GF = 3` compute levels `[25, 40, 55]` and `GW = 3` bandwidth levels `[20, 35, 50]` (`independent` Cartesian grid by default).
- **Timing & horizon**: `100 ms` slots, `M = 20` slots/epoch (`2 s/epoch`), `E = 500` epochs, `T = 10,000` slots (`1,000 s` simulated time).
- **Traffic & runtime modeling**: mean Poisson arrival rate `lambda_k = 0.10` per class per slot (`0.50` expected total/slot) with staggered epoch demand waves (`amplitude = 0.40`, zero sum across classes) and stochastic execution latency jitter (`mean overhead = 3%`, `std = 8%`).
- **Algorithm parameters**: Lyapunov `V = 10`, FPTAS `epsilon = 0.1` (per-class multiple-choice knapsack), LR-PDH `R = 10` iterations (`--lr-iterations`), moving-average `DemandPredictor` (`window = 8` epochs), Beta `CompletionProbabilityEstimator` (`alpha = 9.0, beta = 1.0`), and EMA `ProfitEstimator`.
- **Fairness target profiles**: `equal` (`[0.80, 0.80, 0.80, 0.80, 0.80]`) and `heterogeneous` (`[0.90, 0.85, 0.80, 0.75, 0.70]`).

## Key files

- `experiment_setup.py` — 5-class, 10-config, 10-device setup and workload defaults.
- `main.py` — CLI entry point supporting sensitivity flags (`--V`, `--epsilon`, `--lr-iterations`, `--arrival-rate`, `--cache-capacity`, `--compute-capacity`, `--bandwidth-capacity`, `--fairness-profile`).
- `run_baseline_comparison.py` — multi-seed parallel comparison across all five algorithms with mean, sample SD, and 95% CI.
- `plot_results.py` — generates 15 validated PNG figures across all 5 algorithms and 5 service classes.
- `experiment_parameters_assumed.json` — machine-readable record of inputs, units, and sensitivity grids.
- `experiment_results/` — 10-seed, 10,000-slot comparison for equal fairness targets.
- `experiment_results_heterogeneous/` — 5-seed, 10,000-slot comparison for heterogeneous fairness targets.
- `final_assumed_graphs/` — 15 presentation PNG figures generated from `experiment_results/`.


## Slot-constrained response-time model (updated)

- The latency equation returns **normalized latency units**, not independently measured seconds.
- For this declared experiment, `1.0` normalized latency unit is calibrated to `100 ms`; therefore the one-slot completion limit is `1.0` normalized unit.
- The executor now accepts a request only when its calculated latency satisfies **both** its sampled request deadline and the 100 ms slot limit: `latency <= min(request.deadline, 1.0)`.
- Latency is never clipped to 100 ms. Requests exceeding either bound are marked failed and their original calculated latency is retained.
- Mean and P95 response-time plots use completed requests only, converted with `response_time_ms = latency_units * 100`. Slot-deadline failures and request-deadline failures are reported separately.
- This conversion is an explicit simulation calibration, not a hardware-derived latency measurement. Replace it with profiling-based unit calibration before making real-device claims.
- The current rerun uses 10,000 slots and three independent seeds (42, 43, 44) for each of seven implemented algorithm variants.


## Audited parameter provenance and corrected figures

See `PARAMETER_PROVENANCE_AUDIT.md` for a row-by-row mapping of all 15 source-paper Table 4 parameters, supplementary system inputs, exact code-extracted settings, and the distinction between direct paper values, adapted values, and project assumptions. The supplied citation matrix is included under `Papers/`.

The slot-constrained response-time and 3D comparison figures are in `slot_constrained_graphs/`; see `GRAPH_INDEX.md` for the standalone image list. The 3D overview, zoomed 3D cluster, and 2D companion are separate files so the dense high-performance cluster is easier to inspect.

**Replication status:** the included corrected equal-fairness comparison contains three seeds (42–44), so it remains preliminary. The audit recommends at least five independent runs for final reporting. `run_baseline_comparison.py` now defaults to five runs. The heterogeneous fairness profile and parameter sweeps remain explicitly marked legacy until rerun with the corrected slot rule.


To produce the audit-recommended minimum five-run equal-profile comparison:

```bash
python run_baseline_comparison.py --slots 10000 --runs 5 --base-seed 42 --fairness-profile equal --output-dir slot_constrained_results_5runs
python plot_results.py --data-dir slot_constrained_results_5runs --output-dir slot_constrained_graphs_5runs
```

For the separate heterogeneous fairness experiment, use `--fairness-profile heterogeneous` and a separate output directory. Do not combine equal and heterogeneous fairness profiles in one aggregate table.


### 3D graph readability update

All 3D figures in `slot_constrained_graphs/` now use a side-by-side format: full-range overview on the left and a magnified high-performance cluster on the right. This applies to the 3D scatter and 3D bar figures, not only one added plot. Numbered markers and a key replace crowded text labels in the zoom panels; connector lines preserve the relationship to exact underlying coordinates. See `GRAPH_INDEX.md`.
