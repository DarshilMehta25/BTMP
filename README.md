# BTMP — Fairness-Aware Configuration Caching and Resource Optimization

## Final corrected assumed-parameter package

This package is an executable simulation implementation with explicit assumptions for values omitted from the paper's Table 4 and Appendix B. It is **not an exact numerical reproduction** of the paper because the paper does not publish all workload, infrastructure, pricing, and hardware-profiling parameters.

## Quick start

```bash
python -m pip install -r requirements.txt
python main.py --slots 10000 --seed 42 --quiet
python -m pytest -q
python plot_results.py
```

The main simulation uses the paper's 10,000-slot horizon. The included presentation comparison and graphs use a separately completed, common-seed diagnostic experiment: five algorithms, seeds 42/43/44, and 1,000 slots per run. This shorter horizon was used to complete a comparable multi-seed analysis within available execution time. Do not label those graphs as 10,000-slot results.

To reproduce a longer comparison locally, run `python run_baseline_comparison.py --slots 10000 --runs 10 --base-seed 42 --output-dir experiment_results`; this writes a separate result folder and does not overwrite the included presentation dataset.

## Important files

- `experiment_parameters_assumed.json` — assumed inputs, units, and provenance.
- `ASSUMPTIONS_AND_FINAL_CHANGES.md` — implementation changes and research limitations.
- `FINAL_RUN_SUMMARY.md` — proposed-method result for seed 42 at 10,000 slots.
- `final_proposed_seed42_metrics.json` — machine-readable 10,000-slot metrics.
- `final_assumed_comparison/baseline_comparison_runs.csv` — 15 raw observations (5 algorithms × 3 seeds).
- `final_assumed_comparison/baseline_comparison_summary.csv` — exactly five algorithm-level means and sample standard deviations.
- `plot_results.py` — presentation plotting script; reads the five-row summary, not the raw 15-row file.
- `final_assumed_graphs/` — exactly 15 uniquely numbered PNG figures, one file per figure.
- `validation_logs/` — simulation logs.

## Graph and metric interpretation

Every comparison graph uses one aggregated observation per algorithm (five plotted categories), with error bars showing ±1 sample standard deviation across the three seeds where applicable. The raw seed-level CSV is retained separately. Graph 10 uses grouped bars so compute and bandwidth remain visually distinguishable even when the current simulator produces equal utilization values. Equal values are shown as measured; they are not artificially separated.

Graph 15 plots one mean point per algorithm, with manually offset labels to avoid overlap. Graphs are regenerated from a clean output directory, preventing stale or repeated images from previous runs.

## Cache replacement cost correction

The paper's Appendix B defines download, installation, eviction, and service-interruption costs. `CacheReplacementCost` is connected to `CacheManager`; installation and eviction estimates are passed into FPTAS-FACC; transition costs are deducted from net provider profit; and metrics include event counts, replacement rate, cache hit ratio, and cost components.

Eviction cost uses an explicit assumed cleanup/cache-index maintenance overhead of 0.01 normalized credits per evicted configuration. This is an assumption, not a paper-reported measurement. Other assumed costs and parameter values are documented in `experiment_parameters_assumed.json`.

## Scope caveat

The general comparison uses two service classes and four configurations. The paper's separate fairness study specifies five classes and two target vectors. That dedicated five-class experiment is documented as a remaining scope limitation and is not falsely represented as completed by this two-class comparison.

## Statistical caveat

A standard deviation can legitimately be zero when all three runs produce the same value. Do not replace a genuine zero with an invented nonzero number. The earlier one-seed 10,000-slot comparison is retained as `baseline_comparison_runs_10000slot_seed42_legacy.csv` for traceability; its standard deviations are zero by construction and it must not be used as the multi-seed summary.
