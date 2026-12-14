# Assumed-parameter completion and cache-cost correction

## What changed
- Wired `CacheReplacementCost` into `CacheManager` in `main.py`.
- Supplied per-configuration installation and eviction estimates to FPTAS-FACC, so cache placement optimizes net value rather than gross value alone.
- Cache transitions now calculate and record download, installation-time/energy, eviction and interruption components.
- Initial installation and subsequent reconfiguration costs are deducted from provider net profit at epoch boundaries.
- Added cache installation count, eviction count, cache update count, replacement events per epoch, hit/miss counts and hit ratio to the metrics summary.
- LRU/LFU now receive request-side demand observations even when a requested configuration is not currently cached, avoiding the previous self-reinforcing cold-start lock-in.
- Default simulation horizon is the paper's 10,000 slots (100 ms slots, 20 slots/epoch, 500 epochs).

## Explicit assumptions
The paper's Appendix B says to profile serialized size, download time, installation time, installation energy, eviction overhead and interruption duration. It does not give a complete numeric profile. The project therefore uses declared illustrative values in `experiment_parameters_assumed.json`, not claimed measurements. Storage sizes remain 30/40/35/50 MB, which lie within the paper's cited CNN size range. Stateless model eviction cleanup is assumed negligible; Appendix B explicitly permits zero eviction cost for stateless DNN configurations. Download, installation and interruption costs are nonzero.

## Why values were zero before
The earlier main program instantiated `CacheManager` without a replacement-cost model, and each configuration had zero installation/interruption metadata. Therefore every transition was priced at zero. Cache utilization is occupancy, not replacement cost. This revision supplies a nonzero installation and interruption model and separately reports the number of actual cache changes.

## Research scope and honesty
- The general comparison remains a two-class simulation because the existing project architecture and Table 4 do not specify K. The paper's dedicated fairness experiments explicitly use five classes with equal and heterogeneous targets; those five-class experiments are not claimed as completed by this package.
- Existing fixed predicted profit/completion inputs remain synthetic assumptions, not a learned predictor.
- Ten independent seeds are configured in the comparison script; run the script to produce multi-seed results. Any previously packaged seed-42 CSV is not a substitute for the new multi-seed run.
- All currency-like values are normalized profit credits. They are not INR or USD.
- For a real deployment study, replace assumptions with measured model profiling and provider tariffs.

## Run
```bash
python -m pip install -r requirements.txt
python main.py --slots 10000 --seed 42 --quiet
python run_baseline_comparison.py --slots 10000 --runs 10 --base-seed 42
python plot_results.py
python -m pytest -q
```


## Final audit update: non-zero eviction overhead and repeated-run statistics

- Cache eviction overhead is now assumed to be **0.01 normalized credits per evicted configuration** (cleanup and cache-index maintenance). This is a transparent simulator assumption, not a value reported by the paper.
- The final comparison uses three independent workload seeds (42, 43, 44) for each of the five algorithms. Summary standard deviations are calculated across those runs using sample standard deviation (n-1).
- A standard deviation is not forced to a non-zero value: if a metric is invariant across all runs, its measured standard deviation can legitimately remain zero.
- `average_latency_std` and related `_std` fields are now computed from repeated runs, not copied from a single-run row.
