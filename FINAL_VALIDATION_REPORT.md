# BTMP final corrected build — validation report

## What was corrected in this build

1. Implemented the previously empty `GreedyResourceAllocation.allocate()` routine. It now sorts by candidate reward, rejects nonpositive rewards, enforces both shared resource capacities, and selects at most one option per request.
2. Added a `GreedyFASRA` adapter so the greedy-resource-allocation and profit-only selection variants can run through the same simulation controller interface. Profit-only mode disables the fairness-queue term in candidate rewards; it does not fabricate an LR-PDH dual bound.
3. Added independent compute and bandwidth allocation grids (`--allocation-mode independent`) using the Cartesian product of explicitly illustrative levels. The previous paired grid remains the default for exact compatibility with the seed-42 reference run.
4. Integrated LRU and LFU epoch-placement variants into the controller and added deterministic, class-aware cold-start placement so the initial cache does not arbitrarily contain only the first class's configurations.
5. Added a repeatable comparison driver (`run_baseline_comparison.py`) that runs the five algorithm combinations with common random seeds, exports per-run CSV data, and computes mean and standard deviation.
6. Added quiet mode for experiment runs (`--quiet`) to suppress per-slot console output.
7. Added regression tests for greedy allocation, adapter behavior, and LRU/LFU placement.

## Verification performed on this build

- `python -m compileall -q .`: passed.
- `python -m pytest -q`: **37 passed**.
- Proposed method, seed 42, 10,000 slots: completed successfully.
- LRU, LFU, greedy and profit-only variants: each completed a 500-slot integration smoke test.
- Five algorithm combinations: completed a 10,000-slot comparison run for seed 42.

## Proposed method, seed 42, 10,000 slots

| Metric | Result |
|---|---:|
| Total profit | 15,257.60 |
| Total requests | 14,096 |
| Successful completions | 11,371 |
| Rejected requests | 2,725 |
| Execution failures | 0 |
| Average latency | 1.331154 |
| Compute utilization | 38.322% |
| Bandwidth utilization | 38.322% |
| Cache utilization | 89.8% |
| Class 1 completion ratio | 81.2658% |
| Class 2 completion ratio | 80.0601% |
| Cache replacement cost | 0.0 |

## Five-way comparison, one common seed (42), 10,000 slots

| Algorithm | Total profit | Successful requests | Class 1 ratio | Class 2 ratio |
|---|---:|---:|---:|---:|
| FPTAS-FACC + FASRA | 15,257.60 | 11,371 | 81.27% | 80.06% |
| LRU + FASRA | 5,995.00 | 4,125 | 34.19% | 24.25% |
| LFU + FASRA | 5,995.00 | 4,125 | 34.19% | 24.25% |
| FPTAS-FACC + POS | 15,110.00 | 11,178 | 79.42% | 79.17% |
| FPTAS-FACC + GRA | 15,238.20 | 11,367 | 81.21% | 80.06% |

These are single-seed observations, not statistically reliable averages. The low LRU/LFU values also expose the limitations of epoch-boundary popularity-based placement when a configuration is not cached and therefore cannot receive new successful-access observations. Treat these policies as preliminary epoch-placement proxies, not exact event-driven LRU/LFU reproduction.

## What cannot honestly be marked complete yet

The research PDF itself leaves most numeric entries in Table 4 as `[To be specified]`. It does specify a five-class fairness study, but it does not supply the full five-class workload, resource, price, and model profile needed to reproduce its numerical results. Therefore this build retains the two-class configured scenario rather than inventing purported paper values.

The following are still required before claiming full paper reproduction:

1. Supply/justify Table 4 values and the five-class workload/configuration profile.
2. Replace the current fixed cache forecast dictionaries with the paper's historical moving-average demand, configuration-share, completion-probability and profit estimators. The source contains estimator building blocks, but the live `main.py` callback remains a fixed illustrative prediction.
3. Supply measured installation, download, eviction and interruption costs. The model supports them, but the current run uses zero because no measured values were supplied.
4. Replace the preliminary epoch-boundary LRU/LFU proxies with the exact event-driven replacement semantics intended for the comparison.
5. Run multiple independent 10,000-slot seeds for every algorithm and report mean, standard deviation or confidence intervals.
6. Conduct sensitivity analysis for resource levels, fairness targets, V, epsilon, prediction windows and replacement costs.

Do not cite the one-seed comparison table as a statistically conclusive result. It is a reproducible baseline smoke comparison.

## Commands

```bash
python -m pip install -r requirements.txt
python -m compileall -q .
python -m pytest -q

# Proposed method, full horizon
python main.py --slots 10000 --seed 42 --quiet

# Select individual comparison variants
python main.py --slots 10000 --seed 42 --cache-algorithm lru --quiet
python main.py --slots 10000 --seed 42 --cache-algorithm lfu --quiet
python main.py --slots 10000 --seed 42 --selection-algorithm profit-only --quiet
python main.py --slots 10000 --seed 42 --selection-algorithm greedy --quiet

# Independent compute/bandwidth allocation grid (illustrative values)
python main.py --slots 10000 --seed 42 --allocation-mode independent --quiet

# Full multi-seed five-way comparison (can take considerable time)
python run_baseline_comparison.py --slots 10000 --runs 10 --base-seed 42
```
