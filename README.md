# BTMP — Fairness-Aware Configuration Caching and Resource Optimization

This repository contains the Python simulation, algorithms, tests, and research PDF for the collaborative edge-inference study.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python main.py --slots 500 --seed 42
```

## Full experiment and comparisons

```bash
python main.py --slots 10000 --seed 42 --quiet
python run_baseline_comparison.py --slots 10000 --runs 10 --base-seed 42
```

The comparison runner executes five variants with common seeds and writes per-run and aggregate CSV files. `--cache-algorithm` selects `fptas`, `lru`, or `lfu`; `--selection-algorithm` selects `lr-pdh`, `greedy`, or `profit-only`. `--allocation-mode independent` uses the Cartesian product of separately specified compute and bandwidth levels.

## Reproducibility qualification

The paper's Table 4 leaves most numeric simulation parameters unspecified. Values in `experiment_setup.py` are explicit illustrative assumptions, not values recovered from the paper. The current default setup has two service classes; the paper's separate fairness study describes five classes. Cache prediction values in `main.py` are still fixed illustrative forecasts, and cache replacement costs remain zero until measured cost inputs are supplied. LRU/LFU are currently epoch-boundary placement proxies rather than exact event-driven cache-miss implementations.

Read `FINAL_VALIDATION_REPORT.md` before interpreting results or describing this project as a full paper reproduction.
