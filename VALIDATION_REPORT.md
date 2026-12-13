# BTMP implementation validation report

## Build and test checks

- Source tree: complete project package (`BTMP_FULL_CODE`).
- Python bytecode compilation: passed (`python -m compileall -q .`).
- Automated tests: **31 passed** (`python -m pytest -q`).
- 500-slot smoke run: passed all built-in resource, request-accounting and simulation-state assertions.
- 10,000-slot run: passed all built-in resource, request-accounting and simulation-state assertions.
- Paper PDF: replaced the damaged embedded copy with the separate readable copy supplied alongside the project. The PDF opens and text extraction succeeds.

## 10,000-slot run (seed 42)

| Metric | Result |
|---|---:|
| Slots | 10,000 |
| Epochs | 500 |
| Total requests | 14,096 |
| Admitted / executed | 11,371 |
| Rejected | 2,725 |
| Successful executions | 11,371 |
| Execution failures | 0 |
| Total simulated profit | 15,257.60 |
| Average latency | 1.33115 |
| Average compute utilization | 0.38322 |
| Average bandwidth utilization | 0.38322 |
| Average cache utilization | 0.89800 |
| Class 1 completion ratio | 0.81266 (target 0.80) |
| Class 2 completion ratio | 0.80060 (target 0.80) |
| Total cache replacement cost | 0.00 |

These are outputs from one seeded run using the project's illustrative workload and cost assumptions. They are not measured paper results and do not establish statistical significance.

## Important research limitations (not hidden by passing tests)

1. The paper leaves several simulation inputs unspecified. The values in `experiment_setup.py` and `main.py` remain illustrative and need justification or sensitivity analysis.
2. The default cache replacement cost model is not configured with measured nonzero installation/eviction costs. The observed zero cost must not be interpreted as a real-world zero cost.
3. `ExperimentRunner` now supports independent repeated runs and numeric aggregation through an injected simulation factory. It intentionally does not pretend that algorithm names automatically switch the live simulation implementation. The caller must supply a factory that constructs each algorithm correctly.
4. LRU, LFU and profit-only selection baseline components are implemented as standalone components. They have not yet been integrated and validated as end-to-end competing simulation pipelines in `main.py`.
5. The 10,000-slot run validates execution at the paper's stated horizon, not exact reproduction of every reported experimental result. Multiple seeds, sensitivity analysis, baseline integration and equation-by-equation validation are still required before claiming reproduction.

## Commands

```bash
python -m pytest -q
python -m compileall -q .
python main.py --slots 500 --seed 42
python main.py --slots 10000 --seed 42
```
