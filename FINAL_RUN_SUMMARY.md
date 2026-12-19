# Final five-class simulation run summary (seed 42, equal fairness targets)

The proposed method (`FPTAS-FACC + LR-PDH + FASRA`) completed `10,000` slots (`100 ms/slot`, `20 slots/epoch`, `500 epochs`, `1,000 s` simulated time) with `5` service classes, `10` configurations, `10` end devices, `S = 120` MB, `F = 100`, `W = 100`, `V = 10`, `epsilon = 0.1`, `R = 10`, and `lambda_k = 0.10` per class per slot.

| Metric | Result |
|---|---:|
| Net provider profit | 9,130.083 normalized credits |
| Requests | 4,979 |
| Admitted / executed requests | 3,875 |
| Successful requests | 3,403 |
| Execution failures | 472 |
| Admission ratio | 77.83% |
| Execution success ratio | 87.82% |
| Overall success ratio | 68.35% |
| Average latency | 1.0726 s |
| Compute utilization | 11.29% |
| Bandwidth utilization | 8.35% |
| Cache utilization | 99.33% |
| Cache replacement cost | 51.167 normalized credits |
| Installations / evictions | 277 / 272 |
| Replacement events per epoch | 1.098 |
| Cache hit ratio | 78.39% (3,903 hits / 1,076 misses) |
| Download / installation / eviction / interruption costs | 15.020 / 3.387 / 2.720 / 30.040 |

Class completion ratios (target `q_k = 0.80`):
- Class 1: `72.14%` (`720 / 998`)
- Class 2: `70.13%` (`723 / 1031`)
- Class 3: `68.45%` (`679 / 992`)
- Class 4: `64.15%` (`628 / 979`)
- Class 5: `66.70%` (`653 / 979`)

## Validation
- `python -m pytest -q`: 42 passed.
- 10,000-slot proposed-method run (`seed=42`): passed.
- 10-seed, 10,000-slot 5-algorithm comparison (`experiment_results/`): passed with zero `0` or `100%` output values across all 50 runs and 5 algorithm summaries.
- 15 PNG figures regenerated in `final_assumed_graphs/`.
