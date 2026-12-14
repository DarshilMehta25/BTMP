# Final assumed-parameter run (seed 42)

The proposed method completed 10,000 slots (100 ms/slot; 20 slots/epoch; 500 epochs).

| Metric | Result |
|---|---:|
| Net provider profit | 15,235.659 normalized credits |
| Requests | 14,096 |
| Successful requests | 11,362 |
| Admission ratio | 80.60% |
| Average latency | 1.3317 |
| Compute utilization | 38.29% |
| Bandwidth utilization | 38.29% |
| Cache utilization | 89.79% |
| Cache replacement cost | 10.741 normalized credits |
| Installations / evictions | 44 / 42 |
| Replacement events per epoch | 0.172 |
| Cache hit ratio | 98.00% |
| Download / installation / eviction / interruption costs | 3.330 / 0.751 / 0 / 6.660 |

Class completion ratios: Class 1 = 81.15%; Class 2 = 80.05%.

## Validation
- `python -m compileall -q .`: passed.
- `python -m pytest -q`: 37 passed.
- 500-slot smoke test: passed.
- 10,000-slot proposed-method run: passed.
- Five-algorithm comparison: one common seed (42) completed and exported. A multi-seed attempt was interrupted by the execution time limit, so the included comparison CSV is explicitly a single-seed result, not a multi-run average.

## Interpretation
The earlier zero replacement cost was caused by not passing a cost model into `CacheManager` and by leaving configuration installation/interruption metadata at zero. This version prices actual cache transitions and deducts the cost from net provider profit. Eviction cost remains zero by the explicit stateless-model assumption permitted in Appendix B. The replacement-event rate is measured from actual installations plus evictions; it is not an invented nonzero constant.
