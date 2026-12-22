# Corrected 10,000-slot simulation run summary (seed 42)

This report replaces the earlier pre-slot-constraint seed-42 result. The executor now enforces both the request's own sampled deadline and the 100 ms arrival-slot boundary.

## Timing model and calibration

- Slot duration: 100 ms.
- Latency calculator output: normalized latency units.
- Declared calibration: 1.0 normalized latency unit = 100 ms.
- Completion condition: `latency_units <= min(request.deadline, 1.0)`.
- Original calculated latency is retained for failures; no clipping is performed.
- This calibration is a declared simulation assumption, not hardware profiling.

## Experiment configuration

- Horizon: 10,000 slots (1,000 simulated seconds).
- Epoch length: 20 slots (500 epochs).
- Service classes: 5; configurations: 10; end devices: 10.
- Equal fairness target profile: q = [0.8, 0.8, 0.8, 0.8, 0.8].
- Proposed method, seed 42.
- Total requests: 4979; admitted: 3476; successful: 3311; execution failures: 165.

## Corrected response-time and feasibility metrics

| Metric | Result |
|---|---:|
| Mean response time (completed requests) | 80.793 ms |
| P95 response time (completed requests) | 95.062 ms |
| Completed response-time samples | 3311 |
| Executed requests within 100 ms slot | 96.58% |
| Slot-boundary failures (latency > 100 ms) | 119 |
| Request-deadline failures | 65 |
| Admission ratio | 69.81% |
| Overall success ratio | 66.50% |
| Net provider profit | 8325.077 normalized credits |
| Cache replacement cost | 2.273 normalized credits |

Slot-boundary and request-deadline failure counts may overlap. Response-time averages include completed requests only; failed requests are not silently removed from failure accounting.

## Validation

- Full pytest suite: 49 tests passed (see packaged validation log).
- 10,000-slot proposed-method run, seed 42: completed.
- Seven algorithm variants rerun for 10,000 slots using seeds 42, 43, and 44 (three-run preliminary comparison; the audit recommends at least five runs for final reporting).
- Per-seed raw metrics and three-seed aggregate statistics are in `slot_constrained_results/`.
- Graphs regenerated from the corrected run data in `slot_constrained_graphs/`.
