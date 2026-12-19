# Slot-constrained response-time model

## Unit contract
`LatencyCalculator` returns normalized latency units because compute, bandwidth,
feature-map size, and local inference parameters are normalized inputs. The
repository does not contain hardware profiling sufficient to derive seconds
from those values. The updated experiment therefore declares a transparent
calibration: **1.0 normalized latency unit = 0.1 seconds = 100 ms**.

This is a model calibration for interpreting the simulation, not an empirical
measurement of device latency.

## Execution rule
A request admitted in a slot is marked completed only if:

`calculated_latency_units <= min(sampled_request_deadline_units, 1.0)`

The `1.0` bound is the 100 ms slot duration expressed in normalized units.
The original calculated latency is retained on both successful and failed
requests. No latency value is clipped or rescaled before feasibility testing.

## Reporting
- Mean and P95 response times are calculated over completed requests.
- Convert normalized units to milliseconds using `latency_units * 100`.
- Slot-deadline failures (`latency > 1.0`) and request-deadline failures
  (`latency > sampled deadline`) are counted separately; the categories may
  overlap.
- `slot_completion_ratio` is the fraction of executed requests whose latency
  did not exceed the 100 ms slot duration.
- The historical `mean_*_service_time_s` field names are retained for
  compatibility, but their values are normalized latency units, not seconds.

## Experiment provenance
The corrected baseline comparison uses the source package's seven algorithm
variants, the 10,000-slot horizon, equal fairness targets, and seeds 42, 43,
and 44. All algorithms receive the same seed values. The CSV files preserve
per-seed metrics and the aggregated summary reports mean, sample standard
deviation, and a t-based 95% confidence interval (df=2).
