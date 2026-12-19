# Parameter provenance and implementation audit

Source basis: the supplied `Papers/BTMP_5Class_Complete_Audited_Parameter_Citation_Matrix.pdf`,
the included base paper `Detailed_Fairness_Aware_Configuration_Caching_and_Resource_Optimization.pdf`,
and the current implementation. This file distinguishes direct paper values from project choices.

## Source-paper Table 4 — all 15 rows retained

| # | Table 4 parameter | Value used in this project | Provenance / interpretation |
|---:|---|---|---|
| 1 | Number of service classes, K | 5 | Selected five-class setup, consistent with the base paper's fairness experiment (printed p.44). |
| 2 | DNN configurations per class | 2 (10 total) | Project design choice; not a universal paper value. |
| 3 | Incoming requests per slot | Poisson, λk = 0.1 per class per slot | Project assumption. Expected total = 0.5 requests/slot, not a fixed realized count. |
| 4 | Cache capacity, S | 120 MB-equivalent | Project setting, adapted to literature scale; not copied as an exact literature value. |
| 5 | Computation capacity, F | 100 normalized compute units | Project setting. Do not relabel as 20 GHz. |
| 6 | Bandwidth capacity, W | 100 normalized bandwidth units | Project setting. Do not relabel as 20 MHz. |
| 7 | Epoch length, M | 20 slots | Directly specified in base-paper setup prose, printed p.43. |
| 8 | Lyapunov parameter, V | 10; sweep [1, 5, 10, 20, 50] | Project baseline and sensitivity grid; code passes V to the objective. |
| 9 | Fairness target, qk | Equal [0.8, 0.8, 0.8, 0.8, 0.8]; heterogeneous [0.90, 0.85, 0.80, 0.75, 0.70] | Both profiles directly specified in base-paper Section C.2, printed p.44. Run as separate experiments. |
| 10 | Compute allocation levels, GF | 3 levels: [25, 40, 55] | Extracted from `main.py`; normalized project allocation grid. |
| 11 | Bandwidth allocation levels, GW | 3 levels: [20, 35, 50] | Extracted from `main.py`; normalized project allocation grid. |
| 12 | LR-PDH maximum iterations, R | 10; sweep [2, 4, 6, 8, 10] | Project implementation choice; step-size sequence is in `main.py`. |
| 13 | FPTAS ε | 0.1; sweep [0.05, 0.10, 0.20, 0.30] | Project baseline; code passes ε to FPTAS scaling. |
| 14 | Simulation horizon, T | 10,000 slots | Directly specified in base-paper setup prose, printed p.43. |
| 15 | Independent simulation runs | 3 completed seeds: 42, 43, 44 | Preliminary only. The supplied audit recommends ≥5 and preferably 10+ where runtime permits. Do not call these final statistical results. |

The source paper's Table 4 prints “[To be specified]” for the values; M=20 and T=10,000 are supplied in the prose immediately after the table. The paper also states 100-ms slots and E=500 epochs. Therefore:
- slot duration = 100 ms;
- M=20 gives 2 seconds per epoch;
- E=500 gives 10,000 slots;
- simulated horizon = 1,000 seconds (16 min 40 sec).

## Supplementary system and workload inputs

| Input | Current code value | Status |
|---|---|---|
| End devices | 10 total, 2 per class | Controlled project testbed choice; literature supports scale only. |
| DNN families / configurations | 5 families; 10 configurations, 2 per class | Project design. |
| Configuration storage (MB) | [20, 25, 25, 30, 20, 30, 25, 35, 20, 30] | Synthetic project metadata; plausible footprint scale, not measured serialized model sizes. |
| Configuration accuracy metadata | [0.92, 0.98, 0.92, 0.98, 0.87, 0.93, 0.82, 0.88, 0.82, 0.88] | Synthetic metadata, not benchmarked accuracy on named datasets. |
| Compute workload d_kv | [14, 22, 16, 26, 14, 24, 16, 28, 14, 25] normalized units | Extracted from code; synthetic/normalized, not FLOPs or cycles. |
| Feature-map workload o_kv | [4, 7, 5, 8, 4, 7, 5, 9, 4, 8] normalized units | Extracted from code; synthetic/normalized, not measured bytes. |
| Minimum-accuracy request ranges | class 1–2: [0.85,0.95], class 3: [0.80,0.90], class 4–5: [0.75,0.85] | Code-generated request metadata. |
| Request deadline ranges | classes 1–3: [0.85,1.75]; classes 4–5: [0.90,1.80] normalized latency units | Extracted from code. The slot feasibility rule additionally enforces ≤1.0 normalized unit. |
| Spectral efficiency | [1.4, 2.6] | Code-generated project range; no universal literature range. |
| Per-class arrival rate | 0.1 requests/class/slot | Project assumption; Poisson arrivals. Expected total over 10,000 slots = 5,000. |
| Compute / bandwidth unit prices | 0.01 normalized credits/unit | Project economics assumption, not a published tariff. |
| FPTAS one-per-class constraint | Enabled | Project algorithm setting. |
| Demand prediction | 8-epoch history; amplitude 0.4; period 15 epochs | Project design settings. |

## Cache replacement cost assumptions (Appendix B inputs)

The code includes normalized-credit assumptions rather than paper-prescribed universal coefficients:
- download unit cost: 0.002 normalized credits/MB (active in `CacheReplacementCost`);
- installation-time cost: 0.03 normalized credits/second (active);
- installation-energy cost: 0.000002 normalized credits/J (active);
- per-configuration eviction cost: 0.01 normalized credits/configuration (active);
- interruption loss: 0.004 normalized credits/MB (active).

The 500-Mbps download-link value in the earlier parameter manifest is **not wired into the current cost calculation** and is now marked `null` with an explicit status. The current model applies the per-MB download price directly; it does not calculate download duration from link bandwidth. Do not claim that download duration is modeled.

Per-configuration metadata is generated as `installation_time = 0.015 × storage_MB` seconds, `installation_energy = 35 W × installation_time` joules, `eviction_cost = 0.01` normalized credits, and `interruption_loss = 0.004 × storage_MB` normalized credits. These are synthetic assumptions, not measured values.


These coefficients are project assumptions and must be replaced by measured deployment data before making empirical cost claims. The base paper Appendix B (printed p.42) provides the cost structure/formulas, not universal numerical coefficients.

## Slot-constrained latency model

The latency calculator returns normalized latency units. The implementation uses the explicit calibration:
`1.0 normalized latency unit = 100 ms`.

A request is marked completed only when:
`calculated_latency_units <= min(sampled_request_deadline_units, 1.0)`.

The calculated value is not clipped. Failed-request latency is retained. The 100-ms conversion is a simulation calibration, not hardware profiling. Mean/P95 response time are calculated over completed requests; slot feasibility and failure counts are reported separately.

## Reproducibility status

- Completed equal-fairness comparison in this package: 7 algorithms × 3 seeds (42–44) × 10,000 slots = 21 runs.
- This is preliminary replication, below the audit's recommended minimum of five runs.
- The 3-run confidence intervals use the two-sided 95% Student-t critical value (df=2), not a normal 1.96 multiplier.
- Do not describe the current three-seed results as final statistical validation.
- The legacy heterogeneous and parameter-sweep folders were not rerun under the slot-constrained executor and remain clearly marked `LEGACY`.
