# Final verification log

- Source basis: user-uploaded `Classes(1).zip`.
- Core correction: executor now enforces request deadline AND 100 ms slot duration.
- Unit contract: 1 normalized latency unit = 100 ms (declared simulation calibration; not hardware profiling).
- Latency is never capped. Original calculated latency is preserved for failed requests.
- Completed-only response-time mean/P95 are reported in milliseconds.
- Slot-boundary and request-deadline failures are separately counted; counts may overlap.
- Full simulation: proposed method, 10,000 slots, seed 42.
- Baseline comparison: 7 algorithms × 3 seeds (42, 43, 44) × 10,000 slots = 21 completed runs; preliminary replication only, below the audit's recommended minimum of five.
- Raw run rows: 21; aggregate algorithm rows: 7.
- Generated and PNG-validated graphs: 24 standalone images (18 core metrics plus 5 additional 3D/2D and slot-visibility views).
- All seven algorithm mean response times below 100 ms: True.
- All seven algorithm P95 response times below 100 ms: True.
- All slot completion ratios in [0,1]: True.
- Full pytest suite: 49 passed.
- Additional 10,000-slot seed-42 proposed-method run completed and JSON summary regenerated.

## Three-seed mean response-time audit

         algorithm  mean_response_time_ms_mean  mean_response_time_ms_std  p95_response_time_ms_mean  slot_completion_ratio_mean
FPTAS-FACC + FASRA                   80.867644                   0.065659                  95.155933                    0.964126
       LRU + FASRA                   82.655639                   0.107329                  96.965142                    0.597751
       LFU + FASRA                   80.897461                   0.107027                  95.048579                    0.967140
  FPTAS-FACC + POS                   80.867644                   0.065659                  95.155933                    0.964126
  FPTAS-FACC + GRA                   80.867644                   0.065659                  95.155933                    0.964126
            DisCNN                   85.767965                   0.381179                  98.210915                    0.405698
    AirMUA + FASRA                   80.837437                   0.068017                  95.132228                    0.962190

## Limitations
The project does not contain empirical hardware profiling to identify seconds per normalized latency unit. The 100 ms conversion is therefore a transparent simulation calibration. Heterogeneous fairness and parameter-sweep result folders from the uploaded archive are retained under `LEGACY_pre_slot_constraint_*` names because they have not been rerun under this corrected executor and must not be mistaken for corrected results.


## Source parameter audit

- Included the exact user-supplied six-page parameter/citation matrix in `Papers/`.
- All 15 Table 4 parameters are mapped in `PARAMETER_PROVENANCE_AUDIT.md`.
- M=20, E=500, T=10,000 and 100-ms slot duration are retained from the source-paper setup prose.
- Both source-paper five-class fairness profiles are retained.
- F=100 and W=100 remain normalized units; no false GHz/MHz conversion.
- GF/GW are extracted as three compute levels [25,40,55] and three bandwidth levels [20,35,50].
- Synthetic configuration accuracy/storage and normalized compute/feature-map workloads are labelled as such.
- 3-run 95% confidence intervals now use the Student-t critical value for df=2 (4.303), not the normal 1.96 multiplier.
- Heterogeneous and parameter-sweep outputs are retained under `LEGACY_*` until rerun under the corrected slot constraint.
- `run_baseline_comparison.py` defaults to 5 seeds for future experiments; included data remains 3 seeds and preliminary.


3D visibility update: all 3D graph outputs now use a side-by-side full-range overview and magnified high-performance cluster. Both scatter and bar variants are included; zoom labels are numbered with a mapping key, and connector lines identify original data coordinates. All four 3D PNG outputs were decoded and validated.
