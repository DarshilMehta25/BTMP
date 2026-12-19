# Reproducibility close-out: inputs the paper does not provide

This is a source-grounded close-out, not a claim of exact paper reproduction.

## Specified by the paper

- Slot duration: 100 ms.
- Epoch length: 20 slots.
- Number of epochs: 500.
- Total horizon: 10,000 slots.
- Fairness study uses five service classes.
- Equal-target study: `q = [0.8, 0.8, 0.8, 0.8, 0.8]`.
- Heterogeneous-target study: `q = [0.90, 0.85, 0.80, 0.75, 0.70]`.
- Baselines: LRU + FASRA, LFU + FASRA, FPTAS-FACC + POS, and FPTAS-FACC + GRA.
- Multi-run results are to be averaged over independent random seeds.
- Cache transition costs are to be estimated from profiling/runtime measurements.

## Explicitly unspecified by Table 4

The paper prints `[To be specified]` for: number of service classes in the general setup, configurations per class, incoming requests per slot, cache capacity, compute capacity, bandwidth capacity, Lyapunov parameter `V`, fairness targets in the general setup, number of compute allocation levels, number of bandwidth allocation levels, LR-PDH iteration count, FPTAS `epsilon`, and number of independent runs.

The paper describes the five-class fairness targets separately, but does not provide the complete five-class configuration catalog, per-class workload distributions, infrastructure capacities, or all request price/deadline/accuracy distributions required to regenerate its numerical curves.

## Why these cannot be filled in by implementation

These are experimental facts/choices, not missing code constants. Guessing them would create a new illustrative experiment, not recover the paper's experiment. Appendix B also requires per-configuration profiling and runtime measurements (download/install/eviction/interruption overheads and unit monetary costs); those measurements cannot be inferred from the source code or PDF.

## Existing implementation qualifications

- The included runnable scenario is a two-class illustrative workload, not the paper's five-class fairness experiment.
- The earlier one-seed, 10,000-slot baseline comparison is a smoke comparison, not a statistical result.
- The LRU/LFU implementations are epoch-placement approximations, not a faithful event-driven cache-miss/eviction reproduction of the described policies.
- The fixed prediction callback in `main.py` is illustrative; the paper's historical forecasting and Beta-smoothed estimation need to be connected to runtime telemetry before the slow-timescale experiment can be called fully reproduced.
- Cache replacement costs default to zero in the included run because no measured coefficients/overheads were provided.

## Required inputs to close the empirical reproduction

Populate `paper_experiment_parameters.template.json` with author-provided or independently measured parameters. For cache costs, provide per-configuration profiling records and unit cost coefficients. Then run the five-class equal-target and heterogeneous-target experiments, all five baselines, and multiple independent 10,000-slot seeds. Preserve the parameter file and raw per-seed CSVs with the reported results.
