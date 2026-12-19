# Corrected graph index

All charts in `slot_constrained_graphs/` are standalone PNGs and can be opened individually.

- `16a_3d_all_algorithms_readable.png`: full seven-algorithm 3D overview.
- `16b_3d_high_performance_zoom.png`: separate zoom of five high-performing variants.
- `16c_profit_vs_success_2d_companion.png`: 2D companion without 3D perspective distortion.
- `18a_response_time_ms_with_slot_boundary.png`: response time in calibrated ms with 100-ms line and Student-t confidence intervals.
- `18b_slot_feasibility_ratio.png`: fraction of executed requests that satisfy the 100-ms slot limit.

The 3D markers may be visually offset where multiple algorithms have nearly identical coordinates; connector lines point back to the actual coordinates. Numerical results remain in `slot_constrained_results/*.csv`.

**Replication warning:** the included comparison has three seeds (42–44) and is preliminary. The supplied parameter audit recommends at least five, preferably ten or more runs where feasible. Do not present these results as final statistical validation.

- `17_profit_fairness_full_and_zoomed.png`: full-range comparison on the left and a zoomed, separately labelled high-profit cluster on the right. FPTAS-FACC + FASRA is highlighted. Marker offsets in the zoom panel are visual only; connector lines indicate the underlying exact coordinates. Recreate with `python plot_profit_fairness_zoom.py`.


## Updated 3D figures (full view + zoom in the same image)

Every 3D comparison now uses a two-panel layout: the left panel shows the full seven-algorithm range and the right panel magnifies the high-performance cluster. No 3D deliverable is zoom-only.

- `16_3d_profit_success_fairness.png`: primary two-panel 3D scatter comparison.
- `16a_3d_all_algorithms_readable.png`: same full-range + zoom 3D scatter layout, retained under the descriptive filename.
- `16b_3d_high_performance_zoom.png`: two-panel contextual zoom version (not a standalone zoom-only plot).
- `16c_3d_bar_full_and_zoom.png`: two-panel 3D bar comparison, with separated bars and connector stems in the zoom panel.
- `16d_profit_vs_success_2d_companion.png`: 2D companion for easier non-perspective comparison.

In each zoom panel, numbered markers map to the small key below the panel. FPTAS-FACC + FASRA is identified as marker 1 and highlighted with a star in the 3D scatter. Visual offsets in zoom panels are not data changes; connector lines point to the original summary coordinates.
