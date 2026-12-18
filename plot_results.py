"""Generate presentation-ready plots from the multi-seed 5-class summary."""

import argparse
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

ORDER = [
    "FPTAS-FACC + FASRA",
    "LRU + FASRA",
    "LFU + FASRA",
    "FPTAS-FACC + POS",
    "FPTAS-FACC + GRA",
    "DisCNN",
    "AirMUA + FASRA",
]
LABELS = [
    "FPTAS-FACC + FASRA",
    "LRU + FASRA",
    "LFU + FASRA",
    "FPTAS-FACC + POS",
    "FPTAS-FACC + GRA",
    "DisCNN",
    "AirMUA + FASRA",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="experiment_results")
    parser.add_argument("--output-dir", default="final_assumed_graphs")
    args = parser.parse_args()

    data_dir = ROOT / args.data_dir
    raw_path = data_dir / "baseline_comparison_runs.csv"
    summary_path = data_dir / "baseline_comparison_summary.csv"
    out_dir = ROOT / args.output_dir

    if not raw_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(
            f"Required raw and summary CSV files are missing in {data_dir}."
        )

    raw = pd.read_csv(raw_path)
    df = pd.read_csv(summary_path)
    num_seeds = int(raw["seed"].nunique())
    num_algos = len(ORDER)
    if len(df) != num_algos or df["algorithm"].nunique() != num_algos:
        raise ValueError(
            f"Expected exactly {num_algos} aggregated algorithm rows; got {len(df)} rows."
        )
    if set(df["algorithm"]) != set(ORDER):
        raise ValueError(
            f"Algorithm names in summary do not match the expected {num_algos} baselines."
        )
    if len(raw) != num_algos * num_seeds:
        raise ValueError(
            f"Expected {num_algos * num_seeds} raw rows ({num_algos} algorithms x {num_seeds} seeds); got {len(raw)}."
        )

    df = df.set_index("algorithm").loc[ORDER].reset_index()

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    plt.rcParams.update({
        "figure.figsize": (10.5, 6),
        "font.size": 10,
        "axes.titlesize": 14,
        "axes.labelsize": 11,
        "savefig.dpi": 300,
    })

    def vals(metric):
        col = metric + "_mean"
        if col not in df.columns:
            raise KeyError(f"Missing summary metric: {col}")
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        if not np.isfinite(v).all():
            raise ValueError(f"Non-finite values in {col}")
        return v

    def errs(metric):
        col = metric + "_std"
        if col not in df.columns:
            return None
        e = pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy(float)
        if (e < 0).any() or not np.isfinite(e).all():
            raise ValueError(f"Invalid standard deviations in {col}")
        return e

    def bar(metric, title, ylabel, filename, percent=False):
        y = vals(metric) * (100 if percent else 1)
        e = errs(metric)
        if e is not None:
            e = e * (100 if percent else 1)
        fig, ax = plt.subplots()
        x = np.arange(len(ORDER))
        bars = ax.bar(x, y, color="#4472C4", edgecolor="black", linewidth=0.5)
        ax.set_xticks(x, LABELS, rotation=15, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Algorithm")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ymin = min(0, float(np.min(y - (e if e is not None else 0))))
        ymax = float(np.max(y + (e if e is not None else 0)))
        pad = max((ymax - ymin) * 0.16, abs(ymax) * 0.06, 0.05)
        ax.set_ylim(ymin, ymax + pad)
        for b, value in zip(bars, y):
            ax.annotate(
                f"{value:.3f}" if abs(value) < 10 else f"{value:,.1f}",
                (b.get_x() + b.get_width() / 2, b.get_height()),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
        fig.tight_layout()
        fig.savefig(out_dir / filename, bbox_inches="tight")
        plt.close(fig)

    seed_tag = f"({num_seeds} Seeds)"
    bar("total_profit", f"Mean Total Provider Profit {seed_tag}", "Normalized profit credits", "01_total_profit.png")
    bar("average_profit_per_slot", f"Mean Profit per Slot {seed_tag}", "Normalized profit credits / slot", "02_profit_per_slot.png")
    bar("successful_requests", f"Mean Successful Requests {seed_tag}", "Successful requests", "03_successful_requests.png")
    bar("admission_ratio", f"Mean Request Admission Ratio {seed_tag}", "Admission ratio (%)", "04_admission_ratio.png", True)
    # bar("average_latency", f"Mean Inference Latency {seed_tag}", "Latency (seconds)", "05_average_latency.png")
    bar("compute_utilization", f"Mean Compute Resource Utilization {seed_tag}", "Utilization (%)", "06_compute_utilization.png", True)
    bar("bandwidth_utilization", f"Mean Bandwidth Resource Utilization {seed_tag}", "Utilization (%)", "07_bandwidth_utilization.png", True)
    bar("cache_utilization", f"Mean Configuration Cache Utilization {seed_tag}", "Utilization (%)", "08_cache_utilization.png", True)

    # 9: grouped bars show class-wise mean completion ratios for all 5 service classes.
    class_cols = [
        c for c in ("class_1_completion_ratio", "class_2_completion_ratio",
                    "class_3_completion_ratio", "class_4_completion_ratio",
                    "class_5_completion_ratio")
        if f"{c}_mean" in df.columns
    ]
    class_colors = ["#4472C4", "#ED7D31", "#A5A5A5", "#FFC000", "#5B9BD5"]
    x = np.arange(len(ORDER))
    k_count = len(class_cols)
    w = 0.78 / max(1, k_count)
    fig, ax = plt.subplots()
    for j, metric in enumerate(class_cols):
        y = vals(metric) * 100
        offset = (j - (k_count - 1) / 2.0) * w
        ax.bar(
            x + offset,
            y,
            w,
            label=f"Class {j + 1}",
            color=class_colors[j % len(class_colors)],
            edgecolor="black",
            linewidth=0.35,
        )
    ax.set_xticks(x, LABELS, rotation=15, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Completion ratio (%)")
    ax.set_xlabel("Algorithm")
    ax.set_title(f"Service-Class Completion Ratio {seed_tag}")
    ax.legend(ncol=min(5, k_count))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_dir / "09_class_wise_fairness.png", bbox_inches="tight")
    plt.close(fig)

    # 10: grouped bars compare compute and bandwidth utilization.
    fig, ax = plt.subplots()
    w = 0.36
    for j, (metric, label, color) in enumerate([
        ("compute_utilization", "Compute", "#4472C4"),
        ("bandwidth_utilization", "Bandwidth", "#ED7D31"),
    ]):
        ax.bar(
            x + (j - 0.5) * w,
            vals(metric) * 100,
            w,
            label=label,
            color=color,
            edgecolor="black",
            linewidth=0.4,
        )
    ax.set_xticks(x, LABELS, rotation=15, ha="right")
    ax.set_ylabel("Utilization (%)")
    ax.set_xlabel("Algorithm")
    ax.set_title(f"Compute vs Bandwidth Utilization {seed_tag}")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_dir / "10_compute_vs_bandwidth.png", bbox_inches="tight")
    plt.close(fig)

    bar("cache_replacement_cost", f"Mean Cache Replacement Cost {seed_tag}", "Normalized profit credits", "11_cache_replacement_cost.png")
    bar("cache_replacement_rate_per_epoch", f"Mean Cache Replacement Events per Epoch {seed_tag}", "Events per epoch", "12_cache_replacement_rate.png")
    bar("cache_hit_ratio", f"Mean Cache Hit Ratio {seed_tag}", "Hit ratio (%)", "13_cache_hit_ratio.png", True)

    # 14: grouped bars show mean replacement-cost components.
    fig, ax = plt.subplots()
    w = 0.19
    components = [
        ("cache_cost_download", "Download", "#4472C4"),
        ("cache_cost_installation", "Installation", "#ED7D31"),
        ("cache_cost_eviction", "Eviction", "#A5A5A5"),
        ("cache_cost_interruption", "Interruption", "#70AD47"),
    ]
    for j, (metric, label, color) in enumerate(components):
        ax.bar(
            x + (j - 1.5) * w,
            vals(metric),
            w,
            label=label,
            color=color,
            edgecolor="black",
            linewidth=0.35,
        )
    ax.set_xticks(x, LABELS, rotation=15, ha="right")
    ax.set_ylabel("Normalized profit credits")
    ax.set_xlabel("Algorithm")
    ax.set_title(f"Cache Replacement Cost Components {seed_tag}")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_dir / "14_cache_cost_breakdown.png", bbox_inches="tight")
    plt.close(fig)

    # 15: one point per algorithm using mean values.
    xs = vals("successful_requests")
    ys = vals("total_profit")
    fig, ax = plt.subplots()
    ax.scatter(xs, ys, s=90, edgecolors="black", linewidths=0.6, zorder=3)
    offsets = [
        (-16, 12),   # FPTAS-FACC + FASRA
        (10, -12),   # LRU + FASRA
        (-12, 10),   # LFU + FASRA
        (-12, 26),   # FPTAS-FACC + POS
        (-18, -12),  # FPTAS-FACC + GRA
        (10, -10),   # DisCNN
        (14, -20),   # AirMUA + FASRA
    ]
    for i, label in enumerate(LABELS):
        dx, dy = offsets[i % len(offsets)]
        ax.annotate(
            label,
            (xs[i], ys[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left" if dx > 0 else "right",
            fontsize=8,
            arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.7},
        )
    x_pad = max(30.0, (float(np.max(xs)) - float(np.min(xs))) * 0.14)
    y_pad = max(150.0, (float(np.max(ys)) - float(np.min(ys))) * 0.14)
    ax.set_xlim(float(np.min(xs)) - x_pad, float(np.max(xs)) + x_pad)
    ax.set_ylim(float(np.min(ys)) - y_pad, float(np.max(ys)) + y_pad)
    ax.set_title(f"Mean Total Profit vs Mean Successful Requests {seed_tag}")
    ax.set_xlabel("Mean successful requests")
    ax.set_ylabel("Mean total profit (normalized credits)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "15_profit_vs_success.png", bbox_inches="tight")
    plt.close(fig)

    # 16: Two-panel 3D bar graph (Full Overview + Zoomed High-Performance Cluster)
    # so every algorithm's performance is clearly visible without overlap.
    if not class_cols:
        raise KeyError("Missing class completion ratio columns needed to compute fairness.")
    class_matrix = np.column_stack([vals(col) for col in class_cols])
    k_classes = class_matrix.shape[1]
    fairness_pct = (
        (class_matrix.sum(axis=1) ** 2)
        / (k_classes * (class_matrix ** 2).sum(axis=1))
    ) * 100.0

    success_col = "overall_success_ratio" if "overall_success_ratio_mean" in df.columns else "admission_ratio"
    success_pct = vals(success_col) * 100.0
    profits = vals("total_profit")

    algo_colors = [
        "#4472C4",
        "#ED7D31",
        "#70AD47",
        "#FFC000",
        "#9E480E",
        "#7030A0",
        "#17BECF",
    ]
    fig = plt.figure(figsize=(16, 7.5))

    # Left panel: Full 3D overview of all 7 algorithms
    ax1 = fig.add_subplot(121, projection="3d")
    x_span_3d = max(1.0, float(np.max(success_pct) - np.min(success_pct)))
    y_span_3d = max(0.05, float(np.max(fairness_pct) - np.min(fairness_pct)))
    p_span_3d = max(100.0, float(np.max(profits) - np.min(profits)))
    z_base_1 = float(np.min(profits)) - 0.18 * p_span_3d
    dx_bar_1 = 0.032 * x_span_3d
    dy_bar_1 = 0.032 * y_span_3d
    for i, label in enumerate(LABELS):
        color = algo_colors[i % len(algo_colors)]
        ax1.bar3d(
            success_pct[i] - dx_bar_1 / 2.0,
            fairness_pct[i] - dy_bar_1 / 2.0,
            z_base_1,
            dx_bar_1,
            dy_bar_1,
            profits[i] - z_base_1,
            color=color,
            edgecolor="black",
            linewidth=0.5,
            alpha=0.88,
            shade=True,
        )
        ax1.scatter([], [], [], color=color, s=90, edgecolors="black", linewidths=0.6, label=label)

    # Label the separated outliers + cluster callout on the full overview
    for i, label in enumerate(LABELS):
        if label in ("DisCNN", "LRU + FASRA"):
            ax1.text(
                success_pct[i],
                fairness_pct[i],
                profits[i] + 0.08 * p_span_3d,
                f"{label}\n({profits[i]:,.0f})",
                fontsize=7.5,
                ha="center",
            )
    ax1.text(
        float(np.mean([success_pct[i] for i, l in enumerate(LABELS) if l not in ("DisCNN", "LRU + FASRA")])) - 0.14 * x_span_3d,
        float(np.mean([fairness_pct[i] for i, l in enumerate(LABELS) if l not in ("DisCNN", "LRU + FASRA")])),
        float(np.max(profits)) + 0.08 * p_span_3d,
        "Top-5 Cluster\n(see right zoom)",
        fontsize=8,
        ha="center",
        fontweight="bold",
    )
    ax1.set_xlim(float(np.min(success_pct)) - 0.10 * x_span_3d, float(np.max(success_pct)) + 0.10 * x_span_3d)
    ax1.set_ylim(float(np.min(fairness_pct)) - 0.10 * y_span_3d, float(np.max(fairness_pct)) + 0.10 * y_span_3d)
    ax1.set_zlim(z_base_1, float(np.max(profits)) + 0.18 * p_span_3d)
    ax1.set_xlabel("Overall success ratio (%)", labelpad=9)
    ax1.set_ylabel("Fairness index (%)", labelpad=10)
    ax1.set_zlabel("Mean total profit (credits)", labelpad=9)
    ax1.set_title(f"All 7 Algorithms Overview {seed_tag}", pad=12)
    ax1.view_init(elev=24, azim=-32)
    ax1.legend(loc="upper left", fontsize=7.5)

    # Right panel: Zoomed 3D bar view of the high-performance cluster
    ax2 = fig.add_subplot(122, projection="3d")
    cluster_indices = [
        i for i, label in enumerate(LABELS)
        if label not in ("DisCNN", "LRU + FASRA")
    ]
    if not cluster_indices:
        cluster_indices = list(range(len(LABELS)))
    cx = success_pct[cluster_indices]
    cy = fairness_pct[cluster_indices]
    cp = profits[cluster_indices]
    cx_span = max(0.5, float(np.max(cx) - np.min(cx)))
    cy_span = max(0.05, float(np.max(cy) - np.min(cy)))
    cp_span = max(100.0, float(np.max(cp) - np.min(cp)))
    z_base_2 = float(np.min(cp)) - 0.35 * cp_span
    dx_bar_2 = 0.055 * cx_span
    dy_bar_2 = 0.055 * cy_span

    zoom_shifts = {
        "LFU + FASRA":        ( 0.00 * cx_span,  0.07 * cy_span, 0.14 * cp_span),
        "FPTAS-FACC + GRA":   (-0.22 * cx_span,  0.04 * cy_span, 0.42 * cp_span),
        "FPTAS-FACC + FASRA": ( 0.04 * cx_span,  0.00 * cy_span, 0.24 * cp_span),
        "AirMUA + FASRA":     (-0.04 * cx_span, -0.15 * cy_span, 0.09 * cp_span),
        "FPTAS-FACC + POS":   ( 0.06 * cx_span,  0.02 * cy_span, 0.17 * cp_span),
    }

    for i in cluster_indices:
        label = LABELS[i]
        color = algo_colors[i % len(algo_colors)]
        ax2.bar3d(
            success_pct[i] - dx_bar_2 / 2.0,
            fairness_pct[i] - dy_bar_2 / 2.0,
            z_base_2,
            dx_bar_2,
            dy_bar_2,
            profits[i] - z_base_2,
            color=color,
            edgecolor="black",
            linewidth=0.55,
            alpha=0.90,
            shade=True,
        )
        sx, sy, sz = zoom_shifts.get(label, (0.0, 0.0, 0.12 * cp_span))
        ax2.text(
            success_pct[i] + sx,
            fairness_pct[i] + sy,
            profits[i] + sz,
            f"{label}\n({profits[i]:,.1f})",
            fontsize=7.5,
            ha="center",
            zorder=20,
        )

    ax2.set_xlim(float(np.min(cx)) - 0.18 * cx_span, float(np.max(cx)) + 0.18 * cx_span)
    ax2.set_ylim(float(np.min(cy)) - 0.18 * cy_span, float(np.max(cy)) + 0.18 * cy_span)
    ax2.set_zlim(z_base_2, float(np.max(cp)) + 0.48 * cp_span)
    ax2.set_xlabel("Overall success ratio (%)", labelpad=9)
    ax2.set_ylabel("Fairness index (%)", labelpad=10)
    ax2.set_zlabel("Mean total profit (credits)", labelpad=9)
    ax2.set_title(f"Zoomed High-Performance Cluster {seed_tag}", pad=12)
    ax2.view_init(elev=24, azim=-24)

    fig.suptitle(f"3D Bar: Total Profit, Success Ratio & Fairness {seed_tag}", fontsize=14, y=0.98)
    fig.tight_layout()
    fig.savefig(out_dir / "16_3d_profit_success_fairness.png", bbox_inches="tight")
    plt.close(fig)

    # 17: point graph of Total Profit vs Fairness (just like profit vs success).
    fig, ax = plt.subplots()
    for i, label in enumerate(LABELS):
        ax.scatter(
            fairness_pct[i],
            profits[i],
            s=95,
            color=algo_colors[i % len(algo_colors)],
            edgecolors="black",
            linewidths=0.6,
            zorder=3,
        )
    fairness_offsets = [
        (-16, -2),   # FPTAS-FACC + FASRA
        (12, 8),     # LRU + FASRA
        (-16, 8),    # LFU + FASRA
        (-16, 18),   # FPTAS-FACC + POS
        (12, -16),   # FPTAS-FACC + GRA
        (12, 14),    # DisCNN
        (-16, -18),  # AirMUA + FASRA
    ]
    for i, label in enumerate(LABELS):
        dx, dy = fairness_offsets[i % len(fairness_offsets)]
        ax.annotate(
            label,
            (fairness_pct[i], profits[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left" if dx > 0 else "right",
            fontsize=8,
            arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.7},
        )
    x_span = max(0.02, float(np.max(fairness_pct) - np.min(fairness_pct)))
    y_span = max(100.0, float(np.max(profits) - np.min(profits)))
    ax.set_xlim(float(np.min(fairness_pct)) - 0.32 * x_span, float(np.max(fairness_pct)) + 0.32 * x_span)
    ax.set_ylim(float(np.min(profits)) - 0.14 * y_span, float(np.max(profits)) + 0.16 * y_span)
    ax.set_title(f"Mean Total Profit vs Mean Fairness {seed_tag}")
    ax.set_xlabel("Mean fairness index (%)")
    ax.set_ylabel("Mean total profit (normalized credits)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "17_profit_vs_fairness.png", bbox_inches="tight")
    plt.close(fig)

    # 18: mean simulated request service time per epoch.
    y_vals = vals("mean_epoch_service_time_s")
    y_errs = errs("mean_epoch_service_time_s")
    fig, ax = plt.subplots()
    bars = ax.bar(
        x,
        y_vals,
        yerr=y_errs,
        capsize=4,
        color="#ED7D31",
        edgecolor="black",
        linewidth=0.5,
        error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
    )
    ax.set_xticks(x, LABELS, rotation=15, ha="right")
    ax.set_title(f"Mean Simulated Request Service Time per Epoch {seed_tag}")
    ax.set_ylabel("Mean request service time per epoch (s)")
    ax.set_xlabel("Algorithm")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ymax_val = float(np.max(y_vals + (y_errs if y_errs is not None else 0)))
    ax.set_ylim(0, ymax_val * 1.22)
    for b, val, err in zip(bars, y_vals, y_errs if y_errs is not None else np.zeros_like(y_vals)):
        ax.annotate(
            f"{val:.3f}",
            (b.get_x() + b.get_width() / 2, b.get_height() + err),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(out_dir / "18_epoch_service_time.png", bbox_inches="tight")
    plt.close(fig)

    files = sorted(out_dir.glob("*.png"))
    expected = [f"{i:02d}_" for i in range(1, 19) if i != 5]
    if len(files) != len(expected) or any(not any(p.name.startswith(prefix) for p in files) for prefix in expected):
        raise RuntimeError(
            f"Expected exactly {len(expected)} uniquely numbered graphs; found {[p.name for p in files]}"
        )
    for p in files:
        with open(p, "rb") as f:
            if f.read(8) != b"\x89PNG\r\n\x1a\n":
                raise RuntimeError(f"Invalid PNG: {p.name}")
    print(f"Generated and validated {len(files)} unique graphs in {out_dir}")
    print(f"Source: {num_algos} algorithms x {num_seeds} seeds; plots show algorithm means.")


if __name__ == "__main__":
    main()
