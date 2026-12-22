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
    "DisCNN",
    "AirMUA",
    "IMPAC",
    "RAPTOR",
]
LABELS = list(ORDER)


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
        (10, -10),   # DisCNN
        (12, -18),   # AirMUA
        (-14, -14),  # IMPAC
        (12, 16),    # RAPTOR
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


    # Slot-constrained response time: only completed requests contribute.
    if "mean_response_time_ms_mean" in df.columns:
        fig, ax = plt.subplots(figsize=(11, 6))
        response = vals("mean_response_time_ms")
        response_std = errs("mean_response_time_ms")
        if response_std is None:
            response_std = np.zeros_like(response)
        bars = ax.bar(
            x, response, yerr=response_std, capsize=4,
            color="#4472C4", edgecolor="black", linewidth=0.5
        )
        ax.axhline(6000.0, color="#C00000", linestyle="--", linewidth=1.6,
                   label="6000 ms max task deadline")
        ax.set_xticks(x, LABELS, rotation=15, ha="right")
        ax.set_ylim(0, max(6500.0, float(np.max(response + response_std)) * 1.18))
        ax.set_ylabel("Mean response time of completed requests (ms)")
        ax.set_xlabel("Algorithm")
        ax.set_title(f"Mean Response Time ({num_seeds} seeds)")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend()
        for b, value in zip(bars, response):
            ax.annotate(f"{value:.2f} ms",
                        (b.get_x() + b.get_width()/2, b.get_height()),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "18_slot_constrained_response_time.png", bbox_inches="tight")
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
        "#D62728",  # FPTAS-FACC + FASRA
        "#7F7F7F",  # DisCNN
        "#17BECF",  # AirMUA
        "#1F77B4",  # IMPAC
        "#2CA02C",  # RAPTOR
    ]
    fig = plt.figure(figsize=(16, 7.5))

    # Left panel: Full 3D overview of all algorithms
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
        ax1.text(
            success_pct[i],
            fairness_pct[i],
            profits[i] + 0.06 * p_span_3d,
            f"{label}\n({profits[i]:,.0f})",
            fontsize=7.5,
            ha="center",
        )
    ax1.set_xlim(float(np.min(success_pct)) - 0.10 * x_span_3d, float(np.max(success_pct)) + 0.10 * x_span_3d)
    ax1.set_ylim(float(np.min(fairness_pct)) - 0.10 * y_span_3d, float(np.max(fairness_pct)) + 0.10 * y_span_3d)
    ax1.set_zlim(z_base_1, float(np.max(profits)) + 0.18 * p_span_3d)
    ax1.set_xlabel("Overall success ratio (%)", labelpad=9)
    ax1.set_ylabel("Fairness index (%)", labelpad=10)
    ax1.set_zlabel("Mean total profit (credits)", labelpad=9)
    ax1.set_title(f"All {num_algos} Algorithms Overview {seed_tag}", pad=12)
    ax1.view_init(elev=24, azim=-32)
    ax1.legend(loc="upper left", fontsize=7.5)

    # Right panel: Zoomed 3D bar view of non-DisCNN / high-profit algorithms
    ax2 = fig.add_subplot(122, projection="3d")
    cluster_indices = [
        i for i, label in enumerate(LABELS)
        if label != "DisCNN"
    ]
    if len(cluster_indices) < 2:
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
        "FPTAS-FACC + FASRA": ( 0.04 * cx_span,  0.02 * cy_span, 0.22 * cp_span),
        "AirMUA":             (-0.04 * cx_span, -0.10 * cy_span, 0.10 * cp_span),
        "IMPAC":              ( 0.06 * cx_span, -0.04 * cy_span, 0.16 * cp_span),
        "RAPTOR":             (-0.08 * cx_span,  0.06 * cy_span, 0.28 * cp_span),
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
        (12, 12),    # DisCNN
        (-16, -18),  # AirMUA
        (12, -14),   # IMPAC
        (-14, 16),   # RAPTOR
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

    # 18: mean simulated request service time per slot (not per epoch).
    y_vals = vals("mean_slot_service_time_s")
    y_errs = errs("mean_slot_service_time_s")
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
    ax.set_title(f"Mean Simulated Request Service Time per Slot (seconds) {seed_tag}")
    ax.set_ylabel("Mean request service time per slot (s)")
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
    fig.savefig(out_dir / "19_slot_service_time.png", bbox_inches="tight")
    plt.close(fig)

    # 20: Two-panel 3D scatter comparison (full overview + zoom).
    # Left panel preserves exact coordinates for all algorithms.
    # Right panel magnifies the high-performance cluster.
    cluster_indices = [i for i, label in enumerate(LABELS) if label != "DisCNN"]
    if len(cluster_indices) < 2:
        cluster_indices = list(range(len(LABELS)))
    cx, cy, cz = success_pct[cluster_indices], fairness_pct[cluster_indices], profits[cluster_indices]
    cx_span = max(0.5, float(np.ptp(cx)))
    cy_span = max(0.5, float(np.ptp(cy)))
    cz_span = max(100.0, float(np.ptp(cz)))

    fig = plt.figure(figsize=(21, 9))
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")

    for i, label in enumerate(LABELS):
        color = algo_colors[i]
        marker = "*" if label == "FPTAS-FACC + FASRA" else "o"
        size = 190 if label == "FPTAS-FACC + FASRA" else 95
        ax1.scatter(success_pct[i], fairness_pct[i], profits[i], s=size,
                    marker=marker, color=color, edgecolor="black",
                    linewidth=1.3, depthshade=True, label=label)
        ax1.text(success_pct[i], fairness_pct[i], profits[i],
                 f"  {label}", fontsize=8)
    ax1.set_xlabel("Overall success ratio (%)", labelpad=10)
    ax1.set_ylabel("Jain fairness index (%)", labelpad=10)
    ax1.set_zlabel("Mean total profit (normalized credits)", labelpad=10)
    ax1.set_title(f"A. Full-range view — all {num_algos} algorithms", pad=16)
    ax1.view_init(elev=25, azim=-55)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.00, 0.98), fontsize=7.5)
    ax1.grid(True, alpha=.25)

    legend_parts = []
    for rank, i in enumerate(cluster_indices, 1):
        label = LABELS[i]
        ax2.scatter(success_pct[i], fairness_pct[i], profits[i],
                    s=220 if label == "FPTAS-FACC + FASRA" else 140,
                    marker="*" if label == "FPTAS-FACC + FASRA" else "o",
                    color=algo_colors[i], edgecolor="black", linewidth=1.2,
                    depthshade=False)
        ax2.text(success_pct[i], fairness_pct[i], profits[i], f"  {rank}", fontsize=11,
                 fontweight="bold", color=algo_colors[i])
        legend_parts.append(f"{rank} {label}")

    ax2.set_xlim(float(np.min(cx)) - 0.15 * cx_span, float(np.max(cx)) + 0.15 * cx_span)
    ax2.set_ylim(float(np.min(cy)) - 0.15 * cy_span, float(np.max(cy)) + 0.15 * cy_span)
    ax2.set_zlim(float(np.min(cz)) - 0.20 * cz_span, float(np.max(cz)) + 0.25 * cz_span)
    ax2.set_xlabel("Overall success ratio (%) — zoomed", labelpad=10)
    ax2.set_ylabel("Jain fairness index (%) — zoomed", labelpad=10)
    ax2.set_zlabel("Mean total profit (normalized credits)", labelpad=10)
    ax2.set_title("B. Magnified high-performance cluster", pad=16)
    ax2.view_init(elev=24, azim=-48)
    ax2.grid(True, alpha=.25)
    fig.text(.72, .045, "   ".join(legend_parts), ha="center", fontsize=8.5)

    fig.suptitle(
        f"3D Algorithm Comparison: Success, Fairness & Profit {seed_tag}",
        fontsize=17, y=.98,
    )
    fig.text(.5, .015,
             "FPTAS-FACC + FASRA is highlighted with a star.",
             ha="center", fontsize=9.5)
    fig.tight_layout(rect=[0, .045, 1, .94])
    fig.savefig(out_dir / "16a_3d_all_algorithms_readable.png", bbox_inches="tight")
    fig.savefig(out_dir / "16_3d_profit_success_fairness.png", bbox_inches="tight")
    fig.savefig(out_dir / "16b_3d_high_performance_zoom.png", bbox_inches="tight")
    plt.close(fig)

    # 21: Two-panel 3D bar comparison: full range + zoomed high-performance group.
    fig = plt.figure(figsize=(21, 9))
    b1 = fig.add_subplot(121, projection="3d")
    b2 = fig.add_subplot(122, projection="3d")
    xspan = max(1.0, float(np.ptp(success_pct)))
    yspan = max(.01, float(np.ptp(fairness_pct)))
    zmin = float(np.min(profits))
    zmax = float(np.max(profits))
    zbase = zmin - .12 * max(100.0, zmax - zmin)
    dx, dy = .022 * xspan, .022 * yspan
    for i, label in enumerate(LABELS):
        b1.bar3d(success_pct[i] - dx / 2, fairness_pct[i] - dy / 2, zbase,
                 dx, dy, profits[i] - zbase, color=algo_colors[i],
                 edgecolor="black", linewidth=.7, alpha=.92, shade=True)
        b1.text(success_pct[i], fairness_pct[i], profits[i],
                f"{i + 1}", fontsize=8, ha="center")
    b1.set_xlim(float(np.min(success_pct)) - .08 * xspan, float(np.max(success_pct)) + .08 * xspan)
    b1.set_ylim(float(np.min(fairness_pct)) - .08 * yspan, float(np.max(fairness_pct)) + .08 * yspan)
    b1.set_zlim(zbase, zmax + .15 * max(100.0, zmax - zmin))
    b1.set_xlabel("Overall success ratio (%)", labelpad=9)
    b1.set_ylabel("Jain fairness index (%)", labelpad=9)
    b1.set_zlabel("Mean total profit (normalized credits)", labelpad=9)
    b1.set_title("A. Full-range 3D bar view — all algorithms", pad=14)
    b1.view_init(elev=25, azim=-55)
    b1.grid(True, alpha=.25)

    cspanx = max(.5, float(np.ptp(cx)))
    cspany = max(.5, float(np.ptp(cy)))
    cspanz = max(100.0, float(np.ptp(cz)))
    zbase2 = float(np.min(cz)) - .25 * cspanz
    ddx, ddy = .045 * cspanx, .045 * cspany
    for rank, i in enumerate(cluster_indices, 1):
        b2.bar3d(success_pct[i] - ddx / 2, fairness_pct[i] - ddy / 2, zbase2,
                 ddx, ddy, profits[i] - zbase2, color=algo_colors[i],
                 edgecolor="black", linewidth=.9, alpha=.94, shade=True)
        b2.text(success_pct[i], fairness_pct[i], profits[i], f"{rank}", fontsize=10.5,
                fontweight="bold", ha="center", color="black")
    b2.set_xlim(float(np.min(cx)) - .20 * cspanx, float(np.max(cx)) + .20 * cspanx)
    b2.set_ylim(float(np.min(cy)) - .20 * cspany, float(np.max(cy)) + .20 * cspany)
    b2.set_zlim(zbase2, float(np.max(cz)) + .30 * cspanz)
    b2.set_xlabel("Overall success ratio (%) — zoomed", labelpad=9)
    b2.set_ylabel("Jain fairness index (%) — zoomed", labelpad=9)
    b2.set_zlabel("Mean total profit (normalized credits)", labelpad=9)
    b2.set_title("B. Magnified high-performance cluster", pad=14)
    b2.view_init(elev=24, azim=-48)
    b2.grid(True, alpha=.25)
    fig.text(.72, .035, "   ".join(legend_parts), ha="center", fontsize=8.5)
    fig.suptitle(f"3D Bar Comparison: Profit, Success & Fairness {seed_tag}", fontsize=17, y=.98)
    fig.tight_layout(rect=[0, .02, 1, .94])
    fig.savefig(out_dir / "16c_3d_bar_full_and_zoom.png", bbox_inches="tight")
    plt.close(fig)

    # 22: 2D companion view, retaining exact coordinates and readable labels.
    fig, ax = plt.subplots(figsize=(13, 8))
    for i, label in enumerate(LABELS):
        ax.scatter(success_pct[i], profits[i], s=150,
                   color=algo_colors[i], edgecolor="black", zorder=3)
        ax.annotate(f"{i+1}. {label}", (success_pct[i], profits[i]),
                    xytext=(9, 8 if i % 2 == 0 else -15),
                    textcoords="offset points", fontsize=9,
                    arrowprops={"arrowstyle": "-", "color": "#666", "lw": .7})
    ax.set_xlabel("Overall success ratio (%)")
    ax.set_ylabel("Mean total profit (normalized credits)")
    ax.set_title(f"Profit vs Overall Success — 2D Companion {seed_tag}")
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out_dir / "16d_profit_vs_success_2d_companion.png", bbox_inches="tight")
    plt.close(fig)

    # 23: response-time and slot-feasibility companion figures.
    rt = vals("mean_response_time_ms")
    rt_ci = errs("mean_response_time_ms")
    fig, ax = plt.subplots(figsize=(14, 8))
    bars = ax.bar(np.arange(len(LABELS)), rt, yerr=rt_ci, capsize=6,
                  color=algo_colors, edgecolor="black", linewidth=.6)
    ax.axhline(6000.0, color="#C00000", linestyle="--", linewidth=2,
               label="6000 ms max task deadline")
    ax.set_xticks(np.arange(len(LABELS)), LABELS, rotation=18, ha="right")
    ax.set_ylabel("Mean response time of completed requests (ms)")
    ax.set_title(f"Response Time by Algorithm {seed_tag}\nMean ± 95% Student-t CI")
    ax.set_ylim(0, max(6500.0, float(np.max(rt + (rt_ci if rt_ci is not None else 0))) * 1.18))
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    for bar, value in zip(bars, rt):
        ax.annotate(f"{value:.2f} ms", (bar.get_x()+bar.get_width()/2, bar.get_height()),
                    xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "18a_response_time_ms_with_slot_boundary.png", bbox_inches="tight")
    plt.close(fig)

    ratio = vals("slot_completion_ratio") * 100
    ratio_ci = errs("slot_completion_ratio")
    if ratio_ci is not None:
        ratio_ci = ratio_ci * 100
    fig, ax = plt.subplots(figsize=(14, 8))
    bars = ax.bar(np.arange(len(LABELS)), ratio, yerr=ratio_ci, capsize=6,
                  color=algo_colors, edgecolor="black", linewidth=.6)
    ax.set_xticks(np.arange(len(LABELS)), LABELS, rotation=18, ha="right")
    ax.set_ylabel("Executed requests within deadline window (%)")
    ax.set_title(f"Deadline-Window Feasibility Ratio by Algorithm {seed_tag}\nMean ± 95% Student-t CI")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=.25)
    for bar, value in zip(bars, ratio):
        ax.annotate(f"{value:.1f}%", (bar.get_x()+bar.get_width()/2, bar.get_height()),
                    xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "18b_slot_feasibility_ratio.png", bbox_inches="tight")
    plt.close(fig)

    files = sorted(out_dir.glob("*.png"))
    expected = [f"{i:02d}_" for i in range(1, 20) if i != 5]
    required_extra = [
        "16a_3d_all_algorithms_readable.png",
        "16b_3d_high_performance_zoom.png",
        "16c_3d_bar_full_and_zoom.png",
        "16d_profit_vs_success_2d_companion.png",
        "18a_response_time_ms_with_slot_boundary.png",
        "18b_slot_feasibility_ratio.png",
    ]
    if len(files) != len(expected) + len(required_extra) or any(
        not any(p.name.startswith(prefix) for p in files) for prefix in expected
    ) or any(not (out_dir / name).is_file() for name in required_extra):
        raise RuntimeError(
            f"Expected {len(expected) + len(required_extra)} graphs; found {[p.name for p in files]}"
        )
    for p in files:
        with open(p, "rb") as f:
            if f.read(8) != b"\x89PNG\r\n\x1a\n":
                raise RuntimeError(f"Invalid PNG: {p.name}")
    print(f"Generated and validated {len(files)} unique graphs in {out_dir}")
    print(f"Source: {num_algos} algorithms x {num_seeds} seeds; plots show algorithm means.")


if __name__ == "__main__":
    main()
