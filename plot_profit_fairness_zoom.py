"""Generate the full-range + zoomed profit/fairness comparison from the baseline summary."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", default="slot_constrained_results/baseline_comparison_summary.csv")
    p.add_argument("--output", default="slot_constrained_graphs/17_profit_fairness_full_and_zoomed.png")
    a = p.parse_args()
    d = pd.read_csv(a.summary)
    names = d["algorithm"].tolist()
    cm = d[[f"class_{i}_completion_ratio_mean" for i in range(1, 6)]].to_numpy(float)
    fairness = (cm.sum(axis=1) ** 2 / (cm.shape[1] * (cm ** 2).sum(axis=1))) * 100
    profit = d["total_profit_mean"].to_numpy(float)

    colors = {
        "FPTAS-FACC + FASRA": "#D62728",
        "DisCNN": "#7F7F7F",
        "AirMUA": "#17BECF",
        "IMPAC": "#1F77B4",
        "RAPTOR": "#2CA02C",
    }
    markers = {
        "FPTAS-FACC + FASRA": "*",
        "DisCNN": "X",
        "AirMUA": "^",
        "IMPAC": "s",
        "RAPTOR": "D",
    }

    fig, (ax, zx) = plt.subplots(1, 2, figsize=(19, 8), gridspec_kw={"width_ratios": [1, 1.25]})
    fig.suptitle("Mean Total Profit vs Mean Jain Fairness", fontsize=20, y=0.98)

    for i, n in enumerate(names):
        ax.scatter(
            fairness[i],
            profit[i],
            s=270 if n == "FPTAS-FACC + FASRA" else 140,
            marker=markers.get(n, "o"),
            color=colors.get(n, "#333333"),
            edgecolor="black",
            linewidth=2 if n == "FPTAS-FACC + FASRA" else 0.9,
            zorder=4,
        )
        ax.annotate(
            n,
            (fairness[i], profit[i]),
            xytext=(8, 8 if i % 2 == 0 else -14),
            textcoords="offset points",
            fontsize=9.5,
            arrowprops=dict(arrowstyle="-", color="#555", lw=0.8),
        )

    x_pad = max(2.0, (fairness.max() - fairness.min()) * 0.15)
    y_pad = max(200.0, (profit.max() - profit.min()) * 0.15)
    ax.set(
        xlabel="Mean Jain fairness index (%)",
        ylabel="Mean total profit (normalized credits)",
        title="A. Full-range comparison",
        xlim=(fairness.min() - x_pad, fairness.max() + x_pad),
        ylim=(profit.min() - y_pad, profit.max() + y_pad),
    )
    ax.grid(alpha=0.25)

    cluster_idx = [i for i, n in enumerate(names) if n != "DisCNN"]
    if len(cluster_idx) < 2:
        cluster_idx = list(range(len(names)))
    cf = fairness[cluster_idx]
    cp = profit[cluster_idx]
    for i in cluster_idx:
        n = names[i]
        zx.scatter(
            fairness[i],
            profit[i],
            s=300 if n == "FPTAS-FACC + FASRA" else 190,
            marker=markers.get(n, "o"),
            color=colors.get(n, "#333333"),
            edgecolor="black",
            linewidth=2.2 if n == "FPTAS-FACC + FASRA" else 1,
            zorder=5,
        )
        zx.annotate(
            n,
            (fairness[i], profit[i]),
            xytext=(9, 8 if i % 2 == 0 else -14),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold" if n == "FPTAS-FACC + FASRA" else "normal",
            color=colors.get(n, "#333333"),
            arrowprops=dict(arrowstyle="-", color=colors.get(n, "#333333"), lw=0.7),
        )

    zx_pad = max(1.0, (cf.max() - cf.min()) * 0.20)
    zy_pad = max(150.0, (cp.max() - cp.min()) * 0.20)
    zx.set(
        xlabel="Mean Jain fairness index (%) — zoomed",
        ylabel="Mean total profit (normalized credits)",
        title="B. Zoomed high-performance cluster",
        xlim=(cf.min() - zx_pad, cf.max() + zx_pad),
        ylim=(cp.min() - zy_pad, cp.max() + zy_pad),
    )
    zx.grid(alpha=0.25)
    zx.text(
        0.02,
        0.97,
        "★ OUR APPROACH: FPTAS-FACC + FASRA",
        transform=zx.transAxes,
        va="top",
        ha="left",
        fontsize=11,
        fontweight="bold",
        color=colors["FPTAS-FACC + FASRA"],
        bbox=dict(boxstyle="round,pad=.35", fc="white", ec=colors["FPTAS-FACC + FASRA"], lw=1.4),
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, dpi=260, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
