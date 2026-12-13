
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-GUI backend; saves graphs directly

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

CSV_PATH = (
    ROOT
    / "comparison_seed42_10000_final"
    / "baseline_comparison_runs.csv"
)

OUTPUT_DIR = ROOT / "generated_graphs"
OUTPUT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# LOAD RESULTS
# --------------------------------------------------

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"CSV not found: {CSV_PATH}\n"
        "Run run_baseline_comparison.py first."
    )

df = pd.read_csv(CSV_PATH)

algorithms = [
    "FPTAS-FACC + FASRA",
    "LRU + FASRA",
    "LFU + FASRA",
    "FPTAS-FACC + POS",
    "FPTAS-FACC + GRA",
]

labels = [
    "FPTAS + LR-PDH",
    "LRU + LR-PDH",
    "LFU + LR-PDH",
    "Profit-only",
    "Greedy",
]

df["algorithm"] = pd.Categorical(
    df["algorithm"],
    categories=algorithms,
    ordered=True
)

df = df.sort_values("algorithm")

print("\nLoaded experiment results:")
print(df.to_string(index=False))


# --------------------------------------------------
# GENERAL BAR GRAPH FUNCTION
# --------------------------------------------------

def create_bar_graph(
    column,
    title,
    ylabel,
    filename,
    percentage=False
):

    values = df[column].astype(float).to_numpy()

    if percentage:
        values = values * 100

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.bar(labels, values)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xlabel("Algorithm", fontsize=11)

    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=15)

    for bar, value in zip(bars, values):
        suffix = "%" if percentage else ""
        ax.annotate(
            f"{value:.2f}{suffix}",
            (bar.get_x() + bar.get_width() / 2,
             bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300)
    plt.close()

    print(f"Generated: {filename}")


# --------------------------------------------------
# 1. TOTAL PROFIT
# --------------------------------------------------

create_bar_graph(
    "total_profit",
    "Total Profit Comparison",
    "Total Profit",
    "01_total_profit.png"
)


# --------------------------------------------------
# 2. AVERAGE PROFIT PER SLOT
# --------------------------------------------------

create_bar_graph(
    "average_profit_per_slot",
    "Average Profit Per Slot",
    "Average Profit",
    "02_profit_per_slot.png"
)


# --------------------------------------------------
# 3. SUCCESSFUL REQUESTS
# --------------------------------------------------

create_bar_graph(
    "successful_requests",
    "Successful Requests Comparison",
    "Successful Requests",
    "03_successful_requests.png"
)


# --------------------------------------------------
# 4. ADMISSION RATIO
# --------------------------------------------------

create_bar_graph(
    "admission_ratio",
    "Request Admission Ratio",
    "Admission Ratio (%)",
    "04_admission_ratio.png",
    percentage=True
)


# --------------------------------------------------
# 5. AVERAGE LATENCY
# --------------------------------------------------

create_bar_graph(
    "average_latency",
    "Average Inference Latency",
    "Average Latency",
    "05_average_latency.png"
)


# --------------------------------------------------
# 6. COMPUTE UTILIZATION
# --------------------------------------------------

create_bar_graph(
    "compute_utilization",
    "Compute Resource Utilization",
    "Compute Utilization (%)",
    "06_compute_utilization.png",
    percentage=True
)


# --------------------------------------------------
# 7. BANDWIDTH UTILIZATION
# --------------------------------------------------

create_bar_graph(
    "bandwidth_utilization",
    "Bandwidth Resource Utilization",
    "Bandwidth Utilization (%)",
    "07_bandwidth_utilization.png",
    percentage=True
)


# --------------------------------------------------
# 8. CACHE UTILIZATION
# --------------------------------------------------

create_bar_graph(
    "cache_utilization",
    "Configuration Cache Utilization",
    "Cache Utilization (%)",
    "08_cache_utilization.png",
    percentage=True
)


# --------------------------------------------------
# 9. CLASS-WISE FAIRNESS
# --------------------------------------------------

x = np.arange(len(labels))
width = 0.35

class1 = df["class_1_completion_ratio"].to_numpy() * 100
class2 = df["class_2_completion_ratio"].to_numpy() * 100

fig, ax = plt.subplots(figsize=(11, 6))

bars1 = ax.bar(
    x - width / 2,
    class1,
    width,
    label="Class 1"
)

bars2 = ax.bar(
    x + width / 2,
    class2,
    width,
    label="Class 2"
)

ax.set_title(
    "Service Class Completion Ratio",
    fontsize=14,
    fontweight="bold"
)

ax.set_ylabel("Completion Ratio (%)")
ax.set_xlabel("Algorithm")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=15)

ax.legend()
ax.grid(axis="y", alpha=0.3)

for bars in [bars1, bars2]:
    for bar in bars:
        ax.annotate(
            f"{bar.get_height():.2f}%",
            (bar.get_x() + bar.get_width() / 2,
             bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8
        )

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "09_class_wise_fairness.png",
    dpi=300
)
plt.close()


# --------------------------------------------------
# 10. COMPUTE VS BANDWIDTH UTILIZATION
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(
    labels,
    df["compute_utilization"] * 100,
    marker="o",
    label="Compute"
)

ax.plot(
    labels,
    df["bandwidth_utilization"] * 100,
    marker="s",
    label="Bandwidth"
)

ax.set_title("Compute vs Bandwidth Utilization")
ax.set_ylabel("Resource Utilization (%)")
ax.set_xlabel("Algorithm")

ax.legend()
ax.grid(alpha=0.3)
plt.xticks(rotation=15)

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "10_compute_vs_bandwidth.png",
    dpi=300
)
plt.close()


# --------------------------------------------------
# 11. CACHE REPLACEMENT COST
# --------------------------------------------------

create_bar_graph(
    "cache_replacement_cost",
    "Cache Replacement Cost Comparison",
    "Replacement Cost",
    "11_cache_replacement_cost.png"
)


# --------------------------------------------------
# 12. PROFIT VS SUCCESSFUL REQUESTS
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

for _, row in df.iterrows():
    ax.scatter(
        row["successful_requests"],
        row["total_profit"],
        s=100,
        label=str(row["algorithm"])
    )

ax.set_title("Profit vs Successful Requests")
ax.set_xlabel("Successful Requests")
ax.set_ylabel("Total Profit")

ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "12_profit_vs_success.png",
    dpi=300
)
plt.close()


# --------------------------------------------------
# FINISHED
# --------------------------------------------------

print("\n===================================")
print("ALL GRAPHS GENERATED SUCCESSFULLY")
print("===================================")
print(f"Output directory: {OUTPUT_DIR}")
