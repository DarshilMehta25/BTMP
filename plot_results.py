"""Generate simple presentation-ready plots from the 3-seed, 1,000-slot summary.

The plotting layer deliberately uses one aggregated row per algorithm. Raw
seed-level observations are retained separately for reproducibility.
"""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'final_assumed_comparison'
RAW_PATH = DATA_DIR / 'baseline_comparison_runs.csv'
SUMMARY_PATH = DATA_DIR / 'baseline_comparison_summary.csv'
OUT = ROOT / 'final_assumed_graphs'

ORDER = [
    'FPTAS-FACC + FASRA', 'LRU + FASRA', 'LFU + FASRA',
    'FPTAS-FACC + POS', 'FPTAS-FACC + GRA'
]
LABELS = ['FPTAS-FACC + FASRA', 'LRU + FASRA', 'LFU + FASRA',
          'FPTAS-FACC + POS', 'FPTAS-FACC + GRA']

if not RAW_PATH.is_file() or not SUMMARY_PATH.is_file():
    raise FileNotFoundError('Required 1,000-slot raw and summary CSV files are missing.')
raw = pd.read_csv(RAW_PATH)
df = pd.read_csv(SUMMARY_PATH)
if len(raw) != 15 or raw['seed'].nunique() != 3:
    raise ValueError(f'Expected 15 raw observations (5 algorithms x 3 seeds); got {len(raw)} rows / {raw.seed.nunique()} seeds.')
if len(df) != 5 or df['algorithm'].nunique() != 5:
    raise ValueError(f'Expected exactly 5 aggregated algorithm rows; got {len(df)} rows.')
if set(df.algorithm) != set(ORDER):
    raise ValueError('Algorithm names in summary do not match the expected five baselines.')
df = df.set_index('algorithm').loc[ORDER].reset_index()

# Recreate output folder to prevent stale/duplicate images from earlier runs.
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)

plt.rcParams.update({'figure.figsize': (10.5, 6), 'font.size': 10,
                     'axes.titlesize': 14, 'axes.labelsize': 11,
                     'savefig.dpi': 300})


def vals(metric):
    col = metric + '_mean'
    if col not in df.columns:
        raise KeyError(f'Missing summary metric: {col}')
    v = pd.to_numeric(df[col], errors='coerce').to_numpy(float)
    if not np.isfinite(v).all():
        raise ValueError(f'Non-finite values in {col}')
    return v


def errs(metric):
    col = metric + '_std'
    if col not in df.columns:
        return None
    e = pd.to_numeric(df[col], errors='coerce').fillna(0).to_numpy(float)
    if (e < 0).any() or not np.isfinite(e).all():
        raise ValueError(f'Invalid standard deviations in {col}')
    return e


def bar(metric, title, ylabel, filename, percent=False):
    y = vals(metric) * (100 if percent else 1)
    e = errs(metric)
    if e is not None:
        e = e * (100 if percent else 1)
    fig, ax = plt.subplots()
    x = np.arange(len(ORDER))
    bars = ax.bar(x, y, color='#4472C4', edgecolor='black', linewidth=.5)
    ax.set_xticks(x, LABELS, rotation=15, ha='right')
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel('Algorithm')
    ax.grid(axis='y', alpha=.25)
    ax.set_axisbelow(True)
    ymin = min(0, float(np.min(y - (e if e is not None else 0))))
    ymax = float(np.max(y + (e if e is not None else 0)))
    pad = max((ymax-ymin)*.16, abs(ymax)*.06, .05)
    ax.set_ylim(ymin, ymax + pad)
    for i, (b, value) in enumerate(zip(bars, y)):
        ax.annotate(f'{value:.3f}' if abs(value) < 10 else f'{value:,.1f}',
                    (b.get_x()+b.get_width()/2, b.get_height()),
                    xytext=(0, 5), textcoords='offset points', ha='center', fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / filename, bbox_inches='tight')
    plt.close(fig)

# 1-8: simple bars show one mean value per algorithm; no error-bar sticks.
bar('total_profit', 'Mean Total Provider Profit (3 Seeds)', 'Normalized profit credits', '01_total_profit.png')
bar('average_profit_per_slot', 'Mean Profit per Slot (3 Seeds)', 'Normalized profit credits / slot', '02_profit_per_slot.png')
bar('successful_requests', 'Mean Successful Requests (3 Seeds)', 'Successful requests', '03_successful_requests.png')
bar('admission_ratio', 'Mean Request Admission Ratio (3 Seeds)', 'Admission ratio (%)', '04_admission_ratio.png', True)
bar('average_latency', 'Mean Inference Latency (3 Seeds)', 'Latency (simulator time units)', '05_average_latency.png')
bar('compute_utilization', 'Mean Compute Resource Utilization (3 Seeds)', 'Utilization (%)', '06_compute_utilization.png', True)
bar('bandwidth_utilization', 'Mean Bandwidth Resource Utilization (3 Seeds)', 'Utilization (%)', '07_bandwidth_utilization.png', True)
bar('cache_utilization', 'Mean Configuration Cache Utilization (3 Seeds)', 'Utilization (%)', '08_cache_utilization.png', True)

# 9: simple grouped bars show class-wise mean completion ratios.
x = np.arange(5); w = .34
fig, ax = plt.subplots()
for j, (metric, label, color) in enumerate([
    ('class_1_completion_ratio', 'Class 1', '#4472C4'),
    ('class_2_completion_ratio', 'Class 2', '#ED7D31')]):
    y = vals(metric) * 100; e = errs(metric) * 100
    ax.bar(x + (j-.5)*w, y, w, label=label,
           color=color, edgecolor='black', linewidth=.4)
ax.set_xticks(x, LABELS, rotation=15, ha='right')
ax.set_ylim(0, 105); ax.set_ylabel('Completion ratio (%)')
ax.set_xlabel('Algorithm'); ax.set_title('Service-Class Completion Ratio (3 Seeds)')
ax.legend(); ax.grid(axis='y', alpha=.25); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(OUT/'09_class_wise_fairness.png', bbox_inches='tight'); plt.close(fig)

# 10: simple grouped bars compare compute and bandwidth utilization.
fig, ax = plt.subplots(); x=np.arange(5); w=.36
for j,(metric,label,color) in enumerate([
    ('compute_utilization','Compute','#4472C4'),
    ('bandwidth_utilization','Bandwidth','#ED7D31')]):
    ax.bar(x+(j-.5)*w, vals(metric)*100, w,
           label=label, color=color, edgecolor='black', linewidth=.4)
ax.set_xticks(x, LABELS, rotation=15, ha='right'); ax.set_ylabel('Utilization (%)')
ax.set_xlabel('Algorithm'); ax.set_title('Compute vs Bandwidth Utilization (3 Seeds)')
ax.legend(); ax.grid(axis='y',alpha=.25); ax.set_axisbelow(True); fig.tight_layout()
fig.savefig(OUT/'10_compute_vs_bandwidth.png', bbox_inches='tight'); plt.close(fig)

# 11: simple mean replacement-cost bars.
bar('cache_replacement_cost', 'Mean Cache Replacement Cost (3 Seeds)', 'Normalized profit credits', '11_cache_replacement_cost.png')
# 12: event rate is already normalized per epoch in simulation output.
bar('cache_replacement_rate_per_epoch', 'Mean Cache Replacement Events per Epoch (3 Seeds)', 'Events per epoch', '12_cache_replacement_rate.png')
# 13: cache hit ratio.
bar('cache_hit_ratio', 'Mean Cache Hit Ratio (3 Seeds)', 'Hit ratio (%)', '13_cache_hit_ratio.png', True)

# 14: simple grouped bars show mean replacement-cost components.
fig, ax = plt.subplots(); x=np.arange(5); w=.19
components=[('cache_cost_download','Download','#4472C4'),
            ('cache_cost_installation','Installation','#ED7D31'),
            ('cache_cost_eviction','Eviction','#A5A5A5'),
            ('cache_cost_interruption','Interruption','#70AD47')]
for j,(metric,label,color) in enumerate(components):
    ax.bar(x+(j-1.5)*w, vals(metric), w,
           label=label, color=color, edgecolor='black', linewidth=.35)
ax.set_xticks(x,LABELS,rotation=15,ha='right'); ax.set_ylabel('Normalized profit credits')
ax.set_xlabel('Algorithm'); ax.set_title('Cache Replacement Cost Components (3 Seeds)')
ax.legend(); ax.grid(axis='y',alpha=.25); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(OUT/'14_cache_cost_breakdown.png',bbox_inches='tight'); plt.close(fig)

# 15: one point per algorithm using mean values; no seed-level duplicate points.
xs=vals('successful_requests'); ys=vals('total_profit')
fig,ax=plt.subplots()
ax.scatter(xs,ys,s=90,edgecolors='black',linewidths=.6)
offsets=[(8,10),(8,-15),(-8,12),(8,24),(-8,-22)]
for i,label in enumerate(LABELS):
    dx,dy=offsets[i]
    ax.annotate(label,(xs[i],ys[i]),xytext=(dx,dy),textcoords='offset points',
                ha='left' if dx>0 else 'right',fontsize=8)
ax.set_title('Mean Total Profit vs Mean Successful Requests (3 Seeds)')
ax.set_xlabel('Mean successful requests'); ax.set_ylabel('Mean total profit (normalized credits)')
ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(OUT/'15_profit_vs_success.png',bbox_inches='tight'); plt.close(fig)

files=sorted(OUT.glob('*.png'))
expected=[f'{i:02d}_' for i in range(1,16)]
if len(files)!=15 or any(not any(p.name.startswith(prefix) for p in files) for prefix in expected):
    raise RuntimeError(f'Expected exactly 15 uniquely numbered graphs; found {[p.name for p in files]}')
for p in files:
    with open(p,'rb') as f:
        if f.read(8) != b'\x89PNG\r\n\x1a\n':
            raise RuntimeError(f'Invalid PNG: {p.name}')
print(f'Generated and validated {len(files)} unique graphs in {OUT}')
print('Source: 5 algorithms x 3 seeds x 1,000 slots; plots show algorithm means without error bars; values are labelled directly.')
