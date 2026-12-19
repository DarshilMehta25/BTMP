"""Generate the full-range + zoomed profit/fairness comparison from the 3-seed summary."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--summary", default="slot_constrained_results/baseline_comparison_summary.csv")
    p.add_argument("--output", default="slot_constrained_graphs/17_profit_fairness_full_and_zoomed.png")
    a=p.parse_args()
    d=pd.read_csv(a.summary)
    names=d["algorithm"].tolist()
    cm=d[[f"class_{i}_completion_ratio_mean" for i in range(1,6)]].to_numpy(float)
    fairness=(cm.sum(axis=1)**2/(cm.shape[1]*(cm**2).sum(axis=1)))*100
    profit=d["total_profit_mean"].to_numpy(float)
    colors={"FPTAS-FACC + FASRA":"#D62728","LRU + FASRA":"#FF7F0E",
      "LFU + FASRA":"#2CA02C","FPTAS-FACC + POS":"#1F77B4",
      "FPTAS-FACC + GRA":"#9467BD","DisCNN":"#7F7F7F","AirMUA + FASRA":"#17BECF"}
    markers={"FPTAS-FACC + FASRA":"*","LRU + FASRA":"s","LFU + FASRA":"o",
      "FPTAS-FACC + POS":"D","FPTAS-FACC + GRA":"P","DisCNN":"X","AirMUA + FASRA":"^"}
    fig,(ax,zx)=plt.subplots(1,2,figsize=(19,8),gridspec_kw={"width_ratios":[1,1.25]})
    fig.suptitle("Mean Total Profit vs Mean Jain Fairness — 3 Seeds",fontsize=20,y=.98)
    for i,n in enumerate(names):
        ax.scatter(fairness[i],profit[i],s=270 if n=="FPTAS-FACC + FASRA" else 140,
          marker=markers[n],color=colors[n],edgecolor="black",
          linewidth=2 if n=="FPTAS-FACC + FASRA" else .9,zorder=4)
    for n,offset in [("DisCNN",(10,12)),("LRU + FASRA",(12,10))]:
        i=names.index(n)
        ax.annotate(n,(fairness[i],profit[i]),xytext=offset,textcoords="offset points",
          fontsize=10,arrowprops=dict(arrowstyle="-",color="#555",lw=.8))
    ax.annotate("Five closely grouped variants\\nshown separately in panel B",(99.77,8490),
      xytext=(-190,-65),textcoords="offset points",fontsize=10,
      arrowprops=dict(arrowstyle="->",color="#555",lw=1))
    ax.set(xlabel="Mean Jain fairness index (%)",ylabel="Mean total profit (normalized credits)",
      title="A. Full-range comparison",xlim=(87.5,102),ylim=(1800,9500))
    ax.grid(alpha=.25)
    cluster=["FPTAS-FACC + FASRA","LFU + FASRA","FPTAS-FACC + POS","FPTAS-FACC + GRA","AirMUA + FASRA"]
    offsets={"FPTAS-FACC + FASRA":(-.006,-38),"LFU + FASRA":(-.003,38),
      "FPTAS-FACC + POS":(.003,65),"FPTAS-FACC + GRA":(.006,-5),"AirMUA + FASRA":(0,-70)}
    for n in cluster:
        i=names.index(n);dx,dy=offsets[n];px,py=fairness[i]+dx,profit[i]+dy
        zx.plot([fairness[i],px],[profit[i],py],color=colors[n],lw=1.2,alpha=.9,zorder=2)
        zx.scatter(px,py,s=300 if n=="FPTAS-FACC + FASRA" else 190,marker=markers[n],
          color=colors[n],edgecolor="black",linewidth=2.2 if n=="FPTAS-FACC + FASRA" else 1,zorder=5)
        zx.annotate(n,(px,py),xytext=(9,7),textcoords="offset points",fontsize=10,
          fontweight="bold" if n=="FPTAS-FACC + FASRA" else "normal",color=colors[n],
          arrowprops=dict(arrowstyle="-",color=colors[n],lw=.7))
    zx.set(xlabel="Mean Jain fairness index (%) — zoomed",
      ylabel="Mean total profit (normalized credits)",title="B. Zoomed view — five high-profit variants",
      xlim=(99.752,99.795),ylim=(8360,8610))
    zx.grid(alpha=.25)
    zx.text(.02,.97,"★ OUR APPROACH: FPTAS-FACC + FASRA",transform=zx.transAxes,
      va="top",ha="left",fontsize=11,fontweight="bold",color=colors["FPTAS-FACC + FASRA"],
      bbox=dict(boxstyle="round,pad=.35",fc="white",ec=colors["FPTAS-FACC + FASRA"],lw=1.4))
    fig.text(.5,.015,"Zoom-panel marker offsets are visual aids only; connector lines lead to exact measured coordinates. "
      "FPTAS-FACC + POS and FPTAS-FACC + GRA overlap the FASRA result in the underlying 3-seed summary.",
      ha="center",fontsize=9.5)
    fig.tight_layout(rect=[0,.05,1,.94])
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=260,bbox_inches="tight")
    plt.close(fig)
if __name__=="__main__": main()
