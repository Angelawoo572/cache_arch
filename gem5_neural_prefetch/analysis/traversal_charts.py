#!/usr/bin/env python3
"""Rebuild comparison figures from traversal_campaign CSVs. No simulator required."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

NAVY, BLUE, TEAL, RED, GOLD, GRAY = "#142c43", "#3163a6", "#007c76", "#bd483a", "#dd9230", "#dbe3e9"
plt.rcParams.update({"font.size": 10, "text.color": NAVY, "axes.labelcolor": NAVY,
                     "axes.titlelocation": "left", "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "xtick.color": NAVY, "ytick.color": NAVY, "axes.axisbelow": True,
                     "legend.frameon": False, "font.family": "DejaVu Sans"})


def read(p):
    with p.open(newline="") as stream:
        return list(csv.DictReader(stream))


def pretty(win):
    name, offset = win[4:].split("__o")
    kernel, graph = name.split("_")
    return f"{kernel.upper()}  {graph[:-2]}   +{int(offset)//1000000}M"


def anchor(root):
    ref = "m9_all_d64_h2_w4_b2"
    values = {r["workload"]+"__o"+r["offset"]: r for r in read(root/"windows.csv")
              if r["workload"].startswith("gap_") and r["arm"] == ref}
    field = {r["window"]: r for r in read(root/"frontier.csv")
             if (r["commit_stride"], r["service_cycles"], r["extra_cycles"]) == ("1","128","16")}
    keys = sorted(values)
    assert len(keys) == 16 and set(keys).issubset(field)
    y = np.arange(len(keys))
    fig, axes = plt.subplots(1, 3, figsize=(14, 8), gridspec_kw={"width_ratios":[1,1,1.45]})
    fig.subplots_adjust(left=.16, right=.975, top=.79, bottom=.17, wspace=.14)
    fig.text(.032, .937, "GAP   /   Timeliness and traffic at the fixed M9 setting",
             size=19, weight="bold")
    fig.text(.032, .894, "D64   H2   W4   B2     |     Two 20M-instruction windows per input. "
             "The reference uses the same shared cap with Stride + SPP only.", size=11)
    for i, ax in enumerate(axes):
        ax.set_ylim(len(y)-.45, -.55)
        ax.set_yticks(y, [pretty(k) for k in keys] if i == 0 else [])
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="x", color="#dfe6eb", linewidth=.7)
        for n in range(1,len(keys),2):
            ax.axhline(n+.5, color="#dfe6eb", linewidth=.65, zorder=0)
    for i,(metric,label) in enumerate([("ipc_ratio_vs_fast","IPC change"),
                                        ("dram_bytes_ratio_vs_fast","DRAM byte change")]):
        ax = axes[i]
        a = np.array([float(values[k][metric])-1 for k in keys])
        ax.set_title(label, pad=16)
        ax.barh(y, a, height=.49, color=np.where((a > 0) if i else (a < 0), RED, TEAL))
        ax.axvline(0,color=NAVY,lw=.9)
        ax.set_xlim(-.18, 1.06)
        ax.set_xticks([0,.25,.5,.75,1])
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        for j,v in enumerate(a):
            ax.text(max(v,0)+.025,j,f"{v:+.1%}",va="center",fontsize=9)
    ax=axes[2]
    ax.set_title("Residual targets representable in time", pad=16)
    base=np.zeros(len(y))
    for metric, label, color in (("direct_only","Direct only",BLUE),("both","Both",TEAL),
                                  ("field_only","Field only",GOLD),("neither","Neither",GRAY)):
        x = np.array([int(field[k][metric])/int(field[k]["targets"]) for k in keys])
        ax.barh(y,x,left=base,height=.62,color=color,label=label)
        base+=x
    np.testing.assert_allclose(base,1)
    ax.set_xlim(0,1)
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.legend(ncol=4,loc="upper center",bbox_to_anchor=(.49,-.06),fontsize=9,
              handlelength=1.1,columnspacing=1.1,handletextpad=.35)
    fig.text(.032,.06,"Left and middle: measured full-window changes. Right: held-out address feasibility only, assuming 128 service cycles + 16 decision cycles.",size=10)
    fig.text(.032,.032,"Direct = nearby offsets or recent pages. Field = one frozen transform after a fill (+12 cycles). A missing prefix relation yields zero field reach.",size=10)
    fig.savefig(root/"anchor.png",dpi=155)
    plt.close(fig)


def sensitivity(root):
    table = [r for r in read(root/"report/axes.csv") if r["cohort"]=="gap"]
    fig, axes = plt.subplots(2, 2, figsize=(12,7.6))
    fig.subplots_adjust(left=.08,right=.97,top=.80,bottom=.115,hspace=.46,wspace=.18)
    fig.text(.04,.935,"GAP   /   Sensitivity to traversal and issue limits",weight="bold",size=19)
    fig.text(.04,.889,"Geometric mean of 16 per-window ratios. Each point uses the Fast control at its own budget. Other settings fixed at D64, H2, W4, B2.",size=10)
    for ax,(axis,label,points) in zip(axes.flat,(
            ("distance","Root distance (instances)",[1,2,4,8,16,32,64,128]),
            ("depth","Maximum links",[1,2,3]),("width","Start width",[1,2,4,8,16]),
            ("budget","Shared issues per 16 cycles",[1,2,4,8,0]))):
        x = np.arange(len(points))
        for kind,metric,name,color,marker in (
                ("all","ipc","All starts / IPC",TEAL,"o"),
                ("all","dram_bytes","All starts / DRAM bytes",RED,"s"),
                ("one_link","ipc","One link / IPC",BLUE,"^")):
            if kind=="one_link" and axis in ("depth","width"):
                continue
            rows = {int(r["point"]):r for r in table if r["axis"]==kind+"_"+axis}
            assert set(rows)==set(points) and all(int(r["windows"])==16 for r in rows.values())
            y = [float(rows[k][metric+"_ratio_vs_fast_gmean"]) for k in points]
            ax.plot(x,y,label=name,marker=marker,color=color,lw=2,ms=6)
        ax.set_xticks(x,[str(k) if k else "Unlimited" for k in points])
        ax.set_title(label,pad=10)
        ax.grid(axis="y",color=GRAY)
        ax.axhline(1,color=NAVY,lw=1,ls=":")
        ax.tick_params(length=0)
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=3)
    fig.savefig(root/"sensitivity.png",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["anchor","sensitivity"])
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    fn = anchor if args.kind == "anchor" else sensitivity
    if (args.folder / (args.kind + ".png")).exists():
        p.error("figure already exists")
    fn(args.folder)
