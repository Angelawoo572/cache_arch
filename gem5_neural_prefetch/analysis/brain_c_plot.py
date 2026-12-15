"""Plot model training and replay diagnostics without reading raw traces."""

import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "measurement/brain/c"
os.environ["MPLCONFIGDIR"] = str(ROOT / "raw/brain/c/mpl")
os.environ["XDG_CACHE_HOME"] = str(ROOT / "raw/brain/c/cache")
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np


def rows(name, **keys):
    with (OUT / f"{name}.csv").open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in keys.items())]


def avg(records, key):
    return np.mean([float(r[key]) for r in records])


def title(ax, name, desc):
    ax.set_title(name, loc="left", fontweight="bold", fontsize=13, pad=26)
    ax.text(0, 1.034, desc, transform=ax.transAxes, color="#46546b", fontsize=10)


def chart():
    navy, teal, orange, slate = "#15365a", "#098373", "#c25630", "#62748d"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelcolor": navy,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "text.color": navy,
            "ytick.color": navy,
            "xtick.color": navy,
            "axes.edgecolor": "#b4c2ce",
            "axes.titlecolor": navy,
        }
    )
    fig, grid = plt.subplots(2, 2, figsize=(12.4, 8.9))
    fig.subplots_adjust(left=0.112, right=0.971, top=0.828, bottom=0.092, wspace=0.38, hspace=0.58)
    fig.text(0.04, 0.951, "How much work can the neural gate avoid?", fontsize=22, weight="bold")
    fig.text(
        0.041,
        0.913,
        "Early calibration and later Fast-only traces   /   Five seeds   /   A and B measure distinct opportunity sets",
        fontsize=11,
        color=slate,
    )
    ax = grid[0, 0]
    title(ax, "1   The eight-unit model leads", "Calibration score by input count and hidden width")
    for kind, label, color in [
        ("all", "32 inputs", slate),
        ("lean", "20 inputs", orange),
        ("tiny", "12 inputs", teal),
    ]:
        vals = [
            rows("sweep", features=kind, hidden=h, label="shared", quantile=50, lr=0.01, epochs=12)
            for h in [2, 4, 8]
        ]
        ax.errorbar(
            np.arange(3),
            [avg(v, "value") for v in vals],
            yerr=[np.std([float(r["value"]) for r in v], ddof=1) for v in vals],
            color=color,
            label=label,
            lw=2,
            marker="o",
            capsize=3,
        )
    ax.set_xticks(range(3), ["2 units", "4 units", "8 units"])
    ax.set_ylabel("Mean reach fraction − active fraction")
    ax.legend(ncol=3, fontsize=9, frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=0.2)

    ax = grid[0, 1]
    title(
        ax,
        "2   Which features help routing?",
        "Calibration loss after masking one input and refitting",
    )
    clean = rows("probes", label="shared", quantile=50, lr=0.01, epochs=12)

    def val(key):
        return avg([r for r in clean if r["mask"] == key], "value")

    ref = val("none")
    labels = {
        "edge": "Edge exists",
        "current_need": "Current need",
        "service": "Service",
        "interval": "Interval",
        "gap_age": "Gap age",
        "gap_count": "Gap count",
        "stride": "Stride count",
        "line_step": "Line step",
        "line_run": "Step run",
        "root_step": "Root stride",
        "root_lead": "Root lead",
        "consumer_gap": "Consumer gaps",
    }
    diffs = sorted([(100 * (ref - val(k)), v) for k, v in labels.items()])
    ax.barh(
        [d[1] for d in diffs],
        [d[0] for d in diffs],
        color=[teal if d[0] > 0 else orange for d in diffs],
        height=0.7,
    )
    ax.axvline(0, color=navy, lw=0.8)
    ax.tick_params(axis="y", labelsize=9, length=0)
    ax.set_xlabel("Change in score (percentage points)")

    ax = grid[1, 0]
    title(
        ax,
        "3   Reuse keeps the queue moving",
        "Early opportunities with 32 MAC lanes and a fixed lifetime",
    )
    data = [rows("pressure", fixed=1, ttl=t, lanes=32) for t in [0, 16, 64, 256, 1024]]
    for key, total, label, color in [
        ("timelyA", "targetA", "A retained", teal),
        ("timelyB", "targetB", "B retained", navy),
        ("drops", "n", "Dropped", orange),
    ]:
        ax.plot(
            range(5),
            [100 * avg(d, key) / avg(d, total) for d in data],
            lw=2,
            marker="o",
            label=label,
            color=color,
        )
    ax.set_xticks(range(5), ["Fresh", "16", "64", "256", "1024"])
    ax.set_xlabel("Cached decision lifetime (cycles)")
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 106)
    ax.legend(ncol=3, frameon=False, loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.2)

    ax = grid[1, 1]
    title(
        ax,
        "4   Fewer requests also lose coverage",
        "Later opportunities with a fresh decision on each event",
    )
    for i, (mode, label, color) in enumerate(
        [
            ("frozen", "Old gate", slate),
            ("full", "New gate", teal),
            ("omitted_fresh", "Held out", orange),
        ]
    ):
        r = rows("later", model=mode)
        y = [
            100 * avg(r, num) / avg(r, den)
            for num, den in [
                ("admitA", "n"),
                ("reachA", "targetA"),
                ("admitB", "eligibleB"),
                ("reachB", "targetB"),
            ]
        ]
        ax.bar(np.arange(4) + 0.24 * (i - 1), y, width=0.22, label=label, color=color)
    ax.set_xticks(range(4), ["A active", "A retained", "B active", "B retained"])
    ax.set_ylim(0, 118)
    ax.set_ylabel("Percent")
    ax.legend(ncol=3, frameon=False, loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    fig.text(
        0.04,
        0.019,
        "Retained = at least one admitted opportunity for a future load. These trace estimates omit address selection and shared contention.",
        fontsize=9,
        color=slate,
    )
    fig.savefig(OUT / "gate.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    chart()
