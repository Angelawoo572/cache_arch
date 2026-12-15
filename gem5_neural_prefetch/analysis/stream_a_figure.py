"""Plot seed variability beside the matched address-quality controls."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("raw/plan/a/mpl").resolve()))
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from stream_a_data import OUT, read


def figure():
    net = {(r["split"], r["model"]): r for r in read("standalone")}
    scores = {r["model"]: r for r in read("matched_summary") if r["split"] == "all"}
    names = {
        "counts": "Count rule",
        "scalar": "Current features",
        "selected": "Ordered TCN",
        "shuffle": "Shuffled TCN",
        "no_mass": "No distance counts",
    }
    ink = "#14283b"
    blue = "#1562aa"
    teal = "#108176"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelcolor": ink,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4.65), gridspec_kw={"width_ratios": [1, 1.28]}
    )
    fig.subplots_adjust(left=0.155, right=0.97, bottom=0.23, top=0.74, wspace=0.18)
    fig.text(
        0.037,
        0.9,
        "Ordered history does not improve the choice of distance",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.037,
        0.831,
        "Fixed commit opportunities  /  8 later windows  /  5 seeds per trained model",
        fontsize=11,
        color="#44637c",
    )
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dde5eb", linewidth=0.8)
        ax.tick_params(length=0, pad=6)
        ax.set_ylim(-0.55, len(names) - 0.45)
        ax.invert_yaxis()
    left.set_yticks(range(len(names)), names.values())
    right.set_yticks([])
    left.set_xlim(0, 0.55)
    left.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    right.set_xlim(-4, 42)
    right.set_xticks([0, 10, 20, 30, 40])
    right.axvline(0, color="#8295a5", linewidth=1.1)
    left.set_xlabel("Matched logged inputs", labelpad=9)
    right.set_xlabel("Net additional timely loads vs. preset (thousands)", labelpad=9)
    for y, name in enumerate(names):
        if name == "counts":
            left.text(
                0.025,
                y,
                "No learned score",
                ha="left",
                va="center",
                color="#617689",
                style="italic",
            )
        else:
            for offset, k, color in ((-0.13, "ap", blue), (0.13, "top1", teal)):
                val = float(scores[name][k])
                left.barh(y + offset, val, height=0.22, color=color)
                left.text(val + 0.01, y + offset, f"{val:.3f}", va="center", fontsize=8.5)
        for off, split, color in ((-0.15, "all", blue), (0.15, "no_pr", teal)):
            r = net[split, name]
            right.errorbar(
                float(r["net"]) / 1000,
                y + off,
                xerr=float(r["sd"] or 0) / 1000,
                fmt="o",
                ms=6,
                color=color,
                elinewidth=1.7,
                capsize=3,
            )
    for ax, labels in (
        (left, ["Opportunity AP", "Top bin on positives"]),
        (right, ["All windows", "Without PageRank"]),
    ):
        handles = [
            Line2D([], [], marker="o", ls="", color=color, label=label)
            for color, label in zip((blue, teal), labels, strict=True)
        ]
        ax.legend(
            handles=handles,
            frameon=False,
            ncol=2,
            handletextpad=0.2,
            loc="lower left",
            bbox_to_anchor=(0, 1.01),
            borderaxespad=0,
        )
    fig.text(
        0.037,
        0.042,
        "Whiskers show one sample SD across seeds. Shuffling is charged the same latency as the ordered TCN. The rule is deterministic.",
        fontsize=9,
        color="#44637c",
    )
    fig.savefig(OUT / "distance.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    figure()
