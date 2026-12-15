"""Ablate timing and compare whole-load recovery on a common axis."""

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("raw/routing/a/mpl").resolve()))
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path("measurement/routing/a")


def rows(table):
    with (OUT / (table + ".csv")).open() as f:
        return list(csv.DictReader(f))


def figure():
    result = {r["model"]: r for r in rows("summary") if r["split"] == "all"}
    clock = {r["model"]: r for r in rows("timing")}
    names = {
        "counts": "Count rule",
        "scalar": "Current MLP",
        "conv": "Distance convolution",
        "selected": "Ordered TCN",
        "shuffle": "Shuffled TCN",
        "prior_tcn": "Earlier TCN",
    }
    ink = "#14283b"
    blue = "#115d9c"
    green = "#0a7d72"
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
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=0.18, right=0.95, bottom=0.23, top=0.74, wspace=0.2)
    fig.text(
        0.037,
        0.903,
        "A faster readout changes which loads arrive in time",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.037,
        0.837,
        "Frozen commit opportunities  /  Eight later windows  /  Five seeds per trained model",
        fontsize=11,
        color="#44637c",
    )
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce5ec", linewidth=0.8)
        ax.tick_params(length=0, pad=5)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.invert_yaxis()
    left.set_yticks(range(len(names)), list(names.values()))
    right.set_yticks([])
    left.set_xlim(12, 42)
    left.set_xticks([15, 20, 25, 30, 35, 40])
    right.set_xlim(17, 42)
    right.set_xticks([20, 25, 30, 35, 40])
    left.set_xlabel("Net additional timely loads (thousands)", labelpad=8)
    right.set_xlabel("Net at each modeled latency (thousands)", labelpad=8)
    for i, k in enumerate(names):
        r = result[k]
        for offset, m, color in ((-0.15, "net", blue), (0.15, "onset_net", green)):
            left.errorbar(
                float(r[m]) / 1000,
                i + offset,
                xerr=float(r[m + "_sd"] or 0) / 1000,
                fmt="o",
                ms=6,
                color=color,
                elinewidth=1.7,
                capsize=3,
            )
        original = float(r["net"]) / 1000
        slower = clock.get(k + "_padded", result["conv_dense"] if k == "conv" else None)
        if slower:
            comparison = float(slower["net"]) / 1000
            right.plot([comparison, original], [i, i], color="#a0b1be", lw=2)
            right.plot(comparison, i, marker="o", ms=7, color="#bd5527")
        right.plot(original, i, "o", ms=7, color=blue)
        right.text(original + 0.85, i, f"{original:.1f}", va="center", fontsize=9)
    for ax, items in (
        (left, [("All loads", blue), ("Onsets", green)]),
        (right, [("Native schedule", blue), ("Longer schedule", "#bd5527")]),
    ):
        handles = [
            Line2D([], [], marker="o", ls="", color=color, label=title) for title, color in items
        ]
        ax.legend(
            handles=handles,
            ncol=2,
            frameon=False,
            handletextpad=0.2,
            loc="lower left",
            bbox_to_anchor=(0, 1),
            borderaxespad=0,
        )
    fig.text(
        0.037,
        0.07,
        "The longer schedule charges TCN timing for the rule and MLP, and a full dense readout for the distance convolution.",
        fontsize=9,
        color="#44637c",
    )
    fig.text(
        0.037,
        0.032,
        "Whiskers show one seed SD. Onsets follow a healthy committed load at the same PC. The count rule is deterministic.",
        fontsize=9,
        color="#44637c",
    )
    fig.savefig(OUT / "timing.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    figure()
