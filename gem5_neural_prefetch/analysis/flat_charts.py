"""Redraw the comparison from the checked-in replay and frozen parameters."""

import json

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
from flat_report import DATA, models, only, rows
from frozen_indicator import BUNDLE
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

INK, DIM, GRID, GREEN, BLUE, GOLD = "#102d43", "#47647a", "#dce5eb", "#067867", "#2266a5", "#b56119"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "text.color": INK,
        "xtick.color": DIM,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        **{"axes.spines." + k: False for k in ("top", "left", "right", "bottom")},
    }
)


def panel(f, x, title, unit):
    ax = f.add_axes([x, 0.274, 0.332, 0.445])
    ax.set_title(title, loc="left", color=INK, pad=18, weight="bold", size=14)
    ax.set_xlabel(unit, color=DIM, labelpad=11)
    ax.tick_params(length=0, pad=7, labelsize=11)
    ax.grid(axis="x", c=GRID)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.48, 5.48)
    return ax


def render(pdf, subset):
    params = json.loads((BUNDLE / "indicator.json").read_text())
    spec = models()
    name = params["name"]
    labels = {
        "narrow": "Scalar  ·  4 units",
        "mlp": "Scalar  ·  8 units",
        "compact": f"Flat {spec['compact']['history']}  ·  4 units",
        "flat4": "Flat 4  ·  8 units",
        "flat8": "Flat 8  ·  8 units",
        "flat16": "Flat 16  ·  8 units",
    }
    keys = list(labels)

    def values(key, timing):
        return only(
            rows("summary"), name=key, choice="packed", timing=timing, subset=subset, service=-1
        )[0]

    f = plt.figure(figsize=(15.6, 8.65), facecolor="white")
    f.text(0.043, 0.934, "GEM5    /    FROZEN INDICATOR", color=GREEN, weight="bold", size=11)
    f.text(
        0.953,
        0.934,
        "ALL EIGHT WINDOWS" if subset == "all" else "SIX WINDOWS WITHOUT PAGERANK",
        ha="right",
        color=DIM,
        weight="bold",
        size=11,
    )
    f.text(0.041, 0.857, "Should the MLP read the full sequence?", weight="bold", size=24)
    f.text(
        0.043,
        0.807,
        "Five seeds per model, recorded service. Flat inputs append eight values per published commit. History length appears after Flat.",
        color=DIM,
        size=12.4,
    )
    a = panel(f, 0.148, "Ranking timely actions", "Average precision  •  mean ± one seed SD")
    b = panel(
        f, 0.613, "Timely reach after scheduling", "Fast gaps reached with ideal address choice (%)"
    )
    for i, k in enumerate(keys):
        y = len(keys) - 1 - i
        match, hw = values(k, "matched"), values(k, "hardware")
        for ax in [a, b]:
            if k == name:
                ax.axhspan(y - 0.43, y + 0.43, color="#e4f4ee", zorder=-1)
        for col, offset, field, lab in [
            (BLUE, 0.115, "later_observed_ap", "Later phase"),
            (GOLD, -0.115, "unseen_observed_ap", "Algorithm omitted"),
        ]:
            a.errorbar(
                float(hw[field]),
                y + offset,
                xerr=float(hw[field + "_sd"]),
                fmt="o",
                ms=7.5,
                lw=1.7,
                color=col,
                capsize=3,
                label=lab if i == 0 else None,
            )
        left, right = float(hw["reach"]), float(match["reach"])
        b.plot([left, right], [y, y], c="#abc0cb", lw=2.5)
        for col, val, lab, align, dx in [
            (GREEN, left, "32 MAC lanes", "right", -6),
            (BLUE, right, "Matched timing", "left", 6),
        ]:
            b.plot(val, y, "o", ms=8, c=col, label=lab if i == 0 else None)
            b.annotate(
                f"{val:.2f}",
                (val, y),
                textcoords="offset points",
                xytext=(dx, 0),
                ha=align,
                va="center",
                fontsize=10.5,
                weight="bold",
                color=col,
            )
    a.set_yticks(np.arange(len(keys))[::-1], [labels[k] for k in keys])
    b.set_yticks(np.arange(len(keys))[::-1], [f"II {values(k, 'hardware')['ii_32']}" for k in keys])
    for ax in [a, b]:
        ax.margins(x=0.19)
        ax.legend(
            frameon=False,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.167),
            fontsize=11.3,
            handletextpad=0.4,
        )
    f.add_artist(plt.Line2D([0.043, 0.956], [0.135, 0.135], transform=f.transFigure, c=GRID))
    shape = " → ".join(map(str, params["shape"]))
    gate = params["gate"]
    f.text(
        0.043,
        0.077,
        f"Frozen  •  {labels[name]}     {shape}     INT{params['weight_bits']}     Seed {params['seed']}     Utility ≥ {gate['utility']}   and   risk ≥ {gate['risk']}",
        size=13.3,
        weight="bold",
        color=GREEN,
    )
    f.text(
        0.043,
        0.034,
        "Selection used early windows only. Matched timing allows one query per cycle with 16 decision cycles. II is the minimum interval between queries.",
        color=DIM,
        size=11,
    )
    f.savefig(DATA / (subset + ".png"), dpi=135)
    pdf.savefig(f)
    plt.close(f)


if __name__ == "__main__":
    with PdfPages(
        DATA / "Flat-MLP.pdf",
        metadata={"Title": "Freezing the prefetch indicator", "CreationDate": None},
    ) as pdf:
        for subset in ("all", "nonPR"):
            render(pdf, subset)
