"""Recreate the English M10 figures from the exported tables alone."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[1] / "measurement/warnings"
NAVY, INK, MUTED, GRID = "#102b43", "#17364e", "#4f697c", "#dbe5eb"
GREEN, BLUE, ORANGE, PURPLE = "#007e71", "#2473b5", "#c36125", "#6843b2"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": NAVY,
        "axes.labelcolor": INK,
        "axes.titlesize": 15,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def read(file):
    with (ROOT / (file + ".csv")).open() as f:
        return list(csv.DictReader(f))


def pick(rows, **kwargs):
    group = [r for r in rows if all(r[key] == str(v) for key, v in kwargs.items())]
    assert len(group) == 1, (kwargs, len(group))
    return group[0]


def total(rows, key):
    return sum(float(r[key]) for r in rows)


PDF = None


def page(n, title, subtitle):
    f = plt.figure(figsize=(15.6, 8.65), facecolor="white")
    f.text(
        0.042,
        0.943,
        "GEM5    /    M10      +      LEVEL 3 ADVANCE WARNING",
        color=GREEN,
        fontsize=11.5,
        weight="bold",
    )
    f.text(0.955, 0.943, f"{n:02d}   /   06", ha="right", color=MUTED, weight="bold")
    f.text(0.041, 0.87, title, fontsize=24, weight="bold")
    f.text(0.043, 0.822, subtitle, fontsize=13.3, color=MUTED)
    return f


def finish(f, name, note1, note2):
    f.add_artist(plt.Line2D([0.042, 0.956], [0.132, 0.132], transform=f.transFigure, color=GRID))
    f.text(0.043, 0.085, note1, fontsize=12, weight="bold")
    f.text(0.043, 0.044, note2, fontsize=10.7, color=MUTED)
    f.savefig(ROOT / (name + ".png"), dpi=155)
    if PDF is not None:
        PDF.savefig(f)
    plt.close(f)


def clean(ax):
    ax.xaxis.grid(True, color=GRID, alpha=0.75)
    ax.set_axisbelow(True)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=6)


def combined():
    rows = read("fast_levels")
    f = page(
        1,
        "Can we see the first gap while Fast is still working?",
        "Fast = L1D Stride + L2 SPP. The current load has no gap. Forecast the first miss or late merge in the next 32 loads at its PC.",
    )
    f.text(0.043, 0.732, "01    What the warning can reach", size=16, weight="bold")
    f.text(
        0.043,
        0.689,
        "Share of first-gap stall weight flagged at least 144 cycles early",
        size=11.3,
        color=MUTED,
    )
    ax = f.add_axes([0.156, 0.236, 0.306, 0.405])
    names = ["random", "local", "L2", "L2_rel", "L3", "L3_full"]
    labels = ["Random", "Local history", "Level 2", "+ M9 relations", "+ Semantics", "All features"]
    shares = [
        float(
            pick(rows, task="first", horizon=32, inputs=k, transfer="time", policy="rank")[
                "lead_share"
            ]
        )
        for k in names
    ]
    clean(ax)
    ax.barh(range(6), shares, height=0.58, color=[MUTED, MUTED, BLUE, GREEN, PURPLE, PURPLE])
    ax.invert_yaxis()
    ax.set_yticks(range(6), labels)
    ax.set_xlim(0, 0.425)
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    for i, v in enumerate(shares):
        ax.text(v + 0.006, i, f"{v:.2%}", va="center", weight="bold")
    f.text(0.54, 0.732, "02    Where M9 relations help", size=16, weight="bold")
    f.text(
        0.54,
        0.689,
        "Change from Level 2 after adding published producer records",
        color=MUTED,
        size=11.3,
    )
    win = [
        r
        for r in read("fast_windows")
        if r["task"] == "first"
        and r["horizon"] == "32"
        and r["transfer"] == "time"
        and r["policy"] == "rank"
    ]
    diff = []

    def fraction(r):
        return float(r["ready_weight"]) / float(r["weight"])

    for r in win:
        if r["inputs"] != "L2":
            continue
        _, kernel, graph = r["window"].split("__")[0].split("_")
        value = 100 * (fraction(pick(win, window=r["window"], inputs="L2_rel")) - fraction(r))
        diff.append((value, kernel.upper() + " " + graph.replace("20", "")))
    diff.sort(reverse=True)
    right = f.add_axes([0.636, 0.255, 0.311, 0.392])
    clean(right)
    right.barh(
        range(len(diff)),
        [v for v, _ in diff],
        height=0.53,
        color=[GREEN if v > 0 else ORANGE for v, _ in diff],
    )
    right.set_yticks(range(len(diff)), [label for _, label in diff], fontsize=10.7)
    right.axvline(0, color=MUTED, linewidth=1.1)
    right.invert_yaxis()
    a, b = min(v for v, _ in diff), max(v for v, _ in diff)
    pad = 0.165 * (b - a)
    right.set_xlim(a - pad, b + pad)
    for j, (v, _) in enumerate(diff):
        right.text(
            v + (0.12 if v >= 0 else -0.12),
            j,
            "≈0.00" if abs(v) < 0.005 else f"{v:+.2f}",
            va="center",
            ha="left" if v >= 0 else "right",
            size=10.3,
            weight="bold",
        )
    right.xaxis.set_major_locator(MaxNLocator(nbins=5))
    right.set_xlabel("Percentage points")
    finish(
        f,
        "conventional",
        "Level 1 sees a gap. Level 2 tracks recent outcomes and pressure. Level 3 forecasts when the next gap will occur.",
        "Later windows, top 10% of eligible sampled queries per window. Count the earliest warning per target. This measures warning time, before address generation.",
    )


def timing():
    rows = read("fast_timing")
    pooled = [r for r in rows if r["window"] == "all"]
    all_gaps = pooled[0]
    f = page(
        2,
        "How many cycles do we actually have?",
        f"First gap within 32 loads at the same PC. Count each of {int(all_gaps['targets']):,} demands once, at its earliest eligible sampled commit.",
    )
    f.text(0.043, 0.732, "01    Lead time by distance to the first gap", size=15.5, weight="bold")
    f.text(0.043, 0.685, "Rows group demands by distance in same-PC loads", size=11.3, color=MUTED)
    groups = pooled[1:]
    ax = f.add_axes([0.125, 0.255, 0.332, 0.313])
    clean(ax)
    labels = [
        a if a == b else a + "–" + b for a, b in ((r["min_step"], r["max_step"]) for r in groups)
    ]
    left = np.zeros(len(groups))
    for key, label, color in (
        ("issued", "Already issued", MUTED),
        ("short", "0 < lead < 144", ORANGE),
        ("possible", "144+ cycles", GREEN),
    ):
        frac = np.array([int(r[key]) / int(r["targets"]) for r in groups])
        ax.barh(range(len(groups)), frac, left=left, height=0.66, color=color, label=label)
        for j, val in enumerate(frac):
            if val > 0.10:
                ax.text(
                    left[j] + val / 2,
                    j,
                    f"{val:.0%}",
                    ha="center",
                    va="center",
                    size=10.6,
                    weight="bold",
                    color="white",
                )
        left += frac
    ax.invert_yaxis()
    ax.set_yticks(range(len(groups)), labels)
    ax.set_xlim(0, 1)
    ax.set_xticks(np.arange(0, 1.01, 0.25))
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_xlabel("Share of distinct demands", labelpad=8)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.225, 1.025),
        ncol=3,
        frameon=False,
        handlelength=1.2,
        columnspacing=1.4,
        fontsize=10.8,
    )
    f.text(0.523, 0.732, "02    Hold the distance at 9–16 loads", size=15.5, weight="bold")
    f.text(0.523, 0.685, "Share with at least 144 cycles left", size=11.3, color=MUTED)
    f.text(0.951, 0.685, "Median lead", size=11.3, color=MUTED, ha="right")
    wins = [r for r in rows if r["window"] != "all" and r["min_step"] == "9"]
    wins.sort(key=lambda r: float(r["median_cycles"]), reverse=True)
    right = f.add_axes([0.612, 0.236, 0.228, 0.402])
    clean(right)
    names = []
    for j, r in enumerate(wins):
        _, kernel, graph = r["window"].split("__")[0].split("_")
        names.append(kernel.upper() + " " + graph.replace("20", ""))
        frac = int(r["possible"]) / int(r["targets"])
        median = float(r["median_cycles"])
        color = GREEN if median >= 144 else BLUE if median > 0 else ORANGE
        right.barh(j, frac, height=0.59, color=color)
        right.text(frac + 0.02, j, f"{frac:.1%}", va="center", weight="bold", size=10.3)
        right.text(
            1.49,
            j,
            f"{median:,.1f}".removesuffix(".0") + " cyc",
            va="center",
            ha="right",
            color=color,
            weight="bold",
            size=10.6,
        )
    right.set_yticks(range(len(wins)), names, fontsize=10.7)
    right.invert_yaxis()
    right.set_xlim(0, 1)
    right.set_xticks([0, 0.5, 1])
    right.xaxis.set_major_formatter(PercentFormatter(1, 0))
    finish(
        f,
        "timing",
        "An out-of-order core can issue a later load before this one commits. A negative lead means the demand has already issued.",
        "Lead = demand issue time − query commit time. The 144-cycle screen assumes 16 cycles for the decision and 128 for service. These are timing opportunities before prediction.",
    )


def overview():
    rows = read("failure_summary")
    native = read("native")
    f = page(
        3,
        "How much of the problem starts with a broken stride?",
        "16 GAP windows  /  Fast B2 combines L1D Stride with L2 SPP. A residual is a late merge or a repeat miss in the NoPF L2-miss cohort.",
    )
    left = f.add_axes([0.145, 0.257, 0.335, 0.422])
    labels = [
        "Other irregular",
        "Stable break",
        "Steady stride",
        "Same line",
        "Alternating",
        "Cold",
    ]
    keys = ["irregular", "stable_break", "regular", "same_line", "alternating", "cold"]
    f.text(0.043, 0.736, "01    Retired load sequence", size=16, weight="bold")
    f.text(
        0.043, 0.696, "Share of residual stall weight by same-PC pattern", color=MUTED, size=11.4
    )
    vals = [float(pick(rows, kernel="ALL", pattern=k)["residual_stall"]) for k in keys]
    v = np.array(vals) / sum(vals)
    order = np.argsort(-v)
    clean(left)
    left.barh(
        np.arange(6), v[order], height=0.55, color=[ORANGE if i == 1 else BLUE for i in order]
    )
    left.set_yticks(np.arange(6), np.array(labels)[order], fontsize=11.5)
    left.invert_yaxis()
    left.set_xlim(0, 1.13)
    left.set_xticks(np.arange(0, 1.1, 0.25))
    left.xaxis.set_major_formatter(PercentFormatter(1, 0))
    for j, i in enumerate(order):
        left.text(v[i] + 0.017, j, f"{v[i]:.2%}", va="center", weight="bold", size=11.2)
    right = f.add_axes([0.523, 0.202, 0.434, 0.565])
    right.set_axis_off()
    right.text(0, 0.945, "02    Native Stride observations", size=16, weight="bold")
    right.text(
        0, 0.87, "Read-side breaks following a confident, correct step", size=11.4, color=MUTED
    )
    names = [
        "Fast residual demands",
        "At a native first break",
        "With warning time above zero",
        "With at least 144 cycles of lead",
    ]
    vals = [total(native, k) for k in ("fast_gaps", "gap", "early_32", "room144_32")]
    for j, (name, val) in enumerate(zip(names, vals)):
        y = 0.735 - 0.143 * j
        right.text(0, y, name, va="center", fontsize=12)
        right.text(0.765, y, f"{val:,.0f}", ha="right", va="center", fontsize=14, weight="bold")
        right.text(
            1, y, f"{val / vals[0]:.3%}", ha="right", va="center", color=PURPLE, weight="bold"
        )
        right.axhline(y - 0.07, color=GRID, lw=1)
    right.text(
        0, 0.12, "Each demand counts once. The earliest eligible query may", size=11, color=MUTED
    )
    right.text(0, 0.06, "precede a break by up to 32 distinct native steps.", size=11, color=MUTED)
    p = total(native, "program_kept_step") / max(1, total(native, "program_comparable"))
    finish(
        f,
        "opportunity",
        f"{p:.1%} of comparable native breaks still took the expected virtual step in program order.",
        "The left panel uses stall cycles. The right panel counts loads. The 144-cycle example allows 16 cycles for decisions and 128 for service.",
    )


def ablation():
    rows = read("probes")
    ctrl = read("control")
    f = page(
        4,
        "Which inputs warn of trouble before a load issues?",
        "Fit on the earlier region of each program and graph. Measure on the later region. Both tasks use eight steps of lookahead.",
    )
    names = [
        "PC",
        "+ Address",
        "+ Timing",
        "+ History",
        "+ Semantics",
        "+ Values",
        "+ Cross-PC",
        "+ Dataflow",
    ]
    models = [f"E{i}" for i in range(8)]
    for col, (data, key, title, caption, base) in enumerate(
        [
            (
                rows,
                "window_ap",
                "01    First native Stride break",
                "Next eight distinct native steps, starting with a match",
                BLUE,
            ),
            (
                ctrl,
                "mean_ap",
                "02    Future Fast gap",
                "Eighth future load at the same PC, starting at commit",
                GREEN,
            ),
        ]
    ):
        candidates = [
            r
            for r in data
            if r.get("leaves", "7") == "7"
            and r["transfer"] == "time"
            and float(r.get("budget", 0.1)) == 0.1
            and r["horizon"] == "8"
            and r["policy"] == "rank"
        ]
        x = 0.043 + col * 0.485
        f.text(x, 0.732, title, size=16, weight="bold")
        f.text(x, 0.691, caption, size=11.2, color=MUTED)
        vals = [float(pick(candidates, model=m)[key]) for m in models]
        ref = float(pick(candidates, model="random")[key])
        ax = f.add_axes([x + 0.094, 0.243, 0.315, 0.405])
        clean(ax)
        ax.barh(
            np.arange(8), vals, color=[base if i < 4 else PURPLE for i in range(8)], height=0.60
        )
        ax.axvline(ref, ls="--", color=ORANGE, lw=2)
        ax.invert_yaxis()
        ax.set_yticks(np.arange(8), names)
        ax.set_xlim(0, max(vals + [ref]) * 1.24)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(PercentFormatter(1, 1))
        for i, val in enumerate(vals):
            ax.text(
                val + max(vals) * 0.022, i, f"{val:.2%}", va="center", fontsize=10.5, weight="bold"
            )
        f.text(
            x, 0.175, f"Average precision   /   base rate {ref:.2%}", color=ORANGE, fontsize=11.3
        )
    finish(
        f,
        "inputs",
        "Each row adds a feature group. Both panels average precision–recall performance equally over eight held-out windows.",
        "History uses native confidence on the left and observed service times on the right. Only retired values and earlier writers enter the context.",
    )


def transfer():
    rows = read("control")
    f = page(
        5,
        "How often does an early warning leave enough time?",
        "Commit-time control  /  Predict whether the same PC will have a late merge or miss again. The left panel requires at least 144 cycles of lead.",
    )
    f.text(0.043, 0.732, "01    What changes with lookahead?", size=16, weight="bold")
    f.text(
        0.043,
        0.692,
        "Share of sampled Fast residual stall weight flagged in time",
        size=11.5,
        color=MUTED,
    )
    ax = f.add_axes([0.095, 0.273, 0.382, 0.37])
    values = []
    for k, (m, label, c) in enumerate(
        [
            ("random", "Random", GRID),
            ("E0", "PC", BLUE),
            ("E3", "History", GREEN),
            ("E7", "All inputs", PURPLE),
        ]
    ):
        v = [
            float(pick(rows, model=m, policy="rank", transfer="time", horizon=h)["stall_share"])
            for h in (1, 8, 32)
        ]
        values.extend(v)
        ax.bar(np.arange(3) + (k - 1.5) * 0.20, v, 0.18, color=c, label=label, zorder=3)
    for j, v in enumerate(values[-3:]):
        ax.text(
            j + 0.30, v + 0.012, f"{v:.1%}", ha="center", color=PURPLE, weight="bold", fontsize=11
        )
    ax.legend(
        frameon=False,
        loc="upper left",
        ncol=4,
        bbox_to_anchor=(-0.06, -0.18),
        fontsize=10.4,
        handlelength=1.2,
        columnspacing=1.35,
    )
    ax.set_xticks(range(3), ["1 load", "8 loads", "32 loads"])
    ax.set_ylim(0, max(values) * 1.15)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 1))
    ax.yaxis.grid(True, color=GRID)
    ax.tick_params(length=0, pad=5)
    f.text(0.54, 0.732, "02    Can we keep a 10% budget?", size=16, weight="bold")
    f.text(0.54, 0.692, "All inputs, 32-load lookahead, actual alert rate", size=11.5, color=MUTED)
    details = read("control_windows")
    subset = [
        r
        for r in details
        if r["model"] == "E7"
        and r["horizon"] == "32"
        and r["transfer"] == "time"
        and r["policy"] == "frozen"
    ]
    labels = []
    rate = []
    for r in subset:
        _, kernel, graph = r["window"].split("__")[0].split("_")
        labels.append(kernel.upper() + " " + graph.replace("20", ""))
        rate.append(int(r["alerts"]) / int(r["queries"]))
    right = f.add_axes([0.647, 0.238, 0.275, 0.414])
    clean(right)
    right.barh(np.arange(len(rate)), rate, color=PURPLE, height=0.57)
    right.axvline(0.1, color=ORANGE, ls="--", lw=2)
    right.set_yticks(range(len(rate)), labels)
    right.invert_yaxis()
    right.set_xlim(0, max(0.13, max(rate) * 1.22))
    right.xaxis.set_major_locator(MaxNLocator(nbins=4))
    right.xaxis.set_major_formatter(PercentFormatter(1, 0))
    for j, v in enumerate(rate):
        label = "<0.01%" if 0 < v < 0.0001 else f"{v:.1%}"
        right.text(
            v + 0.006,
            j,
            label,
            va="center",
            fontsize=10,
            weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
        )
    finish(
        f,
        "lead_time",
        "The left panel ranks the top 10% within each test window. The right panel applies a single threshold learned on earlier windows.",
        "The 144-cycle screen assumes 16 decision cycles and 128 service cycles. A useful warning still needs a correct address and a free issue slot.",
    )


def horizon():
    rows = [
        r
        for r in read("probes")
        if r["policy"] == "rank"
        and r["horizon"] == "8"
        and r["transfer"] == "time"
        and r["leaves"] == "7"
    ]
    f = page(
        6,
        "How much does an early Stride warning buy?",
        "Native task  /  The same trigger can warn repeatedly about one demand. Only its earliest warning earns credit.",
    )
    f.text(0.043, 0.736, "01    Budget and reach", size=16, weight="bold")
    f.text(
        0.043, 0.692, "Share of reachable gap demands warned before issue", size=11.4, color=MUTED
    )
    ax = f.add_axes([0.09, 0.276, 0.38, 0.364])
    sequence = [
        ("random", "Random", MUTED),
        ("E3", "History", BLUE),
        ("E7", "All inputs", GREEN),
        ("joint", "Gap label", PURPLE),
    ]
    for k, label, color in sequence:
        sel = sorted([r for r in rows if r["model"] == k], key=lambda r: float(r["budget"]))
        ax.plot(
            [float(r["budget"]) for r in sel],
            [float(r["reachable_recall"]) for r in sel],
            label=label,
            color=color,
            lw=2.3,
            marker="o",
            markersize=5,
        )
    ax.grid(True, color=GRID, alpha=0.75)
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.05, 0.1, 0.2, 0.5, 1.0])
    ax.minorticks_off()
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(-0.025, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_xlabel("Fraction of eligible triggers selected")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(-0.10, -0.21),
        ncol=4,
        frameon=False,
        fontsize=10,
        handlelength=1.4,
        columnspacing=1.25,
    )
    f.text(0.54, 0.736, "02    Time left to act", size=16, weight="bold")
    f.text(
        0.54, 0.692, "Unique Fast gaps with enough lead, all inputs at 10%", size=11.4, color=MUTED
    )
    right = f.add_axes([0.60, 0.276, 0.34, 0.364])
    row = pick(rows, model="E7", budget=0.1)
    d = [0, 4, 8, 16, 32, 64]
    for service, color in [(64, BLUE), (128, GREEN), (256, ORANGE)]:
        vals = [int(row["room" + str(service + q)]) for q in d]
        right.plot(
            range(len(d)),
            vals,
            label=str(service) + " cycles",
            color=color,
            lw=2.4,
            marker="o",
            markersize=5,
        )
    right.set_xticks(range(len(d)), d)
    right.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
    right.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    right.set_ylim(bottom=0)
    right.set_xlabel("Decision delay in cycles")
    right.yaxis.grid(True, color=GRID)
    right.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(-0.04, -0.21),
        ncol=3,
        fontsize=10,
        handlelength=1.3,
        columnspacing=1.1,
    )
    finish(
        f,
        "budget",
        "Reachable gaps are first breaks with a Fast gap and at least one pre-issue trigger within eight steps.",
        "The curves on the right reserve 64, 128 or 256 additional cycles. The curves on the left use equal offline ranking budgets.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, help="optional six-page slide handout")
    args = parser.parse_args()
    if args.pdf:
        from matplotlib.backends.backend_pdf import PdfPages

        PDF = PdfPages(args.pdf, metadata={"Title": "M10 | Advance warning in gem5"})
    combined()
    timing()
    overview()
    ablation()
    transfer()
    horizon()
    if PDF is not None:
        PDF.close()
