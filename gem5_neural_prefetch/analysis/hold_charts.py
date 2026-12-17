"""Illustrate the measured backend intervention and paired cycle changes."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np
from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, plt, sheet
from list_charts import PURPLE, label
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator

OUT = Path(__file__).resolve().parents[1] / "measurement/brain/critical"
REPLICA = os.environ.get("NP_HOLD_REPLICA") == "1"
if REPLICA:
    OUT = OUT / "replica"
MODEL = "root_broad"


def draw(f, stem, pdf=None):
    suffix = "    /    TACOMA" if REPLICA else ""
    f.texts[0].set_text("GEM5    /    LOAD READINESS" + suffix)
    f.canvas.draw()
    for t in f.texts:
        box = t.get_window_extent(f.canvas.get_renderer())
        assert box.x0 >= 0 and box.x1 < f.bbox.xmax, t.get_text()
    f.savefig(OUT / (stem + ".png"), dpi=144)
    if pdf:
        pdf.savefig(f)
    plt.close(f)


def method(pdf):
    f = sheet(
        "01    /    INTERVENTION",
        "Does earlier data let the core finish sooner?",
        "Follow the same retired loads in both executions. Only the test harness sees the recorded timing difference.",
        "All instructions still execute. The prefetcher sees the actual cache response. The injected delay holds no memory queue entry.",
    )
    a = f.add_axes([0.043, 0.122, 0.914, 0.633])
    a.set(xlim=(0, 1), ylim=(0, 1))
    a.axis("off")

    def box(x, y, w, title, detail, c):
        a.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                0.154,
                boxstyle="round,pad=0.005,rounding_size=0.012",
                facecolor=c + "0C",
                edgecolor=c,
                linewidth=1.1,
            )
        )
        a.text(
            x + w / 2, y + 0.101, title, ha="center", size=12.5, color=c, weight="bold", va="center"
        )
        a.text(x + w / 2, y + 0.045, detail, ha="center", size=10.7, color=INK, va="center")

    def arrow(x, y, x1, y1):
        a.annotate(
            "",
            xy=(x1, y1),
            xytext=(x, y),
            arrowprops={"arrowstyle": "-|>", "lw": 1.3, "color": DIM, "mutation_scale": 15},
        )

    a.text(
        0.006,
        0.941,
        "1    Select the loads and measure the delay",
        weight="bold",
        size=15,
        color=INK,
    )
    box(0.008, 0.719, 0.287, "Fast late or missed", "No timely ML outcome", TEAL)
    box(0.352, 0.719, 0.287, "Match the load", "Same ordinal, PC and byte address", COBALT)
    box(0.696, 0.719, 0.296, "Measure each service time", "First issue to data arrival", PURPLE)
    arrow(0.301, 0.795, 0.346, 0.795)
    arrow(0.645, 0.795, 0.690, 0.795)
    a.text(
        0.006,
        0.606,
        "2    Rerun gem5 and delay result visibility on the faster side",
        weight="bold",
        size=15,
        color=INK,
    )
    box(0.008, 0.384, 0.188, "Data returns", "Normal cache path", TEAL)
    box(0.254, 0.384, 0.203, "Delay notification", "Service advantage", AMBER)
    box(0.519, 0.384, 0.203, "Writeback", "Wake dependents", COBALT)
    box(0.782, 0.384, 0.210, "Retirement", "Observe ROB stalls", PURPLE)
    for x, y in ((0.202, 0.248), (0.463, 0.513), (0.728, 0.776)):
        arrow(x, 0.462, y, 0.462)
    a.text(
        0.005,
        0.258,
        "3    Compare each rerun with its own original execution",
        weight="bold",
        size=15,
        color=INK,
    )
    box(0.008, 0.037, 0.287, "Target loads", "Extra cycles at the ROB head", TEAL)
    box(0.352, 0.037, 0.287, "Dependent loads", "Change in issue time after return", COBALT)
    box(0.696, 0.037, 0.296, "Measured window", "Change in elapsed CPU cycles", PURPLE)
    draw(f, "intervention", pdf)


def table(stem):
    with (OUT / (stem + ".csv")).open() as fp:
        data = list(csv.DictReader(fp))
    assert {r["model"] for r in data} == {MODEL}
    return {(r["case"], r["scope"]): r for r in data}


def axis(f, left, name, ws):
    a = f.add_axes([left, 0.198, 0.352, 0.471])
    a.set_title(name, loc="left", size=14, pad=14, weight="bold")
    a.set_yticks(range(len(ws)), [label(w) for w in ws])
    a.set_ylim(len(ws) - 0.5, -0.5)
    a.axvline(0, color=DIM, lw=1)
    a.axhline(len(ws) - 1.5, color=GRID, lw=1)
    a.grid(axis="x", color=GRID, lw=0.8)
    a.tick_params(length=0, pad=7, labelsize=10.3)
    a.xaxis.set_major_locator(MaxNLocator(5))
    a.set_axisbelow(True)
    return a


def asymmetric(pdf, t, ws):
    f = sheet(
        "02    /    SENSITIVITY",
        "What happens when a load gives up its timing advantage?",
        "Delay the earlier result in each comparison between the broad neural root gate and Stride + SPP.",
        "Each intervention has its own baseline and load set. The difference describes sensitivity and cannot be added to the original IPC gain.",
    )
    for i, (field, title) in enumerate(
        (("elapsed", "Elapsed CPU cycles"), ("delta_zero", "Cycles with no retirement"))
    ):
        a = axis(f, 0.121 + 0.477 * i, title, ws)
        for j, (k, name, c) in enumerate(
            (("restore", "Delay ML", TEAL), ("reverse", "Delay Fast", PURPLE))
        ):
            r = [t[k, w] for w in ws]
            v = np.array([float(x[field]) for x in r]) / 1e6
            e = np.array([float(x[field + "_sd"]) for x in r]) / 1e6
            a.errorbar(
                v,
                np.arange(len(ws)) + (0.14 if j else -0.14),
                xerr=e,
                fmt="o",
                capsize=2.5,
                color=c,
                ms=5.7,
                label=name,
            )
        a.set_xlabel("Change in millions of cycles, mean ± SD", labelpad=10)
        if not i:
            a.legend(loc="lower left", bbox_to_anchor=(-0.24, 1.10), frameon=False, ncol=2)
    draw(f, "sensitivity", pdf)


def pairs(pdf, t, ws):
    f = sheet(
        "03    /    MATCHED LOADS",
        "Does a prior stall identify a more sensitive load?",
        "Match the planned dose for two groups. Did delaying loads that stalled retirement under Fast cost ML more time?",
        "The first training seed supplies this diagnostic. Match by PC and service bins. One-cycle perturbations can shift later queueing.",
    )
    for i, (case, title) in enumerate(
        (
            ("exposed_minus_hidden", "Matched service differences"),
            ("exposed_one_minus_hidden_one", "One cycle per target"),
        )
    ):
        a = axis(f, 0.121 + 0.477 * i, title, ws)
        v = np.array([float(t[case, w]["elapsed"]) for w in ws]) / 1000
        a.scatter(v, np.arange(len(ws)), color=TEAL, s=36)
        a.set_xlabel("Exposed minus hidden (thousand CPU cycles)", labelpad=10)
    draw(f, "matched", pdf)


def feedback(pdf, t, ws):
    f = sheet(
        "04    /    ONE-CYCLE TEST",
        "What else changes when a load waits one extra cycle?",
        "Delay loads that stalled under Fast. Compare the full neural run with its own undelayed execution, fit 811.",
        "Target and other stalls sum to the change in zero-retirement cycles. The packet counts include spatial, root and child requests.",
    )
    a = axis(f, 0.121, "Where retirement stalls move", ws)
    b = axis(f, 0.598, "Change in ML packets issued", ws)
    rows = [t["exposed_one", w] for w in ws]
    y = np.arange(len(ws))
    for field, offset, name, color in (
        ("target_zero", -0.21, "Target loads", COBALT),
        ("other_zero", 0, "Other stalls", AMBER),
        ("delta_zero", 0.21, "Net", TEAL),
    ):
        values = [float(r[field]) / 1000 for r in rows]
        a.scatter(values, y + offset, color=color, s=30, label=name)
    a.legend(loc="lower left", bbox_to_anchor=(-0.22, 1.10), frameon=False, ncol=3)
    a.set_xlabel("Change in thousands of cycles", labelpad=10)
    b.scatter([float(r["delta_issued_btu"]) / 1000 for r in rows], y, color=PURPLE, s=34)
    b.set_xlabel("Change in thousands of packets", labelpad=10)
    draw(f, "feedback", pdf)


def cohorts(pdf):
    with (OUT / "cohorts.csv").open() as fp:
        data = {
            (r["window"], r["cohort"]): float(r["fewer_pending"]) / 1e6
            for r in csv.DictReader(fp)
        }
    groups = [
        ("Newly timely", ["recovered"], TEAL),
        ("Both late/miss", ["both_late_or_miss"], AMBER),
        ("ML other", ["other_unresolved"], COBALT),
        ("Rest", ["lost", "outside"], PURPLE),
    ]
    ws = sorted({w for w, _ in data if w != "all"}) + ["all"]
    values = np.array([[sum(data[w, k] for k in keys) for _, keys, _ in groups] for w in ws])
    assert np.allclose(values[:-1].sum(axis=0), values[-1])
    f = sheet(
        "05    /    ROB STALLS",
        "Which loads account for the change in ROB stalls?",
        "Millions of cycles with no retirement while an issued head load awaited data. Positive values mean less waiting under ML.",
        "Five-fit means. The first three columns split Fast gaps. ML other means no marked first use, late merge or L2 miss. Rest includes all remaining loads.",
    )
    y = np.arange(len(ws) - 1)
    a = f.add_axes([0.145, 0.252, 0.33, 0.442])
    a.set_yticks(y, [label(w).replace("PR ", "PageRank ") for w in ws[:-1]])
    a.set_ylim(len(y) - 0.5, -0.5)
    a.set_axisbelow(True)
    a.grid(axis="x", color=GRID)
    a.axvline(0, color=DIM, lw=1)
    a.tick_params(length=0, labelsize=11)
    a.xaxis.set_major_locator(MaxNLocator(6))
    for i, (_, _, c) in enumerate(groups):
        a.barh(y + 0.2 * (i - 1.5), values[:-1, i], height=0.18, color=c)
    a.set_title("Fast minus ML, million cycles", loc="left", size=12, pad=14, weight="bold")
    b = f.add_axes([0.49, 0.252, 0.48, 0.442])
    b.set(xlim=(-0.5, len(groups) + 0.5), ylim=a.get_ylim())
    b.axis("off")
    for i, (name, _, c) in enumerate(groups + [("Net", [], INK)]):
        b.text(i, -0.99, name, color=c, weight="bold", fontsize=10.8, ha="center")
        for j, row in enumerate(values):
            total = j == len(y)
            v = row[i] if i < len(groups) else row.sum()
            b.text(
                i, j + 0.44 * total, f"{v:+.2f}" if abs(v) >= 0.005 else "0.00",
                ha="center", va="center", color=c,
                weight="bold" if total or i == len(groups) else "normal", fontsize=12.5,
            )
    b.axhline(len(y) - 0.5, color=GRID, lw=1.4)
    f.text(0.42, 0.20, "All eight", ha="center", va="center", weight="bold", size=12)
    draw(f, "cohorts", pdf)


def propagation(pdf, t, ws):
    f = sheet(
        "06    /    DEPENDENT LOADS",
        "What changes when the core has to wait for an earlier ML result?",
        "Delay ML after the data arrives. Follow dependent loads that keep the same producer, then count stalls and total execution time.",
        "Later issue is relative to the producer’s data return. Elapsed time includes cycles with retirement. Changes in stalled cycles can offset each other.",
    )
    ax = f.add_axes([0.043, 0.16, 0.914, 0.585])
    ax.set(xlim=(0, 1), ylim=(len(ws) + 0.52, -1.82))
    ax.axis("off")
    for left, right, name, c in [
        (0.155, 0.399, "Dependent loads", COBALT),
        (0.419, 0.716, "Stalled cycles (M)", AMBER),
        (0.736, 1.0, "CPU cycles (M)", TEAL),
    ]:
        ax.text((left + right) / 2, -1.32, name, ha="center", size=14, color=c, weight="bold")
        ax.hlines(-1.08, left, right, color=c, lw=1.3)

    cols = (0.253, 0.39, 0.544, 0.693, 0.856, 0.98)
    ax.text(0.002, -0.45, "Window", weight="bold", size=12)
    for x, s in zip(cols, ("Linked", "Issue later", "On targets", "Elsewhere", "Elapsed", "SD")):
        ax.text(x, -0.45, s, ha="right", weight="bold", size=12, color=DIM)
    for i, w in enumerate(ws):
        row = t["restore", w]
        n = float(row["same_parent"])
        pct = 100 * float(row["stable_later"]) / n if n else None
        bold = w == "all"
        if bold or i % 2 == 0:
            ax.axhspan(i - 0.24, i + 0.7, color=TEAL if bold else DIM, alpha=0.10 if bold else 0.048)
        weight = "bold" if bold else "normal"
        ax.text(0.002, i + 0.36, label(w), weight=weight, size=13)
        sd = float(row["elapsed_sd"]) / 1e6
        cells = [f"{n:,.0f}", f"{pct:.1f}%" if n else "—"]
        cells += [f"{float(row[k]) / 1e6:+.2f}" for k in ("target_zero", "other_zero", "elapsed")]
        cells += [f"{sd:.2f}" if int(row["seeds"]) > 1 else "—"]
        for x, s, c in zip(cols, cells, (INK, COBALT, INK, INK, TEAL, DIM)):
            ax.text(x, i + 0.36, s, ha="right", color=c, weight=weight, size=13)
    fits = int(t["restore", "all"]["seeds"])
    note = "Mean counts across five fits. The later-issue share pools links across fits." if fits > 1 else "Fit 811 only."
    f.text(0.043, 0.137, note + " M = millions of cycles.", color=DIM, size=10.7)
    draw(f, "dependents", pdf)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method-only", action="store_true")
    if p.parse_args().method_only:
        method(None)
        return
    changes = table("changes")
    ws = sorted({w for _, w in changes if w != "all"}) + ["all"]
    with PdfPages(OUT / "Load-Readiness.pdf") as pdf:
        method(pdf)
        asymmetric(pdf, changes, ws)
        pairs(pdf, table("paired"), ws)
        feedback(pdf, changes, ws)
        cohorts(pdf)
        propagation(pdf, changes, ws)


if __name__ == "__main__":
    main()
