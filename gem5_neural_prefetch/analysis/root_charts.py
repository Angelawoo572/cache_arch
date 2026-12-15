"""Illustrate both the mechanism and the two different timing comparisons."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from address_charts import AMBER, COBALT, DIM, INK, TEAL, bars, pane, sheet
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "measurement/relation"


def rows(tag):
    with (OUT / ("root_" + tag + ".csv")).open() as f:
        return list(csv.DictReader(f))


def fmt(x):
    return f"{x:,.0f}"


def save(f, name, pdf):
    f.texts[0].set_text("GEM5   /   POINTER RELATIONS")
    f.canvas.draw()
    for t in f.texts:
        box = t.get_window_extent(f.canvas.get_renderer())
        assert box.x0 >= 0 and box.x1 < f.bbox.xmax, t.get_text()
    pdf.savefig(f)
    f.savefig(OUT / (name + ".png"), dpi=140)
    plt.close(f)


def setup(pdf):
    f = sheet(
        "01     /     DATA AND TIMING",
        "The pointer path needs its own trigger",
        "An ordinary commit asks whether this load needs help. A pointer plan asks whether a different load will need the returned value.",
        "The original gate admitted two of 1,629,688 pointer opportunities. The separate trigger below is experimental. Root and child each spend a shared token.",
    )
    a = f.add_axes([0.041, 0.147, 0.918, 0.597])
    a.set_axis_off()
    a.set_xlim(0, 100)
    a.set_ylim(0, 46)

    def box(x, y, w, h, c, title, body):
        a.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.25,rounding_size=.7",
                edgecolor=c,
                facecolor=c + "0B",
                lw=1.35,
            )
        )
        a.text(x + 1.3, y + h - 2.25, title, size=13.2, color=c, weight="bold", va="top")
        a.text(x + 1.3, y + h - 5.2, body, size=11.5, va="top", linespacing=1.42)

    def arrow(x, y, b, z, c):
        a.annotate(
            "",
            xy=(b, z),
            xytext=(x, y),
            arrowprops={"arrowstyle": "-|>", "color": c, "lw": 1.8, "mutation_scale": 15},
        )

    box(
        1,
        28,
        20,
        16,
        COBALT,
        "Frozen Indicator",
        "21 → 4 → 2 MLP\nGap risk + utility\nC / P / F decisions",
    )
    box(
        26,
        28,
        23,
        16,
        COBALT,
        "A at consumer commit",
        "Per-load distance counts\nFirst eligible line in bin\nDecline if empty",
    )
    box(
        54,
        28,
        20,
        16,
        INK,
        "Shared issuer",
        "8 pending entries\n4-cycle launch interval\nFast traffic goes first",
    )
    box(
        79,
        28,
        20,
        16,
        INK,
        "Timely use",
        "Count all fragments\nby demand issue.\nFeed back at commit.",
    )
    arrow(21.3, 36, 25.7, 36, COBALT)
    arrow(49.3, 36, 53.7, 36, COBALT)
    arrow(74.3, 36, 78.7, 36, INK)
    a.plot([11, 11, 58], [27.7, 24, 24], color=COBALT, lw=1.5)
    arrow(58, 24, 58, 27.9, COBALT)
    a.text(34, 24.7, "Original producer and fill choices", color=COBALT, ha="center", size=11)
    box(
        1,
        2,
        20,
        16,
        TEAL,
        "Producer commit",
        "Use the learned pair\nand +8 B array stride.\nNo future values.",
    )
    box(
        26,
        2,
        23,
        16,
        TEAL,
        "B requests the root",
        "Look ahead 8 words.\nFour line entries merge\nmatching requests.",
    )
    box(
        54,
        2,
        20,
        16,
        TEAL,
        "Root response",
        "Read the selected word\nonly after return.\nApply learned offset.",
    )
    box(
        79,
        2,
        20,
        16,
        TEAL,
        "B requests child",
        "BFS uses the pointer.\nCC learns +4 bytes.\nSkip recent lines.",
    )
    arrow(21.3, 10, 25.7, 10, TEAL)
    a.plot([41, 41, 61], [18.3, 21, 21], color=TEAL, lw=1.5)
    arrow(61, 21, 61, 27.9, TEAL)
    arrow(65, 27.7, 65, 18.3, TEAL)
    arrow(74.3, 10, 78.7, 10, TEAL)
    a.plot([89, 89, 71], [18.3, 22, 22], color=TEAL, lw=1.5)
    arrow(71, 22, 71, 27.9, TEAL)
    a.text(49, 19.1, "Root issue", size=11, color=TEAL, ha="center")
    a.text(81, 22.8, "Child issue", size=11, color=TEAL, ha="center")
    save(f, "paths", pdf)


def gains(pdf):
    f = sheet(
        "02     /     MEASURED OVERLAP",
        "Fetching the pointer early adds 42,524 timely loads",
        "Four BFS and CC windows. The left panel counts exact targets before scheduling. The right panel compares the whole system to compact A alone.",
        "The two panels use different denominators. Counts refer to recorded Fast gaps. The historical estimate uses only completed producer service times.",
    )
    left = rows("later")
    series = ["returned", "ewma", "128"]
    values = [
        sum(int(r["timely_exact"]) for r in left if r["latency"] == k and r["transform"] == "8")
        for k in series
    ]
    a = pane(
        f,
        0.147,
        0.311,
        "Before queueing",
        "Timely exact targets",
        ["Wait for value", "Read early", "128-cycle root"],
    )
    bars(a, values, [DIM, TEAL, COBALT], 102000, fmt)
    a.set_xticks([0, 25000, 50000, 75000], ["0", "25k", "50k", "75k"])
    rhs = rows("totals_later")
    groups = [("return", 0), ("gated", 0), ("unmerged", 0), ("chosen", 0), ("chosen", 128)]
    vals = [
        int(
            next(
                r["net"]
                for r in rhs
                if r["mode"] == k and int(r["service"]) == s and r["latency"] == "8"
            )
        )
        for k, s in groups
    ]
    a = pane(
        f,
        0.619,
        0.328,
        "After sharing the issuer",
        "Net whole loads above compact A",
        ["Wait for value", "Original gate", "No root reuse", "4 root entries", "128-cycle root"],
    )
    bars(a, vals, [AMBER, DIM, DIM, TEAL, COBALT], 54400, fmt)
    a.set_xlim(-500, 54400)
    a.set_xticks([0, 20000, 40000], ["0", "20k", "40k"])
    save(f, "gains", pdf)


def joint(pdf):
    f = sheet(
        "03     /     JOINT A AND B REPLAY",
        "Once B runs, adding compact A contributes 2,818 more loads",
        "All eight later windows. B targets only the two learned links. Each bar compares with the same original preset, including any displaced traffic.",
        "B adds 42,524 over compact A. A adds 2,818 over B. Both statements use the same joint run. Removing A still leaves the existing producer and fill paths.",
    )
    keys = ["off", "compact", "tree", "mlp_release", "mlp_hold"]
    full = {(r["policy"], r["case"]): float(r["all_net"]) for r in rows("joint_summary")}
    traffic = {
        r["policy"]: sum(int(r[k]) for k in ("roots", "children", "issued_c", "issued_pf"))
        for r in rows("joint_summary")
        if r["case"] == "s0_3" and r["policy"] in ["off", "compact"]
    }
    delta = traffic["compact"] - traffic["off"]
    a = pane(
        f,
        0.165,
        0.454,
        "Total gain over the old preset",
        "Net whole loads (thousands)",
        ["No C proposal", "Count rule", "Tree", "MLP, early release", "MLP, hold FIFO"],
    )
    for key, off, c in [("base", -0.14, DIM), ("s0_3", 0.14, TEAL)]:
        vals = np.array([full[n, key] / 1000 for n in keys])
        a.barh(np.arange(len(vals)) + off, vals, height=0.245, color=c)
        for j, value in enumerate(vals):
            a.text(
                value + 1.1 if value > 0 else 1,
                j + off,
                fmt(value * 1000),
                va="center",
                size=10.5,
                color=c,
                weight="bold",
            )
    a.axvline(0, color=INK, lw=0.65)
    a.set_xlim(-25, 99)
    a = f.add_axes([0.66, 0.217, 0.302, 0.46])
    a.set_axis_off()
    for i, (c, title, note) in enumerate(
        [
            (
                DIM,
                "Existing paths",
                "The gray bars keep the original P/F\nrules and vary A at commit.",
            ),
            (
                TEAL,
                "With early roots",
                "The teal bars add the same B plan.\nBoth legs share the issuer.",
            ),
            (
                COBALT,
                "Cost of adding A",
                f"In BFS and CC, compact A adds\n{delta:,} total handoffs after replacing\nsome of the other requests.",
            ),
        ]
    ):
        a.text(0.015, 0.97 - i * 0.35, title, color=c, weight="bold", size=14)
        a.text(0.015, 0.91 - i * 0.35, note, color=INK, va="top", linespacing=1.4, size=12)
    save(f, "joint", pdf)


if __name__ == "__main__":
    with PdfPages(OUT / "Pointer-Paths.pdf") as pdf:
        for draw in [setup, gains, joint]:
            draw(pdf)
