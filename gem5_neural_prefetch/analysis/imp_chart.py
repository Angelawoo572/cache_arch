"""Render the verified Fast + IMP comparisons from the exported tables alone."""

import csv
from pathlib import Path

import numpy as np
from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, plt, sheet
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
from transfer_charts import box, cell, label, row

OUT = Path(__file__).resolve().parents[1] / "measurement/brain/imp"


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def save(fig, stem, pdf):
    fig.texts[0].set_text("GEM5    /    INDIRECT PREFETCHING")
    fig.canvas.draw()
    for text in fig.texts:
        bounds = text.get_window_extent(fig.canvas.get_renderer())
        assert bounds.x0 >= 0 and bounds.x1 < fig.bbox.xmax, text.get_text()
    fig.savefig(OUT / (stem + ".png"), dpi=144)
    pdf.savefig(fig)
    plt.close(fig)


def panel(fig, ws, x, width):
    axis = fig.add_axes([x, 0.161, width, 0.493])
    axis.set_yticks(range(len(ws)), [label(w) for w in ws])
    axis.set_ylim(len(ws) - 0.5, -0.5)
    axis.grid(axis="x", color=GRID, lw=0.8)
    axis.tick_params(length=0, pad=7, labelsize=10.4)
    axis.set_axisbelow(True)
    split = sum(w.startswith("gap_") for w in ws)
    axis.axhline(split - 0.5, color=DIM, lw=0.9)
    return axis


def plot_ipc(db, ws, imp, pdf):
    limit = int(imp.removeprefix("imp"))
    fig = sheet(
        f"MAXIMUM LEAD    /    {limit} INDEX ELEMENTS",
        "How much does each path add to Fast?",
        "Fast runs Stride and SPP. B adds the producer path and its gate. Full ML adds both B and the local A path.",
        "One Fast and one IMP run per window. Neural values average five fits. The line separates the eight graph windows from seven transfer tests.",
    )
    series = [
        (imp, "Fast + IMP", AMBER),
        ("b_only", "Fast + B", COBALT),
        ("root_broad", "Full ML", TEAL),
    ]
    axis = panel(fig, ws, 0.146, 0.321)
    axis.axvline(0, color=DIM, lw=1)
    axis.xaxis.set_major_locator(MaxNLocator(6))
    for i, (arm, name, color) in enumerate(series):
        vals = [float(db[w, arm]["vs_fast"]) for w in ws]
        axis.barh(
            np.arange(len(ws)) + (i - 1) * 0.243, vals, height=0.215, color=color, label=name
        )
    axis.margins(x=0.04)
    axis.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.004),
        frameon=False,
        ncol=3,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=1.1,
        fontsize=10.5,
    )
    row(fig, 0.045, 0.741, "IPC change relative to Fast  (%)", INK, True, size=13)
    row(fig, 0.501, 0.741, "Change relative to Fast + IMP", INK, True, size=13)
    x = np.linspace(0.545, 0.915, 5)
    headers = ("B IPC", "Full IPC", "Full DRAM", "Full coverage", "Full stalls")
    units = ("%", "%", "% per inst.", "points", "M cycles")
    for at, title, unit in zip(x, headers, units, strict=True):
        row(fig, at, 0.706, title, INK, True, "center", 10.5)
        row(fig, at, 0.675, unit, DIM, False, "center", 9.5)
    for i, w in enumerate(ws):
        base, b, ml = [db[w, arm] for arm, _, _ in series]
        y = 0.654 - (i + 0.5) * 0.493 / len(ws)
        values = [
            b["vs_" + imp],
            ml["vs_" + imp],
            ml["dram_" + imp],
            float(ml["coverage"]) - float(base["coverage"]) if ml["coverage"] != "" else "",
            float(ml["pending_vs_" + imp]) / 1e6,
        ]
        for j, (at, v) in enumerate(zip(x, values, strict=True)):
            cell(fig, at, y, v, lower_better=j in (2, 4))
    row(
        fig,
        0.50,
        0.13,
        "Stalls count cycles awaiting data at the ROB head. Green favors ML.",
        DIM,
        size=10,
    )
    save(fig, "ipc_" + imp, pdf)


def plot_quality(db, ws, imp, pdf):
    limit = int(imp.removeprefix("imp"))
    fig = sheet(
        f"MAXIMUM LEAD    /    {limit} INDEX ELEMENTS",
        "Packet quality and timely coverage",
        "Each column includes Fast traffic. Percentages use the same measured instruction stream in each row.",
        "Accuracy and timeliness use packet outcomes. Coverage counts timely loads among original NoPF L2 misses. A dash indicates no denominator.",
    )
    columns = [
        ("accuracy", "Accuracy  (%)"),
        ("timeliness", "Timeliness  (%)"),
        ("coverage", "Timely coverage  (%)"),
    ]
    arms = (
        ("fast", "Fast", DIM),
        (imp, "+ IMP", AMBER),
        ("b_only", "+ B", COBALT),
        ("root_broad", "Full", TEAL),
    )
    for j, (_, title) in enumerate(columns):
        x = 0.19 + 0.263 * j
        row(fig, x + 0.096, 0.741, title, INK, True, "center", 12.7)
        for h, (_, heading, c) in enumerate(arms):
            row(fig, x + h * 0.064, 0.693, heading, c, True, "center", 10.8)
    split = sum(w.startswith("gap_") for w in ws)
    for i, w in enumerate(ws):
        y = 0.653 - 0.034 * i - (0.012 if i >= split else 0)
        if i % 2 == 0:
            box(fig, 0.04, y - 0.016, 0.919, 0.032, "#F1F5F8")
        row(fig, 0.047, y, label(w), INK, True, size=10.6)
        for j, (metric, _) in enumerate(columns):
            for h, (arm, _, c) in enumerate(arms):
                v = db[w, arm][metric]
                text = f"{float(v):.2f}" if v != "" else "–"
                row(fig, 0.19 + j * 0.263 + h * 0.064, y, text, c, h == 3, "center", 10.6)
    save(fig, "quality_" + imp, pdf)


def main():
    records = read("windows")
    db = {(r["window"], r["arm"]): r for r in records}
    assert len(records) == len(db)
    ws = list(dict.fromkeys(r["window"] for r in records))
    imps = list(dict.fromkeys(r["arm"] for r in records if r["arm"].startswith("imp")))
    assert "imp16" in imps
    with PdfPages(OUT / "IMP.pdf") as pdf:
        for imp in imps:
            plot_ipc(db, ws, imp, pdf)
            plot_quality(db, ws, imp, pdf)


if __name__ == "__main__":
    main()
