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
        "How much does each path add to Fast with 8 IMP training slots?",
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


def plot_fifos(db, wide, ws, imp, pdf):
    """Show how much of the IPC difference survives a deeper training FIFO."""
    summary = {r["window"]: r for r in read("buffer")}
    base_graph = next(r for r in read("suites")
                      if r["suite"] == "graph" and r["arm"] == "root_broad")
    a = float(base_graph["vs_" + imp])
    b = float(summary["graph"]["ml_vs_wide"])
    c = float(summary["non_graph"]["ml_vs_wide"])
    fig = sheet(
        "SHARED L2 ISSUER    /    MAXIMUM IMP LEAD OF 16",
        "What changes when IMP can retain more training updates?",
        f"On graphs, full ML gains {a:.2f}% IPC over Fast + IMP with 8 training slots and {b:.2f}% with 96. "
        f"On seven transfer tests it gains {c:.2f}% with 96.",
        "Only the IMP training FIFO changes. Both paths have eight output slots. The graph and transfer summaries use geometric means within each fit.",
    )
    axis = panel(fig, ws, 0.146, 0.32)
    axis.axvline(0, color=DIM, lw=1)
    axis.xaxis.set_major_locator(MaxNLocator(6))
    for i, (source, arm, name, color) in enumerate((
        (db, imp, "+ IMP (8)", AMBER),
        (wide, imp, "+ IMP (96)", COBALT),
        (wide, "root_broad", "Full ML", TEAL),
    )):
        values = [float(source[w, arm]["vs_fast"]) for w in ws]
        axis.barh(np.arange(len(ws)) + (i - 1) * 0.243, values, height=0.215,
                  color=color, label=name)
    axis.margins(x=0.04)
    axis.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.004), frameon=False,
                ncol=3, handlelength=1.2, columnspacing=1.15, fontsize=10.5)
    row(fig, 0.045, 0.741, "IPC change relative to Fast  (%)", INK, True, size=13)
    row(fig, 0.50, 0.741, "Full ML relative to each IMP configuration", INK, True, size=13)
    x = np.linspace(0.545, 0.915, 5)
    labels = ("IPC vs 8", "IPC vs 96", "DRAM vs 96", "Coverage vs 96", "Stalls vs 96")
    units = ("%", "%", "% per inst.", "points", "M cycles")
    for at, title, unit in zip(x, labels, units, strict=True):
        row(fig, at, 0.706, title, INK, True, "center", 10.2)
        row(fig, at, 0.675, unit, DIM, False, "center", 9.5)
    for i, w in enumerate(ws):
        base = wide[w, imp]
        full = wide[w, "root_broad"]
        y = 0.654 - (i + 0.5) * 0.493 / len(ws)
        assert abs(float(summary[w]["ml_vs_wide"]) - float(full["vs_" + imp])) < 1e-8
        assert full["ipc"] == db[w, "root_broad"]["ipc"]
        values = (
            db[w, "root_broad"]["vs_" + imp], full["vs_" + imp],
            full["dram_" + imp], float(full["coverage"]) - float(base["coverage"]),
            float(full["pending_vs_" + imp]) / 1e6,
        )
        for j, (at, value) in enumerate(zip(x, values, strict=True)):
            cell(fig, at, y, value, lower_better=j in (2, 4))
    row(fig, 0.50, 0.13, "Stalls count cycles waiting for data at the ROB head. Green favors ML.",
        DIM, size=10)
    save(fig, "training_fifo", pdf)


def plot_quality(db, ws, imp, pdf, wide=False):
    limit = int(imp.removeprefix("imp"))
    fig = sheet(
        f"MAXIMUM LEAD    /    {limit} INDEX ELEMENTS",
        f"Packet quality and timely coverage with {96 if wide else 8} IMP training slots",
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
    save(fig, ("wide_quality_" if wide else "quality_") + imp, pdf)


def plot_stalls(wide, ws, imp, pdf):
    """Contrast per-window coverage and waiting, then expand BC's known loads."""
    model = "root_broad"
    graph = [w for w in ws if w.startswith("gap_")]
    graph.sort(key=lambda w: float(wide[w, model]["pending_vs_" + imp]))
    records = []
    for w in graph:
        r = wide[w, model]
        records.append((label(w), float(r["net_vs_" + imp]) / 1e3,
                        -float(r["pending_vs_" + imp]) / 1e6,
                        -float(r["cycles_vs_" + imp]) / 1e6, float(r["vs_" + imp])))
    # These sites are identified by the earlier same-index study.
    (bc,) = [w for w in graph if w.startswith("gap_bc_")]
    details = {r["pc"]: r for r in read("wide_sites")
               if r["window"] == bc and r["arm"] == model}
    for pc, desc in (("0x4043e1", "Index"), ("0x4043e9", "First use"),
                     ("0x4043ca", "Conditional")):
        r = details[pc]
        records.append((f"{desc}   {pc}", float(r["net"]) / 1e3,
                        float(r["fewer_pending"]) / 1e6, None, None))

    fig = sheet(
        "FULL ML    /    RELATIVE TO FAST + IMP WITH 96 TRAINING SLOTS",
        "More timely loads can coincide with a smaller reduction in stalls",
        "PageRank Urand gained the most timely loads. BC Kron saved the most CPU cycles. Its two consumers moved in opposite directions.",
        "Five fits per window. Stalls count zero-retirement cycles while a load at the ROB head awaits data. Elapsed cycles and IPC apply to whole windows.",
    )
    for x, title in [(0.044, "Graph window"), (0.225, "Net timely loads (K)"),
                     (0.52, "Fewer stall cycles (M)"), (0.794, "CPU cycles"), (0.914, "IPC")]:
        row(fig, x, 0.735, title, INK, True, size=12)
    row(fig, 0.794, 0.704, "saved (M)", DIM, size=10.4)
    row(fig, 0.915, 0.704, "change", DIM, size=10.4)
    box(fig, 0.041, 0.137, 0.918, 0.19, "#F1F5F8")
    row(fig, 0.048, 0.302, "BC Kron   /   three loads from the same window",
        INK, True, size=11.0)
    row(fig, 0.802, 0.218, "Whole-window metrics", DIM, size=10)
    row(fig, 0.802, 0.191, "appear above.", DIM, size=10)
    for j, (x, width) in enumerate(((0.225, 0.242), (0.52, 0.221)), start=1):
        values = [r[j] for r in records]
        left, right = min(0, min(values)), max(values)
        scale = width / (right - left)
        zero = x - left * scale
        for bottom, height in ((0.342, 0.346), (0.144, 0.131)):
            box(fig, zero - 0.00045, bottom, 0.0009, height, DIM)
        for i, v in enumerate(values):
            y = 0.665 - 0.043 * i if i < len(graph) else 0.254 - 0.044 * (i - len(graph))
            c = (COBALT if j == 1 else TEAL) if v > 0 else AMBER
            box(fig, min(zero, zero + v * scale), y - 0.009, abs(v) * scale, 0.018, c)
            if v < 0 or v * scale < width * 0.72:
                row(fig, max(zero, zero + v * scale) + 0.006, y, f"{v:+.2f}",
                    c, True, size=10.6)
            else:
                row(fig, zero - 0.006, y, f"{v:+.2f}", c, True, "right", 10.6)
            if j == 1:
                row(fig, 0.048, y, records[i][0], INK, i < len(graph), size=11.0)
                if i < len(graph):
                    row(fig, 0.846, y, f"{records[i][3]:+.2f}", INK, True, "right", 11)
                    row(fig, 0.957, y, f"{records[i][4]:+.2f}%", TEAL, True, "right", 11)
    save(fig, "stalls", pdf)


def main():
    records = read("windows")
    db = {(r["window"], r["arm"]): r for r in records}
    assert len(records) == len(db)
    ws = list(dict.fromkeys(r["window"] for r in records))
    imps = list(dict.fromkeys(r["arm"] for r in records if r["arm"].startswith("imp")))
    assert "imp16" in imps
    wide = {(r["window"], r["arm"]): r for r in read("wide_windows")}
    with PdfPages(OUT / "IMP.pdf") as pdf:
        plot_fifos(db, wide, ws, "imp16", pdf)
        plot_stalls(wide, ws, "imp16", pdf)
        plot_quality(wide, ws, "imp16", pdf, wide=True)
        for imp in imps:
            plot_ipc(db, ws, imp, pdf)
            plot_quality(db, ws, imp, pdf)


if __name__ == "__main__":
    main()
