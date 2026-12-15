"""Render the fixed-work results using only checked-in CSV files."""

import csv
from pathlib import Path

import numpy as np
from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, plt, sheet
from matplotlib.colors import to_rgb

OUT = Path(__file__).resolve().parents[1] / "measurement/online"


def table(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def label(w):
    _, app, graph = w.split("__")[0].split("_")
    return app.upper() + "  " + graph.removesuffix("20").capitalize()


def shade(v):
    # Color is deliberately nonlinear so small changes remain visible.
    c = to_rgb(TEAL if v >= 0 else AMBER)
    a = min(1, (abs(v) / 40) ** 0.56)
    return [1 - a * (1 - x) for x in c], "white" if a > 0.70 else INK


def save(f, name):
    f.texts[0].set_text("GEM5    /    ONLINE INFERENCE")
    f.savefig(OUT / (name + ".png"), dpi=145)
    plt.close(f)


def heat(rows):
    f = sheet(
        "01   /   IPC",
        "How much does each path add to Stride and SPP?",
        "IPC change in percent    /    Every column includes Stride + SPP    /    Teal is faster, orange is slower    /    Color saturates at ±40%",
        "Each run restores the same workload checkpoint, warms for 250k instructions and measures 1M. The last row averages per-seed geometric means. Controls run once.",
    )
    a = f.add_axes([0.166, 0.155, 0.79, 0.535])
    a.axis("off")
    columns = [
        ("a_only", "A only"),
        ("b_only", "B only"),
        ("neural", "MLP + B"),
        ("conv", "CNN + B"),
        ("counts", "Counts + B"),
        ("tcn", "TCN + B"),
        ("step", "One link"),
        ("conventional", "Full D32"),
    ]
    groups = sorted({w for w, k in rows if w.startswith("gap_")}) + ["all"]
    a.set_ylim(len(groups) + 0.05, -0.62)
    a.set_xlim(0, len(columns))
    for i, w in enumerate(groups):
        y = i + (0.09 if w == "all" else 0)
        a.text(
            -0.11,
            y + 0.44,
            "Geomean" if w == "all" else label(w),
            ha="right",
            va="center",
            weight="bold" if i == len(groups) - 1 else "normal",
            size=12,
        )
        for j, (k, t) in enumerate(columns):
            if i == 0:
                a.text(j + 0.5, -0.34, t, ha="center", weight="bold", size=11.5)
            v = float(rows[w, k]["ipc_vs_fast"])
            c, fg = shade(v)
            a.add_patch(plt.Rectangle((j + 0.018, y), 0.965, 0.91, fc=c, ec=GRID, lw=0.45))
            a.text(
                j + 0.5,
                y + 0.45,
                f"{v:+.2f}",
                ha="center",
                va="center",
                weight="bold" if i == len(groups) - 1 else "normal",
                size=11.6,
                color=fg,
            )
    save(f, "ipc")


def probes(rows):
    f = sheet(
        "02   /   SHARED COMPUTE",
        "What does B lose when A also asks for a score?",
        "BFS and CC only   /   The middle row pays for A’s indicator queries but never allows A to generate an address.",
        "Query counts include both accepted and rejected scores. Removing A also changes execution timing. Bars summarize complete closed-loop runs.",
    )
    keys = [("b_only", "B only"), ("block_a", "B + blocked A"), ("neural", "B + active A")]
    colors = [TEAL, AMBER, COBALT]
    panels = [
        (0.151, "B queries scored", "Thousands of queries", "learned_b_evaluated", 1000),
        (0.443, "Child requests sent", "Thousands of L2 requests", "learned_children_sent", 1000),
        (0.735, "IPC change", "Percent vs. Stride + SPP", "ipc_vs_fast", 1),
    ]
    for i, (x, title, units, field, scale) in enumerate(panels):
        a = f.add_axes([x, 0.234, 0.214, 0.441])
        a.set_title(title, loc="left", weight="bold", pad=17)
        values = [float(rows["pointers", k][field]) / scale for k, _ in keys]
        top = max(values) * 1.37
        a.set_xlim(0, top)
        a.set_ylim(2.48, -0.48)
        a.set_yticks(range(3), [t if not i else "" for _, t in keys])
        a.barh(range(3), values, color=colors, height=0.47)
        a.set_xlabel(units, labelpad=11)
        a.grid(axis="x", color=GRID, lw=0.75)
        a.set_axisbelow(True)
        a.tick_params(length=0, pad=8)
        for j, v in enumerate(values):
            a.text(
                v + top * 0.026,
                j,
                f"{v:.1f}" if i != 2 else f"{v:+.2f}%",
                va="center",
                size=11,
                weight="bold",
                color=colors[j],
            )
    save(f, "pressure")


def ablation():
    pairs = [
        ("delta", "Restore Delta"),
        ("open_b", "Always admit B"),
        ("shared", "Old B cutoff"),
        ("tcn", "TCN for A"),
        ("counts", "Count rule for A"),
        ("conv", "Spatial CNN for A"),
    ]
    rows = {(r["scope"], r["b"]): r for r in table("differences") if r["a"] == "neural"}
    f = sheet(
        "03   /   ABLATIONS",
        "Which change matters after accounting for timing?",
        "Paired IPC differences in percent   /   Positive favors the MLP + vote design   /   Whiskers show one sample SD across five seeds",
        "Each pair uses the same seed and checkpoints. Spread across initializations says little about a new application. The comparison includes traffic and contention.",
    )
    for i, (g, t) in enumerate(
        [("all", "All eight windows"), ("no_pr", "Six windows without PageRank")]
    ):
        a = f.add_axes([0.161 + i * 0.422, 0.232, 0.344, 0.455])
        a.set_title(t, loc="left", size=14, weight="bold", pad=17)
        a.set_ylim(5.45, -0.5)
        a.set_yticks(range(len(pairs)), [name if not i else "" for _, name in pairs])
        a.set_xlabel("IPC change (%)", labelpad=10)
        a.tick_params(length=0, pad=9)
        a.grid(axis="x", color=GRID, lw=0.75)
        a.set_axisbelow(True)
        a.axvline(0, color=DIM, lw=1.1)
        a.axhline(2.5, color=GRID)
        vals = np.array([[float(rows[g, k][key]) for key in ("ipc_pct", "sd")] for k, _ in pairs])
        lo = min(-0.1, min(vals[:, 0] - vals[:, 1]))
        hi = max(0.1, max(vals[:, 0] + vals[:, 1]))
        span = hi - lo
        a.set_xlim(lo - 0.06 * span, hi + 0.31 * span)
        for j, (v, s) in enumerate(vals):
            c = TEAL if v > 0 else AMBER
            a.errorbar(v, j, xerr=s, c=c, fmt="o", ms=8, capsize=4, lw=2)
            a.text(hi + 0.07 * span, j, f"{v:+.3f}", va="center", size=11.8, color=c, weight="bold")
    save(f, "ablation")


if __name__ == "__main__":
    data = {(r["scope"], r["arm"]): r for r in table("means")}
    heat(data)
    probes(data)
    ablation()
