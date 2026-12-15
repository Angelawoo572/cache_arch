"""Plot checked tables without any private traces."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, bars, pane, sheet
from distance_report import OUT, data
from matplotlib.backends.backend_pdf import PdfPages

R = {r["method"]: r for r in data("summary") if r["service"] == "-1" and r["scope"] == "all"}


def v(name, key="net"):
    return float(R[name][key])


def label(x):
    return f"{x:,.0f}"


def finish(f, name, pdf):
    f.canvas.draw()
    for text in f.texts:
        box = text.get_window_extent(f.canvas.get_renderer())
        assert box.x0 >= 0 and box.x1 < f.bbox.xmax, text.get_text()
    pdf.savefig(f)
    f.savefig(OUT / (name + ".png"), dpi=140)
    plt.close(f)


def grid(f, x, w, columns, labels, rows, colors):
    a = f.add_axes([x, 0.196, w, 0.535])
    a.set_axis_off()
    a.set_xlim(0, 1)
    a.set_ylim(len(labels) + 0.5, -0.8)
    margin = 0.31
    pos = np.linspace(margin + 0.025, 0.975, len(columns)) if len(columns) > 1 else [0.82]
    for xp, c in zip(pos, columns):
        a.text(xp, -0.27, c, ha="right", size=11, weight="bold", color=DIM)
    for i, (name, row) in enumerate(zip(labels, rows)):
        y = i + 0.65
        a.axhline(y - 0.56, color=GRID, lw=1)
        a.text(0.005, y, name, size=11, weight="bold", va="center")
        for j, (xp, t) in enumerate(zip(pos, row)):
            a.text(xp, y, t, ha="right", va="center", size=11.4, weight="bold", color=colors[i][j])


def result(pdf):
    f = sheet(
        "01     /     DISTANCE FEEDBACK",
        "The count rule clears all three thresholds",
        "Net gain over the old preset on 7.04 million gaps. A tie with the global list counts as a win in a window.",
        "The test requires 30,000 extra whole loads, at most 1.5 million proposals and six wins. Neural bars show five-fit means.",
    )
    methods = ["global", "original", "global_tree", "mlp", "tree", "rule"]
    labels = [
        "Global list",
        "Old neural ranker",
        "List + confidence",
        "Distance MLP",
        "Distance tree",
        "Count rule",
    ]
    colors = [DIM, DIM, DIM, COBALT, INK, TEAL]
    a = pane(f, 0.16, 0.316, "Later gains", "Whole loads, net", labels)
    bars(a, [v(n) for n in methods], colors, 47000, label)
    a.texts[2].set_x(31000)
    a.axvline(30000, ls="--", color=AMBER, lw=1.3)
    a.set_xticks([0, 15000, 30000, 45000], ["0", "15k", "30k", "45k"])
    a = pane(f, 0.52, 0.325, "Cost to the commit path", "Proposals (millions)", [])
    a.set_ylim(len(labels) - 0.44, -0.56)
    bars(a, [v(n, "proposals") / 1e6 for n in methods], colors, 4.95, lambda x: f"{x:.2f}M")
    a.axvline(1.5, ls="--", color=AMBER, lw=1.3)
    a.set_xticks([0, 1.5, 3, 4.5])
    for j, n in enumerate(methods):
        a.text(
            5.85,
            j,
            str(int(v(n, "wins"))) + " / 8",
            weight="bold",
            ha="center",
            va="center",
            color=colors[j],
        )
    a.text(5.85, -0.95, "Wins", ha="center", weight="bold", size=14)
    finish(f, "results", pdf)


def timing(pdf):
    f = sheet(
        "02     /     SHARED ISSUER",
        "Delaying C also changes which P and F requests arrive in time",
        "Original eight-offset ranker, seed 811. The same gate, FIFO, Fast bandwidth and service deadlines apply to every replay.",
        "The deadline curve holds P and F fixed. The shared case gives the gate priority. Lane counts describe the bandwidth available to A.",
    )
    a = f.add_axes([0.086, 0.23, 0.405, 0.45])
    a.set_title("What changes when C takes longer?", loc="left", size=14, weight="bold", pad=18)
    for k, c, t in [
        ("deadline", COBALT, "Only check C deadlines"),
        ("fifo", TEAL, "Rebook through FIFO"),
    ]:
        x = np.arange(17)
        y = [v(f"{k}_{j}") / 1000 for j in x]
        a.plot(x, y, "o-", lw=2.5, color=c, label=t, ms=4.5)
    a.set_xlim(-0.3, 16.3)
    a.set_ylim(-4, 28)
    a.axhline(0, color=INK, lw=0.9)
    a.set_ylabel("Net whole loads (thousands)")
    a.set_xlabel("Added cycles at C")
    a.grid(axis="y", color=GRID)
    a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.1), fontsize=11)
    a.scatter([6], [v("fifo_6") / 1000], color=TEAL, s=62)
    a.text(6.15, 20.6, label(v("fifo_6")), weight="bold", color=TEAL)
    grid(
        f,
        0.54,
        0.42,
        ["8 lanes", "16 lanes", "32 lanes"],
        ["Overlap", "Serial", "Shared"],
        [
            [label(v(k + "_" + n)) for n in ["8", "16", "32"]]
            for k in ["parallel", "serial", "shared"]
        ],
        [
            [TEAL if v(k + "_" + n) > 0 else AMBER for n in ["8", "16", "32"]]
            for k in ["parallel", "serial", "shared"]
        ],
    )
    finish(f, "timing", pdf)


def pcs(pdf):
    f = sheet(
        "03     /     WHERE THE GAINS COME FROM",
        "Two load instructions account for 94.7% of the original gain",
        "The first two bars group dynamic loads by consumer PC. The right panel changes address selection at the same saved slots.",
        "Hindsight uses future deadlines. One line means one C address per commit. The union permits every address. All values are net whole loads.",
    )
    pcs = sorted(data("oracle_pc"), key=lambda r: -int(r["net"]))
    top = pcs[:2]
    a = pane(
        f,
        0.156,
        0.32,
        "Seed 811 by instruction",
        "Net whole loads",
        [r["program"].upper() + "  " + r["pc"] for r in top] + ["All others"],
    )
    bars(
        a,
        [int(r["net"]) for r in top] + [sum(int(r["net"]) for r in pcs[2:])],
        [TEAL, COBALT, DIM],
        26500,
        label,
    )
    a.set_xticks([0, 10000, 20000], ["0", "10k", "20k"])
    a = pane(
        f,
        0.643,
        0.312,
        "One issue slot versus many",
        "Net whole loads",
        ["8   ·   one line", "8   ·   union", "128   ·   one line", "128   ·   union"],
    )
    bars(
        a,
        [
            sum(int(r[k]) - (int(r["fixed"]) if k.startswith("union") else 0) for r in pcs)
            for k in ["greedy8_net", "union8", "greedy128_net", "union128"]
        ],
        [COBALT, DIM, TEAL, DIM],
        378000,
        label,
    )
    a.set_xticks([0, 100000, 200000, 300000], ["0", "100k", "200k", "300k"])
    finish(f, "instructions", pdf)


def windows(pdf):
    f = sheet(
        "04     /     ROBUSTNESS",
        "The MLP loses three windows to the global list",
        "Left panel shows the change from the global list in each window. The right panel repeats training with one input group masked.",
        "Input removals keep the architecture and the calibration method. The service ablation gains mostly on PageRank. No ablation retunes the design.",
    )
    d = {
        (r["method"], r["window"]): float(r["delta"])
        for r in data("windows")
        if r["service"] == "-1"
    }
    ws = sorted(w for k, w in d if k == "mlp")
    methods = ["rule", "tree", "mlp"]
    rows = [[d[m, w] for m in methods] for w in ws]
    names = [w.split("_")[1].upper() + " " + w.split("_")[2].split("20")[0] for w in ws]
    grid(
        f,
        0.044,
        0.408,
        ["Rule", "Tree", "MLP"],
        names,
        [[f"{v:+,.0f}" for v in r] for r in rows],
        [[TEAL if v >= 0 else AMBER for v in r] for r in rows],
    )
    a = pane(
        f,
        0.616,
        0.34,
        "Which inputs matter?",
        "Net whole loads over the old preset",
        ["All inputs", "No histogram", "No reward", "No byte step", "No service"],
    )
    methods = ["mlp", "no_histogram", "no_reward", "no_byte", "no_service"]
    a.axvline(0, color=INK, lw=0.8)
    bars(a, [v(k) for k in methods], [COBALT, AMBER, DIM, DIM, TEAL], 51500, label)
    a.texts[1].set_x(1200)
    a.set_xlim(-4200, 51500)
    a.set_xticks([0, 20000, 40000], ["0", "20k", "40k"])
    finish(f, "inputs", pdf)


def models(pdf):
    f = sheet(
        "05     /     COMMON EIGHT-BIN BANK",
        "Deeper networks lose more loads while waiting for the issuer",
        "Same eight distance bins, 16 remembered commits and early budget sweep. Gains and losses use the whole system, including P and F.",
        "The TCN uses eight earlier snapshots. The CNN filters neighboring bins. A residual block adds a skip to the second dense layer. Error bars show ±1 seed SD.",
    )
    kinds = ["rule", "mlp", "deep", "residual", "cnn", "tcn"]
    rows = {
        r["model"]: r
        for r in data("matched_summary")
        if r["phase"] == "later" and r["selected"] == "1"
    }
    labels = ["Peak count", "MLP", "Deep MLP", "Residual MLP", "1D CNN", "Causal TCN"]
    a = pane(f, 0.137, 0.357, "Gained and lost loads", "Whole loads (thousands)", labels)
    y = np.arange(6)
    for sign, key, c in [(1, "gained", TEAL), (-1, "lost", AMBER)]:
        a.barh(y, [sign * float(rows[k][key]) / 1000 for k in kinds], height=0.46, color=c)
    a.axvline(0, color=INK, lw=0.7)
    a.set_xlim(-39, 43)
    a = pane(
        f,
        0.572,
        0.377,
        "Net gain after shared computation",
        "Whole loads (thousands)",
        [rows[k]["latency"] + " cyc" for k in kinds],
    )
    a.axvline(0, color=INK, lw=0.7)
    for i, k in enumerate(kinds):
        n = float(rows[k]["net"])
        sd = float(rows[k]["net_sd"] or 0)
        a.errorbar(
            n / 1000, i, xerr=sd / 1000, fmt="o", color=COBALT if i else TEAL, capsize=4, lw=2
        )
        a.text((n + sd) / 1000 + 1.8, i, label(n), va="center", weight="bold", fontsize=11)
    a.set_xlim(-10, 51)
    finish(f, "networks", pdf)


if __name__ == "__main__":
    with PdfPages(OUT / "Distance-Feedback.pdf") as pdf:
        for draw in (result, timing, pcs, windows, models):
            draw(pdf)
