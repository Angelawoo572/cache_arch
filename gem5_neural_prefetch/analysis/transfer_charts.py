"""Plot measured IPC, path contributions and packet outcomes from verified tables."""

import argparse
import csv
from collections import defaultdict
from functools import cache
from pathlib import Path
from statistics import mean

import numpy as np
from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, plt, sheet
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[1] / "measurement/brain/transfer"
NAMES = {
    "list": "Shuffled list",
    "tree": "Search tree",
    "hash": "Hash chains",
    "csr": "CSR gather",
    "stride": "Fixed stride",
    "spmv": "SpMV",
    "stencil": "Jacobi stencil",
}
TINT = "#F0F5F8"
PLACEMENT = ("Fast", "A", "B", "A+B", "Mixed")


@cache
def table(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def label(window):
    w = window.split("__")[0].split("_")
    if w[0] == "micro":
        return NAMES[w[1]]
    return ("PageRank" if w[1] == "pr" else w[1].upper()) + " " + w[2][:-2].capitalize()


def row(f, x, y, s, color=INK, bold=False, align="left", size=11):
    f.text(
        x, y, s, ha=align, va="center", color=color, weight="bold" if bold else "normal", size=size
    )


def box(f, x, y, w, h, c):
    f.add_artist(
        Rectangle((x, y), w, h, facecolor=c, edgecolor="none", transform=f.transFigure, zorder=0)
    )


def save(f, stem, pdf):
    f.texts[0].set_text("GEM5    /    INTACT EXECUTION WINDOWS")
    f.canvas.draw()
    for t in f.texts:
        bbox = t.get_window_extent(f.canvas.get_renderer())
        assert bbox.x0 >= 0 and bbox.x1 < f.bbox.xmax, t.get_text()
    f.savefig(OUT / (stem + ".png"), dpi=144)
    if pdf:
        pdf.savefig(f)
    plt.close(f)


def cell(f, x, y, v, *, lower_better=False):
    if v == "":
        row(f, x, y, "–", DIM, align="center")
        return
    v = float(v)
    c = TEAL if (v < 0 if lower_better else v > 0) else AMBER
    intensity = min(1, np.log1p(abs(v)) / np.log1p(65))
    box(f, x - 0.045, y - 0.016, 0.09, 0.032, 1 - (1 - np.asarray(to_rgb(c))) * 0.31 * intensity)
    row(
        f,
        x,
        y,
        f"{v:+.2f}" if abs(v) >= 0.005 else f"{v:+.2g}" if v else "0",
        c if abs(v) >= 0.005 else DIM,
        abs(v) >= 0.5,
        "center",
        10.6,
    )


def performance(pdf, regular=False):
    # Keep the reference and both deterministic controls on the same input.
    # Only the full system has multiple neural fits.
    batches = defaultdict(lambda: defaultdict(list))
    key = "rounds" if regular else "window"
    for r in table("regular_results" if regular else "windows_by_seed"):
        if r["arm"] in ("fast", "conventional", "root_broad"):
            batches[r[key]][r["arm"]].append(r)

    labels, ratios, gains = [], [], []
    inputs = sorted(batches, key=int) if regular else batches
    for w in inputs:
        group = batches[w]
        (fast,) = group["fast"]
        (d32,) = group["conventional"]
        fitted = group["root_broad"]
        assert len(fitted) == len({r["seed"] for r in fitted}) == 5
        (base,) = {float(r["no_prefetch_ipc"]) for r in [fast, d32, *fitted]}
        f, d = float(fast["ipc"]), float(d32["ipc"])
        m = mean(float(r["ipc"]) for r in fitted)
        labels.append(w if regular else label(w))
        ratios.append([1, f / base, d / base, m / base])
        gains.append(
            [
                100 * (f / base - 1),
                100 * (d / base - 1),
                100 * (m / base - 1),
                100 * (m / f - 1),
                min(float(r["vs_fast"]) for r in fitted) if regular else 100 * (m / d - 1),
            ]
        )

    if regular:
        fig = sheet(
            "REGULAR STREAMS",
            "Does Fast help, and does ML preserve the gain?",
            "Each load reads one new cache line. More checksum rounds add work between loads. Each rate has its own no-prefetch reference.",
            "Each window measures 2M instructions. ML includes Fast and both learned paths. We report the mean of five fits and the lowest gain vs Fast.",
        )
    else:
        fig = sheet(
            "PROGRAM COMPARISON",
            "Where does ML add speed beyond Fast and D32?",
            "Each row compares the same instructions. The full system keeps Fast active and runs the frozen Indicator, A and B.",
            "ML uses the mean IPC of five fits. The first three columns use NoPF. The last two compare ML directly with Fast and D32.",
        )

    bars = fig.add_axes([0.166, 0.18, 0.292, 0.51])
    positions = np.arange(len(labels))
    for j, (arm, color) in enumerate(
        (("NoPF", "#9AB1C2"), ("Fast", COBALT), ("D32", "#74538B"), ("ML", TEAL))
    ):
        bars.barh(
            positions + (j - 1.5) * 0.196,
            np.asarray(ratios)[:, j],
            color=color,
            height=0.174,
        )
        x = 0.166 + j * 0.076
        box(fig, x, 0.72, 0.011, 0.019, color)
        row(fig, x + 0.016, 0.729, arm, bold=True, size=10.5)
    bars.set_yticks(positions, labels)
    bars.set_ylim(len(labels) - 0.5, -0.5)
    bars.set_xlabel("IPC relative to NoPF (1.0)", size=11, labelpad=3)
    bars.tick_params(length=0, pad=6, labelsize=10.4)
    bars.set_axisbelow(True)
    bars.grid(axis="x", color=GRID, lw=0.8)
    bars.axvline(1, color=INK, lw=0.8, ls="--")
    row(fig, 0.043, 0.729, "Rounds / load" if regular else "Input", bold=True, size=10.5)
    columns = ["Fast", "D32", "ML", "ML vs Fast", "Worst vs Fast" if regular else "ML vs D32"]
    row(fig, 0.62, 0.758, "IPC change vs NoPF (%)", DIM, True, "center", 10.6)
    row(fig, 0.865, 0.758, "Incremental IPC change (%)", DIM, True, "center", 10.6)
    for j, title in enumerate(columns):
        x = (0.525, 0.62, 0.715, 0.815, 0.915)[j]
        row(fig, x, 0.719, title, bold=True, align="center", size=10.5)
        for i, values in enumerate(gains):
            cell(fig, x, 0.69 - 0.51 * (i + 0.5) / len(labels), values[j])
    save(fig, "regular" if regular else "performance", pdf)


def paths(pdf):
    rows = sorted(
        [r for r in table("routing") if r["design"] == "cnn"],
        key=lambda r: (PLACEMENT.index(r["group"]), -float(r["full"])),
    )
    f = sheet(
        "PATH CONTRIBUTIONS",
        "How much does each prediction path add?",
        "All paths include Fast. A predicts local addresses and B uses returned values. The last two columns compare both paths with one.",
        "Mean IPC change (%), five fits. Winner excludes D32. Ties favor Fast, then A, then B. Mixed means the winning path varied across fits.",
    )
    for x, s in [
        (0.045, "Input"),
        (0.215, "Winner"),
        (0.34, "A"),
        (0.44, "B"),
        (0.54, "Both"),
        (0.64, "D32"),
        (0.76, "Add A to B"),
        (0.86, "Add B to A"),
    ]:
        row(f, x, 0.697, s, bold=True, align="left" if x < 0.3 else "center", size=10.8)
    row(f, 0.49, 0.747, "Compared with Fast alone", DIM, True, "center")
    row(f, 0.81, 0.747, "Marginal IPC gain", DIM, True, "center")
    for j, r in enumerate(rows):
        y = 0.65 - 0.0358 * j
        row(f, 0.045, y, label(r["window"]), bold=True, size=10.6)
        row(f, 0.215, y, r["group"], DIM if r["group"] == "Mixed" else COBALT, True, size=10.5)
        for x, k in zip(
            (0.34, 0.44, 0.54, 0.64, 0.76, 0.86),
            ("local", "linked", "full", "d32", "a_on_b", "b_on_a"),
        ):
            cell(f, x, y, r[k])
    save(f, "paths_cnn", pdf)


def links(pdf=None):
    f = sheet(
        "ADDRESS SOURCE",
        "A correct address can still arrive too late",
        "Follow a recent loaded value to the miss address. Then test two different ways a prefetch could get a head start.",
        "These are retrospective matches on original L2 misses. A repeated stride offers a possible earlier trigger. Neither column predicts the online IPC gain.",
    )
    for x, text in [
        (0.043, "Input"),
        (0.29, "Original misses"),
        (0.477, "Address explained"),
        (0.673, "Enough time"),
        (0.868, "Streaming source"),
    ]:
        row(f, x, 0.697, text, bold=True, align="left" if x < 0.1 else "center")
    for j, w in enumerate(NAMES):
        y = 0.638 - j * 0.057
        subset = {r["kind"]: r for r in table("links") if r["window"] == f"micro_{w}__o0"}
        n = int(subset["all"]["misses"])
        r = subset["matched"]
        row(f, 0.043, y, NAMES[w], bold=True)
        row(f, 0.29, y, f"{n:,}", align="center")
        for x, key, col in (
            (0.477, "misses", COBALT),
            (0.673, "miss_fits", TEAL),
            (0.868, "cross_regular_misses", AMBER),
        ):
            m = int(r[key])
            q = m / n if n else 0
            box(f, x - 0.083, y - 0.019, 0.166, 0.038, TINT)
            box(f, x - 0.083, y - 0.019, 0.166 * q, 0.038, 1 - (1 - np.asarray(to_rgb(col))) * 0.25)
            row(f, x, y, f"{100 * q:.2f}%" if n else "–", bold=True, align="center")
    row(f, 0.043, 0.216, "Enough time", TEAL, True)
    row(
        f,
        0.186,
        0.216,
        "The target issues more than one observed service interval after the source value returns.",
        DIM,
    )
    row(f, 0.043, 0.166, "Streaming source", AMBER, True)
    row(
        f,
        0.186,
        0.166,
        "A different PC supplied the value and made two equal nonzero steps. The two tests can overlap.",
        DIM,
    )
    save(f, "links", pdf)


def quality(pdf):
    f = sheet(
        "COST AND QUALITY",
        "How much traffic and compute does ML use?",
        "IPC and DRAM changes compare with Fast (%). Packet rates include all paths. Net loads count additional timely outcomes after losses.",
        "Coverage uses original NoPF L2 misses. Timeliness counts first uses divided by first uses plus late merges. A dash marks an empty denominator.",
    )
    fields = [
        ("vs_fast", "IPC ∆"),
        ("dram_fast", "DRAM ∆"),
        ("accuracy", "Accuracy"),
        ("coverage", "Coverage"),
        ("timeliness", "Timeliness"),
        ("net", "Net loads"),
        ("macs_per_load", "MAC/load"),
    ]
    for j, (k, desc) in enumerate(fields):
        x = 0.28 + j * 0.104
        row(f, x, 0.718, desc, bold=True, align="center", size=10.8)
        subset = [r for r in table("windows") if r["arm"] == "root_broad"]
        for i, r in enumerate(subset):
            y = 0.666 - i * 0.036
            if not j:
                row(f, 0.043, y, label(r["window"]), bold=True, size=10.5)
            v = r[k]
            if j < 2:
                cell(f, x, y, v, lower_better=k == "dram_fast")
            else:
                text = (
                    "–"
                    if not v
                    else f"{float(v):+,.0f}"
                    if k == "net"
                    else f"{float(v):.2f}" + ("%" if j < 5 else "")
                )
                row(f, x, y, text, DIM if not v else INK, False, "center", 10.5)
    row(f, 0.043, 0.718, "Input", bold=True)
    save(f, "quality", pdf)


def key_choices(pdf):
    counts = [r for r in table("key_counts") if r["consumer"] == "all"]
    assert len(counts) == len(NAMES)
    target = max(counts, key=lambda r: int(r["distinct_pc"]))
    name = label(target["window"])
    choices = defaultdict(dict)
    for r in table("key_choices"):
        if (
            r["window"] == target["window"]
            and r["scope"] == "distinct_pc"
            and r["consumer"] == "all"
        ):
            choices[int(r["seed"])][r["label"]] = r
    seeds = sorted(choices)
    assert len(seeds) == 5
    for pair in choices.values():
        assert pair["exact"]["answered"] == pair["exact_miss"]["answered"]
    fig = sheet(
        "PRODUCER SELECTION",
        "When do two producers compete for the same load?",
        "Each query uses recent retired values from NoPF. A key represents one candidate producer and address transform.",
        "B can abstain. Both rates use answered queries. The second also requires a later L2 miss. These checks measure address agreement only.",
    )
    row(fig, 0.043, 0.724, "Which inputs offer a choice?", bold=True, size=12.1)
    columns = [
        (0.271, "Offers", "offers"),
        (0.365, "2+ keys", "multi"),
        (0.464, "2+ PCs", "distinct_pc"),
    ]
    for x, head, key in columns:
        row(fig, x, 0.657, head, DIM, True, "right", 10.5)
    for i, r in enumerate(sorted(counts, key=lambda r: -int(r["multi"]))):
        y = 0.594 - 0.060 * i
        if i % 2 == 0:
            box(fig, 0.037, y - 0.024, 0.435, 0.048, TINT)
        row(fig, 0.043, y, label(r["window"]), bold=r == target, size=10.8)
        for x, head, key in columns:
            row(
                fig,
                x,
                y,
                f"{int(r[key]):,}",
                TEAL if key == "distinct_pc" and int(r[key]) else INK,
                False,
                "right",
                10.6,
            )
    row(fig, 0.52, 0.724, f"{name}   /   neural match rate by training seed", bold=True, size=12.1)
    row(
        fig,
        0.52,
        0.657,
        f"{int(target['distinct_pc']):,} offers with 2+ producer PCs. Parentheses show answers.",
        DIM,
        size=10.7,
    )
    ax = fig.add_axes([0.626, 0.254, 0.312, 0.349])
    y = np.arange(len(seeds))
    for key, offset, color, title in (
        ("exact", -0.17, COBALT, "Exact address"),
        ("exact_miss", 0.17, TEAL, "Exact address + L2 miss"),
    ):
        values = [choices[s][key]["attention_pct"] for s in seeds]
        ax.barh(y + offset, [float(v or 0) for v in values], 0.31, color=color, label=title)
        for i, value in enumerate(values):
            pct = float(value or 0)
            inside = pct > 50
            ax.text(
                pct - 2 if inside else pct + 2,
                i + offset,
                f"{pct:.2f}%" if value else "–",
                ha="right" if inside else "left",
                va="center",
                color="white" if inside else color,
                size=8.8,
                weight="bold",
            )
    ax.set_yticks(y, [f"{s}  ({int(choices[s]['exact']['answered']):,})" for s in seeds])
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.tick_params(axis="both", length=0, labelcolor=DIM, pad=6, labelsize=10)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.49, -0.17), ncol=2, frameon=False, fontsize=9.6)
    row(
        fig,
        0.043,
        0.154,
        "Multiple keys may come from one instruction at different times.",
        DIM,
        size=10,
    )
    save(fig, "keys", pdf)


if __name__ == "__main__":
    figures = {
        "regular": ("regular_results", lambda pdf: performance(pdf, regular=True)),
        "performance": ("windows_by_seed", performance),
        "paths": ("routing", paths),
        "quality": ("windows", quality),
        "links": ("links", links),
        "keys": ("key_choices", key_choices),
    }
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=figures, help="Render one PNG without updating the PDF.")
    args = p.parse_args()
    if args.only:
        figures[args.only][1](None)
    else:
        ready = [draw for name, draw in figures.values() if (OUT / (name + ".csv")).exists()]
        if not ready:
            p.error("No measured results available.")
        with PdfPages(OUT / "Whole-Windows.pdf", metadata={"CreationDate": None}) as pdf:
            for draw in ready:
                draw(pdf)
