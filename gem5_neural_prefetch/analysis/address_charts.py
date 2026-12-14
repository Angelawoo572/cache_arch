"""Draw the experiment from the checked-in tables. No trace files are needed."""

import json

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from address_report import OUT, avg, only, table, totals
from matplotlib.backends.backend_pdf import PdfPages

INK = "#122F46"
TEAL = "#03776C"
COBALT = "#235C9E"
AMBER = "#B85C18"
DIM = "#536B80"
GRID = "#DCE6EB"
LIGHT = "#E0F4EF"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "text.color": INK,
        "axes.labelcolor": DIM,
        "axes.titlecolor": INK,
        "xtick.color": DIM,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        **{"axes.spines." + k: False for k in ("top", "bottom", "left", "right")},
    }
)


def sheet(tag, title, subtitle, note):
    fig = plt.figure(figsize=(15.8, 8.6), facecolor="white")
    fig.text(0.043, 0.936, "GEM5   /   CONSUMER COMMIT", weight="bold", color=TEAL, size=11)
    fig.text(0.957, 0.936, tag, ha="right", weight="bold", color=DIM, size=11)
    fig.text(0.041, 0.854, title, size=24, weight="bold")
    fig.text(0.043, 0.801, subtitle, size=13, color=DIM)
    fig.add_artist(
        plt.Line2D([0.043, 0.957], [0.113, 0.113], transform=fig.transFigure, color=GRID)
    )
    fig.text(0.043, 0.055, note, size=11.3, color=DIM)
    return fig


def pane(f, x, width, title, units, labels):
    a = f.add_axes([x, 0.222, width, 0.465])
    a.set_title(title, loc="left", size=14, weight="bold", pad=18)
    a.set_xlabel(units, labelpad=10)
    a.set_yticks(np.arange(len(labels)), labels)
    a.set_ylim(len(labels) - 0.44, -0.56)
    a.tick_params(length=0, pad=7, labelsize=11)
    a.grid(axis="x", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    return a


def finish(f, name, pdf):
    for text in f.texts:
        box = text.get_window_extent(f.canvas.get_renderer())
        assert box.x0 > 0 and box.x1 < f.bbox.xmax, text.get_text()
    pdf.savefig(f)
    f.savefig(OUT / (name + ".png"), dpi=135)
    plt.close(f)


def bars(a, values, colors, limit, formats):
    a.barh(np.arange(len(values)), values, height=0.5, color=colors)
    for i, v in enumerate(values):
        a.text(
            v + limit * 0.018,
            i,
            formats(v),
            color=colors[i],
            va="center",
            weight="bold",
            fontsize=11.1,
        )
    a.set_xlim(0, limit)


def main_chart(pdf):
    f = sheet(
        "01     /     LATER WINDOWS",
        "How much does neural ranking add?",
        "Same indicator and same slots throughout. Gains and losses count whole loads relative to the original fixed address rules.",
        "Dots show individual neural fits. The filter can leave a slot empty. Reported proposals precede translation, cache checks and DRAM access.",
    )
    labels = [
        "Constant distance",
        "Online table",
        "Frequency order",
        "Neural ranking",
        "Frequency + filter",
        "Neural + filter",
    ]
    keys = ["constant", "table4", "frequency", "neural", "frequency_filtered", "neural_filtered"]
    rows = [
        only(table("summary"), scope="all", service=-1, mode="parallel", name=k)[0] for k in keys
    ]
    colors = [DIM, DIM, COBALT, TEAL, COBALT, TEAL]
    a = pane(
        f, 0.175, 0.334, "Extra gaps reached in time", "Net additional loads  •  thousands", labels
    )
    b = pane(
        f, 0.61, 0.344, "Addresses proposed by A", "Commit proposals  •  millions", [""] * len(keys)
    )
    bars(a, [float(r["net"]) / 1000 for r in rows], colors, 31, lambda v: f"{v:.1f}k")
    bars(b, [float(r["proposed"]) / 1e6 for r in rows], colors, 5.0, lambda v: f"{v:.2f}M")
    for i in [3, 5]:
        src = (
            only(table("windows"), name="neural", mode="parallel", service=-1)
            if i == 3
            else only(table("confidence_later"), name="neural", service=-1)
        )
        a.scatter(
            np.array(totals(src, "net")) / 1000,
            np.repeat(i + 0.30, 5),
            color=INK,
            edgecolors="white",
            s=40,
            zorder=4,
        )
    finish(f, "comparison", pdf)


def learning(pdf):
    f = sheet(
        "02     /     RETRAINING",
        "The training target changes the answer",
        "Each experiment retrains five fits. The target sweep relearns the eight candidate offsets. Each input removal keeps the other seven inputs.",
        "Early suffixes selected the reference model. Later numbers are diagnostics. A positive value on the right means removal hurt later coverage.",
    )
    keys = ["access", "gap", "nearest", "set", "all", "stall", "dual", "first"]
    labels = [
        "Next access",
        "Next gap",
        "Nearest timely",
        "Timely set",
        "Shared credit",
        "Stall weighted",
        "Two service models",
        "First opportunity",
    ]
    rows = only(table("ablation"), service=-1, split="later")

    def net(k):
        return avg(only(rows, variant=k), "net")

    a = pane(f, 0.174, 0.305, "Training target", "Net additional loads  •  thousands", labels)
    bars(
        a,
        [net(k) / 1000 for k in keys],
        [TEAL if k == "all" else COBALT for k in keys],
        32,
        lambda v: f"{v:.1f}",
    )
    fields = json.loads((OUT / "predictor.json").read_text())["model"]["names"]
    names = [
        "Current line step",
        "Prior line step",
        "Byte step",
        "Run length",
        "Mean interval",
        "Access age",
        "Current service",
        "Gap age",
    ]
    b = pane(f, 0.65, 0.291, "Input importance", "Change when removed  •  loads lost", names)
    b.axvline(0, color=INK, lw=1)
    for i, k in enumerate(fields):
        d = net("all") - net(k)
        color = AMBER if d > 0 else DIM
        b.barh(i, d, color=color, height=0.49)
        b.text(
            d + (55 if d > 0 else -55),
            i,
            f"{d:+,.0f}",
            va="center",
            ha="left" if d > 0 else "right",
            color=color,
            weight="bold",
            size=11,
        )
    b.set_xlim(-2550, 1020)
    finish(f, "learning", pdf)


def timing(pdf):
    f = sheet(
        "03     /     TIMING",
        "A single extra cycle can miss a reserved handoff",
        "The selected address path uses six cycles alongside the six-cycle indicator. It needs a separate 32-lane array for this schedule.",
        "No later slot is substituted. The translation stress test charges 30 extra cycles on every page crossing. It does not measure TLB misses.",
    )
    ready = only(table("windows"), service=-1)
    left = (
        [("neural", "parallel")]
        + [("delay" + str(d), "parallel") for d in [1, 2, 4, 8, 16]]
        + [("neural", "serial")]
    )
    a = pane(
        f,
        0.153,
        0.321,
        "Additional latency",
        "Net additional loads  •  thousands",
        [
            "Parallel",
            "+1 cycle",
            "+2 cycles",
            "+4 cycles",
            "+8 cycles",
            "+16 cycles",
            "After indicator",
        ],
    )
    bars(
        a,
        [avg(only(ready, name=k, mode=m), "net") / 1000 for k, m in left],
        [TEAL] + [COBALT] * 5 + [AMBER],
        29,
        lambda v: f"{v:.1f}k",
    )
    rows = only(table("budget"), service=-1)
    b = pane(
        f,
        0.666,
        0.278,
        "Array size and translation",
        "Net additional loads  •  thousands",
        ["8 lanes", "16 lanes", "32 lanes", "64 lanes", "32 + page delay"],
    )
    bars(
        b,
        [
            avg(only(rows, lanes=k, service_mode=mode), "net") / 1000
            for k, mode in [(8, "base"), (16, "base"), (32, "base"), (64, "base"), (32, "cross")]
        ],
        [COBALT, COBALT, TEAL, COBALT, AMBER],
        30,
        lambda v: f"{v:.1f}k",
    )
    finish(f, "timing", pdf)


def sequence(pdf):
    f = sheet(
        "04     /     ORDERED HISTORY",
        "A wider output layer consumes the time advantage",
        "Full 128-offset heads on 28,727 later commits with a timely target. The history encoders recompute the visible suffix for each query.",
        "The time estimate uses only MACs at 32 per cycle. It assumes no port conflicts. These are positive-sample diagnostics, separate from whole-load replay.",
    )
    winners = only(table("temporal_sweep"), selected=1)
    keys = ["mlp", "flat", "tcn", "gru", "attention"]
    labels = ["Scalar MLP", "Flat MLP", "Causal TCN", "GRU", "Cross-attention"]
    bnames = [only(winners, arch=k)[0]["mac_cycles"] + " cycles" for k in keys]
    a = pane(f, 0.15, 0.32, "Ranking quality", "Timely top-1 on positive examples (%)", labels)
    b = pane(
        f, 0.626, 0.32, "Timing feasibility", "Predictions ready for the saved slot (%)", bnames
    )
    bars(
        a,
        [
            float(
                only(table("temporal_summary"), arch=k, scope="all", split="test", shuffled=0)[0][
                    "top1"
                ]
            )
            * 100
            for k in keys
        ],
        [COBALT] * 3 + [TEAL, COBALT],
        6.8,
        lambda v: f"{v:.2f}",
    )
    bars(
        b,
        [
            100
            * float(
                only(
                    table("temporal_timing"), arch=k, scope="all", split="test", timing="parallel"
                )[0]["fraction"]
            )
            for k in keys
        ],
        [COBALT] * 3 + [TEAL, COBALT],
        9.2,
        lambda v: f"{v:.2f}",
    )
    finish(f, "history", pdf)


def workloads(pdf):
    f = sheet(
        "05     /     OPPORTUNITY",
        "Most of the measured gain comes from BFS",
        "P and F retain their fixed choices. Each row compares a single neural proposal with the union of legal offsets at that same trigger.",
        "Union counts ignore the one-line output limit. A split demand needs both fragments. The horizontal axis uses a logarithmic scale.",
    )
    a = f.add_axes([0.187, 0.221, 0.74, 0.473])
    a.set_xscale("log")
    a.set_axisbelow(True)
    a.grid(axis="x", color=GRID)
    a.tick_params(length=0, pad=8)
    a.set_xlabel("Net additional whole loads with the recorded service time", labelpad=12)
    data = only(table("windows"), name="neural", mode="parallel", service=-1)
    lookup = only(table("rank_union"), service=-1)
    names = []
    for i, r in enumerate(
        sorted(
            {r["window"] for r in data},
            key=lambda w: avg(only(data, window=w), "net"),
            reverse=True,
        )
    ):
        names.append(r.split("_")[1].upper() + "   /   " + r.split("_")[2])
        val = [
            avg(only(data, window=r), "net"),
            avg(only(lookup, name="rank_union", k=8, window=r), "net"),
            avg(only(lookup, name="all_valid_lines", window=r), "net"),
        ]
        a.plot([val[0], val[-1]], [i, i], color=GRID, lw=3, zorder=1)
        for v, col, lab in zip(
            val,
            [TEAL, COBALT, AMBER],
            ["One output", "All eight learned offsets", "All 128 offsets"],
            strict=True,
        ):
            a.scatter(v, i, color=col, s=65, zorder=3, label=lab if i == 0 else None)
        a.annotate(
            f"{val[0]:,.0f}",
            (val[0], i),
            ha="right",
            va="center",
            xytext=(-9, 0),
            textcoords="offset points",
            color=TEAL,
            weight="bold",
            size=11,
        )
    a.set_yticks(range(len(names)), names)
    a.set_ylim(len(names) - 0.5, -0.5)
    a.set_xlim(1, 300000)
    a.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.47, 1.03), frameon=False)
    finish(f, "opportunity", pdf)


if __name__ == "__main__":
    with PdfPages(
        OUT / "Address-Generation.pdf",
        metadata={"CreationDate": None, "Title": "Learning which line to prefetch"},
    ) as pdf:
        for draw in (main_chart, learning, timing, sequence, workloads):
            draw(pdf)
