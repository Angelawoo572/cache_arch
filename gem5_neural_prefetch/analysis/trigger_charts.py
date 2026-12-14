"""Render M11 solely from versioned results. No trace or simulator required."""

import argparse
import json

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
from trigger_replay import REPORT, read
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter

INK, GREY, GRID = "#112e43", "#4c697b", "#d6e3e9"
A, B, DUAL, MISS, DARK = "#226eb1", "#007b6c", "#8351ab", "#de8d39", "#153c55"
mpl.rcParams.update(
    {
        "text.color": INK,
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.color": GREY,
        "ytick.color": INK,
        "axes.labelcolor": GREY,
        "pdf.fonttype": 42,
    }
)
TITLES = {
    "C": "Consumer commit",
    "P": "Producer return",
    "F": "Conventional fill",
    "all": "All three",
}
CFG = json.loads((REPORT / "design.json").read_text())
DATA = {(r["subset"], r["profile"], r["tap"]): r for r in read("summary")}


def get(profile="reference", tap="all", split="all"):
    return DATA[split, profile, tap]


def metric(name, field="reach", tap="all"):
    return float(get(name, tap)[field])


def page(n, title, subtitle):
    fig = plt.figure(figsize=(15.6, 8.65), facecolor="white")
    fig.text(
        0.042,
        0.937,
        "GEM5    /    M11        •        SELECTIVE PREFETCHING",
        fontsize=11.4,
        weight="bold",
        color=B,
    )
    fig.text(0.955, 0.937, f"{n:02d}   /   07", ha="right", weight="bold", color=GREY)
    fig.text(0.041, 0.858, title, size=24, weight="bold")
    fig.text(0.043, 0.805, subtitle, color=GREY, size=13)
    return fig


def sub(f, x, label):
    f.text(x, 0.711, label, size=15.2, weight="bold")


def finish(fig, pdf, name, note, detail):
    fig.add_artist(plt.Line2D([0.043, 0.955], [0.14, 0.14], transform=fig.transFigure, color=GRID))
    fig.text(0.043, 0.09, note, weight="bold", size=12.6)
    fig.text(0.043, 0.045, detail, size=10.9, color=GREY)
    fig.savefig(REPORT / (name + ".png"), dpi=145)
    pdf.savefig(fig)
    plt.close(fig)


def clean(ax, axis="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, alpha=0.8)
    ax.tick_params(length=0, pad=7)


def labels(ax, strings):
    ax.set_yticks(range(len(strings)), strings)
    ax.invert_yaxis()


def stack(ax, rows, names, keys, unit):
    clean(ax)
    y = np.arange(len(rows))
    left = np.zeros(len(y))
    for field, col, lab in keys:
        v = np.array([int(r[field]) / unit(r) for r in rows])
        ax.barh(y, v, left=left, height=0.54, color=col, label=lab)
        left += v
    labels(ax, names)
    return left


def overview(pdf):
    r = get()
    f = page(
        1,
        "Direct addresses and traversal reach different demands",
        f"Measured on {int(r['gaps']):,} Fast gaps across 16 GAP windows. Each load earns credit once, only if every missing line can arrive in time.",
    )
    rows = [get(tap=t) for t in TITLES]
    ax = f.add_axes([0.177, 0.252, 0.517, 0.409])
    keys = [
        ("a_only", A, "A only"),
        ("both", DUAL, "Either"),
        ("b_only", B, "B only"),
        ("mixed", MISS, "Needs both"),
    ]
    total = stack(ax, rows, list(TITLES.values()), keys, lambda r: 1e6)
    ax.set_xlim(0, max(total) * 1.12)
    ax.set_xlabel("Distinct demands (millions)", labelpad=9)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.02),
        ncol=4,
        frameon=False,
        handlelength=1.2,
        columnspacing=1.6,
    )
    for i, v in enumerate(total):
        ax.text(v + 0.06, i, f"{v:.2f}M", va="center", weight="bold", size=11.8)
    for x, k, lab in ((0.795, "reach", "Gaps"), (0.929, "weight", "Stall weight")):
        f.text(x, 0.693, lab, ha="right", color=GREY, weight="bold", size=12.4)
        for j, r in enumerate(rows):
            yt = ax.transData.transform((0, j))[1] / f.bbox.height
            f.text(x, yt, f"{float(r[k]):.2%}", ha="right", va="center", size=14.7, weight="bold")
    finish(
        f,
        pdf,
        "reach",
        "At 128 service cycles, producer returns lead on stall weight. Conventional fills reach the most demands.",
        "A selects nearby lines or recent pages. B applies a published relation. Perfect choices with timing costs, before activation and issue limits. These shares do not measure IPC.",
    )


def workloads(pdf):
    windows = read("windows")
    names = sorted({r["window"].split("_")[1] for r in windows})

    def series(profile, tag):
        return [
            sum(
                int(r[tag])
                for r in windows
                if r["profile"] == profile and r["tap"] == "all" and r["window"].split("_")[1] == w
            )
            for w in names
        ]

    gaps = np.array(series("reference", "gaps"))
    fields = ["gaps", "a_only", "both", "b_only", "mixed", "neither"]
    rec = [dict(zip(fields, r)) for r in zip(*(series("reference", field) for field in fields))]
    f = page(
        2,
        "The useful output changes with the workload",
        "Rows pool both phases of each algorithm. Each bar is normalized by that algorithm’s own gaps under Fast B2.",
    )
    ax = f.add_axes([0.108, 0.253, 0.404, 0.385])
    keys = [
        ("a_only", A, "A only"),
        ("both", DUAL, "Either"),
        ("b_only", B, "B only"),
        ("mixed", MISS, "Needs both"),
        ("neither", GRID, "Neither"),
    ]
    stack(ax, rec, [n.upper() for n in names], keys, lambda r: r["gaps"])
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.135, 1.06),
        ncol=5,
        frameon=False,
        handlelength=1,
        columnspacing=1,
        fontsize=10.7,
    )
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_xlabel("Address and timing reach", labelpad=11)
    sub(f, 0.562, "How much survives resource limits?")
    right = f.add_axes([0.61, 0.253, 0.31, 0.385])
    clean(right)
    y = np.arange(len(names))
    for name, col, shift, label in [
        ("reference", GREY, -0.16, "Ideal selection"),
        ("cap_all_AB", B, 0.16, "Greedy packing"),
    ]:
        v = series(name, "hit_count") / gaps
        right.barh(y + shift, v, height=0.26, color=col, label=label)
        for j, p in enumerate(v):
            right.text(p + 0.012, j + shift, f"{p:.1%}", va="center", size=10.6)
    right.set_yticks(y, [n.upper() for n in names])
    right.invert_yaxis()
    right.set_xlim(0, 0.72)
    right.xaxis.set_major_formatter(PercentFormatter(1, 0))
    right.legend(
        ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.475, -0.12), fontsize=11
    )
    finish(
        f,
        pdf,
        "workloads",
        "BFS and CC favor direct addresses. PageRank supplies most of the extra demands reached through fields and values.",
        "BC = betweenness centrality. CC = connected components. PR = PageRank. The packed replay reserves the original Fast handoffs and knows future target deadlines.",
    )


def lines(f, x, width, title, xs, ys, xlab, limit=None):
    sub(f, x, title)
    ax = f.add_axes([x + 0.054, 0.272, width - 0.063, 0.36])
    clean(ax, "y")
    for vs, label, color in ys:
        ax.plot(range(len(xs)), vs, marker="o", ms=6, lw=2.5, label=label, color=color)
    ax.set_xticks(range(len(xs)), xs, fontsize=10.9)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    if limit:
        ax.set_ylim(*limit)
    ax.set_xlabel(xlab, labelpad=10)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.044, 1.008),
        frameon=False,
        ncol=3,
        handlelength=1.25,
        columnspacing=1.1,
        fontsize=10.4,
    )
    return ax


def timing(pdf):
    f = page(
        3,
        "How much lead survives a slower prediction?",
        "All three taps, ideal choices. Every action pays for lookup, address formation, translation, handoff and service.",
    )
    xs = CFG["decision_cycles"]
    lines(
        f,
        0.044,
        0.443,
        "Decision latency",
        xs,
        [
            ([metric(f"decision_{x}", k) for x in xs], label, c)
            for k, label, c in [("reach", "Gap share", A), ("weight", "Stall share", B)]
        ],
        "Decision cycles",
        (0.38, 0.66),
    )
    sub(f, 0.543, "Service and translation sensitivity")
    keys = ["service_64", "reference", "translation_33", "service_256", "observed_service"]
    ax = f.add_axes([0.69, 0.27, 0.25, 0.37])
    clean(ax)
    vals = [metric(n) for n in keys]
    ax.barh(range(len(keys)), vals, height=0.56, color=[GREY, B, DUAL, GREY, DUAL])
    labels(ax, ["64 + 3", "128 + 3", "128 + 33", "256 + 3", "Observed + 3"])
    ax.set_xlim(0, 0.68)
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.2%}", va="center", weight="bold", size=11)
    ax.set_xlabel("Share of gaps reached", labelpad=10)
    finish(
        f,
        pdf,
        "latency",
        "Using each demand’s observed service time changes which costly accesses qualify. The replay cannot measure a new request’s latency.",
        "Right panel labels give service + translation cycles. The reference uses a 16-cycle decision. The 3- and 33-cycle translation cases follow the M9 sensitivity model.",
    )


def fixed(pdf):
    f = page(
        4,
        "Which choices still need a predictor?",
        "Compare a simple address rule with the timing opportunity at the same tap. Neither column limits traffic or models feedback.",
    )
    head = [0.042, 0.33, 0.468, 0.644, 0.8, 0.954]
    for x, txt in zip(
        head,
        [
            "Tap and path",
            "Raw proposals",
            "Fixed rule",
            "Ideal choices",
            "Gap share¹",
            "Stall share¹",
        ],
    ):
        f.text(
            x, 0.694, txt, size=12.6, color=GREY, weight="bold", ha="left" if x < 0.1 else "right"
        )
    k = CFG["reference"]["outputs"]
    actions = [r for r in read("fixed_actions") if int(r["outputs"]) == k]
    for i, (tap, branch) in enumerate([(t, b) for t in "CPF" for b in "ab"]):
        t = get(tap=tap)
        r = get(f"fixed_{k}", tap=tap)
        proposals = sum(
            int(u["direct" if branch == "a" else "projected"]) for u in actions if u["tap"] == tap
        )
        y = 0.622 - i * 0.079
        c = A if branch == "a" else B
        if not i % 2:
            f.add_artist(
                plt.Rectangle((0.033, y - 0.026), 0.932, 0.068, color="#eff5f8", zorder=-1)
            )
        vals = [
            TITLES[tap] + "   /   " + branch.upper(),
            f"{proposals:,}",
            f"{int(r[branch]):,}",
            f"{int(t[branch]):,}",
            f"{int(r[branch]) / int(t['gaps']):.2%}",
            f"{int(r[branch + '_ticks']) / int(t['stall_ticks']):.2%}",
        ]
        for x, v in zip(head, vals):
            f.text(
                x,
                y,
                v,
                size=13.1,
                color=c if x < 0.1 or x == head[2] else INK,
                weight="bold" if x < 0.1 or x == head[2] else "normal",
                ha="left" if x < 0.1 else "right",
                va="center",
            )
    finish(
        f,
        pdf,
        "rules",
        "B can follow many producer values with simple arithmetic. Picking the useful fields in a fill is harder.",
        "¹ Fixed-rule shares use all Fast gaps or their stall weight. A steps to the next line of a stable stream. B takes up to four distinct projections in slot and field order.",
    )


def budget(pdf):
    f = page(
        5,
        "Where does the issue budget matter?",
        "Greedy scheduling with advance knowledge of useful requests. Fast keeps its recorded handoffs. Each sweep changes one setting.",
    )
    for x, key, axis, title, lower in [
        (0.042, "outputs", "outputs", "Outputs per launch", 0.20),
        (0.54, "activation", "activation_periods", "Maximum activation rate", 0.10),
    ]:
        xs = CFG[axis]
        if key == "activation":
            xs = list(reversed(xs))
        ys = [
            ([metric(f"cap_{key}_{v}", field) for v in xs], label, color)
            for field, label, color in [("reach", "Gap share", A), ("weight", "Stall share", B)]
        ]
        labels_x = xs if key == "outputs" else [f"{1 / v:.0%}" for v in xs]
        ax = lines(
            f,
            x,
            0.427,
            title,
            labels_x,
            ys,
            "Maximum lines per launch" if key == "outputs" else "Credits per committed load",
            (lower, 0.60),
        )
        for seq, label, color in ys:
            for j, m in enumerate(seq):
                ax.text(
                    j, m + 0.016, f"{m:.1%}", color=color, ha="center", size=10.4, weight="bold"
                )
    finish(
        f,
        pdf,
        "budget",
        "A 10% ceiling leaves room for bursts. Scheduling every tenth event gives a very different result.",
        "The scheduler spends one activation token only on a successful launch. It has perfect knowledge of useful lines. A real indicator also spends tokens on false alarms.",
    )


def compact(pdf):
    f = page(
        6,
        "Keep the address logic close to its source",
        "Try direct lines at consumer commit, scalar transforms at producer return and field selection at a conventional L2 fill.",
    )
    sub(f, 0.044, "How much survives the smaller design?")
    steps = ["cap_all_AB", "cap_routed", "compact_4", "compact_8"]
    ax = f.add_axes([0.195, 0.253, 0.253, 0.344])
    clean(ax)
    for i, (field, lab, color) in enumerate([("reach", "Gaps", A), ("weight", "Stall weight", B)]):
        v = [metric(n, field) for n in steps]
        y = np.arange(len(v)) - 0.16 + i * 0.32
        ax.barh(y, v, height=0.26, color=color, label=lab)
        for j, a in enumerate(v):
            ax.text(a + 0.012, y[j], f"{a:.2%}", va="center", size=10.8, weight="bold", color=color)
    ax.set_xlim(0, 0.69)
    labels(ax, ["All paths, K = 4", "Three paths, K = 4", "Compact, K = 4", "Compact, K = 8"])
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.legend(bbox_to_anchor=(-0.2, 1.04), ncol=2, loc="lower left", frameon=False)
    sub(f, 0.534, "State and extra handoffs")
    size = {
        r["profile"]: int(r["packed_bytes"]) for r in read("hardware") if r["component"] == "total"
    }
    ops = read("resources")
    for x, key in zip([0.54, 0.757, 0.938], ["Configuration", "State", "Handoffs"]):
        f.text(x, 0.619, key, ha="left" if x < 0.6 else "right", color=GREY, weight="bold")
    for i, (n, desc) in enumerate(
        zip(
            ["cap_all_AB", "compact_4", "compact_8"],
            ["All paths, K = 4", "Compact, K = 4", "Compact, K = 8"],
        )
    ):
        deliveries = sum(int(r["deliveries"]) for r in ops if r["profile"] == n)
        y = 0.537 - 0.089 * i
        f.text(0.54, y, desc, size=12.5)
        f.text(0.757, y, f"{size[n]:,} B", ha="right", size=12.5)
        f.text(0.938, y, f"{deliveries:,}", ha="right", weight="bold", size=12.5)
    f.text(
        0.54,
        0.257,
        "Compact uses eight pending entries, no page directory\nand no speculative root waits. K limits output lines.",
        color=GREY,
        linespacing=1.45,
    )
    finish(
        f,
        pdf,
        "compact",
        "The compact four-output design keeps most of the weighted opportunity. PageRank accounts for most of the gain at eight.",
        "Storage is a packed logical estimate without neural weights, activations or ports. Extra handoffs are scheduled lines before cache and DRAM effects. No IPC is inferred.",
    )


def tradeoffs(pdf):
    f = page(
        7,
        "Two checks before choosing a policy",
        "Compare timing assumptions on the same Fast gaps. Then compare individual demands before and after a hardware change.",
    )
    sub(f, 0.042, "Which trigger reaches costly stalls?")
    sub(f, 0.517, "Which demands change?")
    ax = f.add_axes([0.132, 0.269, 0.322, 0.351])
    clean(ax)
    for j, (name, title, col) in enumerate(
        [("reference", "128 cycles", A), ("observed_service", "Observed demand time", DUAL)]
    ):
        vals = [metric(name, "weight", t) for t in "CPF"]
        ys = np.arange(3) + 0.34 * j - 0.17
        ax.barh(ys, vals, color=col, height=0.27, label=title)
        for v, y in zip(vals, ys):
            ax.text(v + 0.006, y, f"{v:.2%}", va="center", weight="bold", size=11)
    labels(ax, ["Commit", "Return", "Fill"])
    ax.set_xlim(0, 0.46)
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.23, 1.02), ncol=2, fontsize=11)
    ax.set_xlabel("Share of Fast stall weight", labelpad=10)
    pairs = {(r["source"], r["destination"]): r for r in read("paired") if r["window"] == "all"}
    for x, txt, col in zip(
        [0.53, 0.758, 0.851, 0.947], ["Change", "Gained", "Lost", "Net"], [GREY, B, "#ac5621", INK]
    ):
        f.text(x, 0.615, txt, ha="left" if x < 0.6 else "right", color=col, weight="bold")
    for i, (a, b, title) in enumerate(
        [
            ("cap_all_A", "cap_all_AB", "A to A + B"),
            ("cap_all_B", "cap_all_AB", "B to A + B"),
            ("cap_all_AB", "compact_4", "All to compact"),
            ("compact_4", "compact_8", "Compact 4 to 8"),
        ]
    ):
        r = pairs[a, b]
        y = 0.536 - i * 0.085
        f.text(0.53, y, title, fontsize=11.9)
        for x, key, col in zip(
            [0.758, 0.851, 0.947], ["gained", "lost", "net"], [B, "#ac5621", INK]
        ):
            val = int(r[key])
            f.text(
                x,
                y,
                f"{val:+,}" if key == "net" else f"{val:,}",
                ha="right",
                color=col,
                weight="bold",
                size=11.6,
            )
    finish(
        f,
        pdf,
        "tradeoffs",
        "The preferred tap changes with the latency assumption. A wider design also displaces some previously reachable loads.",
        "Left uses ideal address selection. Right compares greedy schedules, with four outputs unless otherwise marked. Gains and losses refer to modeled coverage of the same demand IDs.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", default="raw/m11/Trigger-Timing.pdf")
    args = parser.parse_args()
    with PdfPages(
        args.pdf, metadata={"Title": "M11 | When can direct lines and traversal help?"}
    ) as pdf:
        for draw in (overview, workloads, timing, fixed, budget, compact, tradeoffs):
            draw(pdf)
