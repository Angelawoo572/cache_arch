"""Draw the joint replay from published summaries without simulator data."""

import csv
from pathlib import Path

from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, pane, plt, sheet
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter

OUT = Path(__file__).resolve().parents[1] / "measurement/plan"


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def group(name):
    return {r["variant"]: r for r in read(name + "_summary") if r["scope"] == "all"}


main = group("later")
stress = group("stress")
control = group("paired")


def page(i, title, sub, note):
    f = sheet(f"JOINT REPLAY     /     {i:02d}    OF    04", title, sub, note)
    f.texts[0].set_text("GEM5   /   DEPENDENT MEMORY ACCESSES")
    return f


def save(fig, key, pdf):
    fig.savefig(OUT / (key + ".png"), dpi=144)
    pdf.savefig(fig)
    plt.close(fig)


def number(v):
    return f"{float(v):,.0f}"


def horizontal(f, x, width, title, labels, rows, colors):
    a = pane(f, x, width, title, "Net additional timely loads", labels)
    for i, (r, c) in enumerate(zip(rows, colors, strict=True)):
        n = float(r["net"])
        a.barh(i, n, color=c, height=0.55)
        a.errorbar(n, i, xerr=float(r["sd"]), color=INK, lw=1.4, capsize=3)
        a.text(
            n + float(r["sd"]) + 1700,
            i,
            number(n),
            va="center",
            fontsize=10.6,
            weight="bold",
            color=c,
        )
    a.set_xlim(0, 101000)
    a.set_xticks([0, 20000, 40000, 60000, 80000])
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0"))


def findings(pdf):
    f = page(
        1,
        "A and B cover different loads. The issue budget matters.",
        "Eight later windows   /   7,036,964 gaps after Stride + SPP   /   749,118 already timely with the frozen preset",
        "Net counts subtract newly missed loads. Whiskers show one seed SD. Both sides use the same frozen indicator and shared issuer. These are replay results.",
    )
    keys = ["A_only", "B_only", "joint", "routed", "full"]
    horizontal(
        f,
        0.148,
        0.326,
        "What does each path add?",
        ["A alone", "B alone", "A + B", "Child gate¹", "All heads²"],
        [main[k] for k in keys],
        [COBALT, COBALT, TEAL, AMBER, AMBER],
    )
    ax = f.add_axes([0.582, 0.222, 0.353, 0.465])
    ax.set_title("When does learned discovery help?", loc="left", pad=18, size=14, weight="bold")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for category, label, color, marker in [
        ("joint", "Attention + delta", TEAL, "o"),
        ("minimum", "Smallest displacement", AMBER, "s"),
    ]:
        vals = [float(stress[f"{category}_{k}"]["net"]) / 1000 for k in [4, 8, 16, 32]] + [
            float(control[category]["net"]) / 1000
        ]
        ax.plot(range(5), vals, lw=2.6, marker=marker, color=color, label=label, ms=7)
    ax.set_xticks(range(5), ["4", "8", "16", "32", "No extra cap"])
    ax.set_xlim(-0.22, 4.32)
    ax.set_ylim(0, 92)
    ax.tick_params(length=0, pad=7, labelsize=11)
    ax.set_xlabel("Maximum extra requests per 1,024 cycles", labelpad=10)
    ax.set_ylabel("Net timely loads (thousands)", labelpad=8)
    ax.legend(loc="lower right", frameon=False, fontsize=11)
    f.text(
        0.043,
        0.132,
        "¹ Early-selected gate after the root response, with scalar A.     ² TCN, learned distance, and both indicator scores on each plan.",
        size=10,
        color=DIM,
    )
    save(f, "results", pdf)


def design(pdf):
    f = page(
        2,
        "Two opportunities to get ahead of demand",
        "The original 21 → 4 → 2 indicator stays frozen. The second indicator scores a particular plan and can be bypassed.",
        "Only committed observations update state. The graph image supplies simulated memory replies. No future address or label enters inference.",
    )
    ax = f.add_axes([0.033, 0.127, 0.932, 0.625])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, w, h, title, body, c=INK, fill="#F1F5F8"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.005,rounding_size=0.012",
                lw=1.1,
                edgecolor=c,
                facecolor=fill,
            )
        )
        ax.text(x + 0.012, y + h - 0.038, title, va="top", color=c, weight="bold", size=12.2)
        ax.text(x + 0.012, y + h - 0.103, body, va="top", color=INK, linespacing=1.38, size=10.8)

    def arrow(x, y, u, v, c=INK):
        ax.annotate(
            "",
            xy=(u, v),
            xytext=(x, y),
            arrowprops={"arrowstyle": "-|>", "color": c, "mutation_scale": 14, "lw": 1.5},
        )

    box(
        0.012,
        0.766,
        0.185,
        0.202,
        "Conventional",
        "Stride + SPP stay on.\nTheir slots have priority.",
    )
    box(
        0.238,
        0.766,
        0.203,
        0.202,
        "Frozen indicator",
        "Commit, return or fill\nRisk AND timely utility",
    )
    box(
        0.486,
        0.766,
        0.218,
        0.202,
        "Original return and fill",
        "Reuse admitted actions.\nRebook in the shared queue.",
    )
    box(
        0.012,
        0.408,
        0.185,
        0.231,
        "Consumer commit",
        "Per-PC distances, reward,\nbyte step and service",
        COBALT,
        "#EDF5FF",
    )
    box(
        0.238,
        0.408,
        0.203,
        0.231,
        "A   /   Local distance",
        "8-step causal TCN\n8 bins and a pass score",
        COBALT,
        "#EDF5FF",
    )
    box(
        0.486,
        0.408,
        0.218,
        0.231,
        "Propose one line",
        "Add the chosen distance.\nSkip the four recent lines.",
        COBALT,
        "#EDF5FF",
    )
    box(
        0.012,
        0.035,
        0.185,
        0.251,
        "Committed values",
        "4 recent pointer words\nConsumer VA and context",
        TEAL,
        "#E6F6F1",
    )
    box(
        0.238,
        0.035,
        0.203,
        0.251,
        "B   /   Find a relation",
        "Top-1 cross-attention\nVerify displacement.\nUpdate delta memory.",
        TEAL,
        "#E6F6F1",
    )
    box(
        0.486,
        0.035,
        0.218,
        0.251,
        "Read ahead, then follow",
        "Root = producer VA + 8 steps\nChild = word + displacement\nWait for the root to return.",
        TEAL,
        "#E6F6F1",
    )
    box(
        0.756,
        0.155,
        0.226,
        0.43,
        "Optional plan indicator",
        "MLP on A, root or child\nGap risk and signed utility\n\nBypassed in the locked plan.\nThe full network evaluates\nboth scores at every stage.",
        AMBER,
        "#FFF6EC",
    )
    box(
        0.756,
        0.766,
        0.226,
        0.202,
        "Shared issuer",
        "8 entries, 4-cycle spacing\nIssue when ready or decline.",
    )
    for y, c in [(0.864, INK), (0.52, COBALT), (0.19, TEAL)]:
        for x, u in [(0.203, 0.232), (0.447, 0.48), (0.71, 0.75)]:
            arrow(x, y, u, y, c)
    arrow(0.335, 0.76, 0.335, 0.645, COBALT)
    arrow(0.864, 0.595, 0.864, 0.76, AMBER)
    ax.text(
        0.334,
        0.702,
        "admitted commits",
        size=10,
        color=COBALT,
        ha="left",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.4},
    )
    save(f, "architecture", pdf)


def diagnosis(pdf):
    f = page(
        3,
        "What did the networks actually learn?",
        "Each change below keeps the rest of the locked plan in place. The later windows were never used to select the reported configuration.",
        "A change in timing can displace another request. Each bar includes both gains and losses. The attention-only result is a diagnostic.",
    )
    horizontal(
        f,
        0.156,
        0.325,
        "A   /   Is temporal order useful?",
        [
            "Distance counts",
            "Compact TCN",
            "Scalar MLP",
            "Ordered TCN",
            "Shuffled TCN",
            "Residual labels",
        ],
        [main[k] for k in ["A_rule", "A_compact", "A_scalar", "joint", "A_shuffle", "A_residual"]],
        [DIM, COBALT, COBALT, TEAL, COBALT, COBALT],
    )
    horizontal(
        f,
        0.633,
        0.32,
        "B   /   Which part improves timing?",
        [
            "Current word only",
            "Min. displacement",
            "Recent match",
            "Delta only",
            "Attention + delta",
            "Attention only",
        ],
        [
            main["B_current"],
            control["minimum"],
            main["B_matched"],
            main["B_memory"],
            main["joint"],
            main["B_query"],
        ],
        [DIM, DIM, DIM, COBALT, TEAL, COBALT],
    )
    save(f, "ablation", pdf)


def transfer(pdf):
    f = page(
        4,
        "BFS and CC account for most of the gain",
        "The two largest contributors are BFS BUStep at 0x4042be and CC Afforest at 0x4047cb. PCs identify the results, never the neural inputs.",
        "A and B are separate replays. Adding them double-counts shared opportunities and ignores queue contention. Omitted fits reuse the selected architecture.",
    )
    labels = [
        "BC · kron",
        "BFS · kron",
        "BFS · uniform",
        "CC · kron",
        "CC · uniform",
        "PR · kron",
        "PR · uniform",
        "SSSP · kron",
    ]
    a = pane(
        f, 0.15, 0.45, "Where does the joint plan help?", "Net additional timely loads", labels
    )
    a.set_ylim(7.54, -0.65)
    rows = read("windows")
    for i, r in enumerate(rows):
        n = float(r["joint"])
        a.barh(i, n, height=0.52, color=TEAL, alpha=0.85)
        a.text(n + 1050, i, number(n), va="center", size=10.5, color=INK, weight="bold")
    a.set_xlim(-60, 52000)
    a.set_xticks([0, 10000, 20000, 30000, 40000], ["0", "10k", "20k", "30k", "40k"])
    ax = f.add_axes([0.64, 0.222, 0.317, 0.465])
    ax.axis("off")
    ax.set_title("Same windows, different policies", loc="left", fontsize=14, weight="bold", pad=18)
    for j, (label, key) in enumerate(
        [("A alone", "A_only"), ("B alone", "B_only"), ("Omitted fit", "omit")]
    ):
        x = 0.29 + 0.32 * j
        ax.text(x, 1, label, va="center", ha="right", size=10.7, color=TEAL, weight="bold")
        for i, r in enumerate(rows):
            ax.text(
                x,
                1 - (i + 0.65) / 8.19,
                number(r[key]),
                ha="right",
                va="center",
                color=INK,
                size=11.1,
            )
    save(f, "windows", pdf)


if __name__ == "__main__":
    with PdfPages(OUT / "Joint-Prefetching.pdf") as pdf:
        for draw in [findings, design, diagnosis, transfer]:
            draw(pdf)
