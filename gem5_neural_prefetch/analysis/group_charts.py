"""Draw paired full-execution and address-replay results from the published CSVs."""

import argparse
from functools import cache

import numpy as np
from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, pane, plt, sheet
from group_digest import OUT, table
from list_charts import PURPLE, label
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

GRAY = "#EDF3F6"
WINDOWS = [r["window"] for r in table("membership")]
ARMS = ["fast", "spatial", "linked", "b_only", "fixed", "conventional"]
ARM_NAMES = ["Fast", "Fast + A", "B, A muted", "Fast + B", "A + B", "D32"]
GROUPS = ["Fast", "A", "B", "Shared"]
GROUP_NAMES = ["Fast timely", "Only A", "Only B", "Both paths"]
COLOR = [TEAL, COBALT, PURPLE, AMBER]


@cache
def data(name):
    return table(name)


def row(name, **query):
    (r,) = [r for r in data(name) if all(r[k] == str(v) for k, v in query.items())]
    return r


def number(name, key, **q):
    return float(row(name, **q)[key])


def save(f, stem, pdf):
    f.texts[0].set_text("GEM5    /    FAST AND SLOW PREFETCHING")
    f.canvas.draw()
    for text in f.texts:
        box = text.get_window_extent(f.canvas.get_renderer())
        assert box.x0 >= 0 and box.x1 < f.bbox.xmax, text.get_text()
    f.savefig(OUT / (stem + ".png"), dpi=144)
    if pdf:
        pdf.savefig(f)
    plt.close(f)


def block(ax, x, y, w, h, color, first, second):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.18,rounding_size=0.6",
            lw=1.4,
            edgecolor=color,
            facecolor=color + "0A",
        )
    )
    ax.text(
        x + w / 2,
        y + h * 0.69,
        first,
        ha="center",
        va="center",
        color=color,
        weight="bold",
        size=12,
    )
    ax.text(x + w / 2, y + h * 0.28, second, ha="center", va="center", color=INK, size=10.5)


def arrow(ax, x, y, u, v):
    ax.add_patch(
        FancyArrowPatch((x, y), (u, v), arrowstyle="-|>", color=DIM, lw=1.4, mutation_scale=12)
    )


def cells(f, rect, title, columns, labels, values, unit="%", colors=None):
    a = f.add_axes(rect)
    a.set_title(title, loc="left", pad=22, size=13.2, weight="bold")
    n = len(columns)
    a.set(xlim=(-0.5, n - 0.5), ylim=(len(labels) - 0.5, -0.5))
    a.set_xticks(range(n), columns, fontsize=10.4)
    a.set_yticks(range(len(labels)), labels, fontsize=11.5)
    a.tick_params(length=0, pad=7)
    for i, vals in enumerate(values):
        for j, v in enumerate(vals):
            c = colors[i] if colors else TEAL
            a.add_patch(
                Rectangle(
                    (j - 0.485, i - 0.47), 0.97, 0.94, facecolor=c, alpha=0.05 + 0.86 * v / 100
                )
            )
            a.text(
                j,
                i,
                f"{v:.1f}" + unit,
                va="center",
                ha="center",
                color="white" if v > 68 else INK,
                size=11.3,
                weight="bold",
            )


def replay(pdf):
    f = sheet(
        "01   /   RETROSPECTIVE GROUPS",
        "Which path can reach the same load again?",
        "One fit identifies opportunities. Four other fits replay those addresses and run each policy on the complete instruction stream.",
        "All ML policies include Fast. Muting A keeps its compute cost. Fast and D32 run once. Each row uses the same group of original misses in both panels.",
    )
    a = f.add_axes([0.037, 0.54, 0.926, 0.212])
    a.set(xlim=(0, 100), ylim=(0, 16))
    a.axis("off")
    block(a, 1, 4, 21, 10, INK, "Original L2 misses", "Match the same retired load")
    arrow(a, 22.3, 9, 26, 9)
    block(a, 26, 4, 23, 10, TEAL, "Fast first", "Stride + SPP on time?")
    arrow(a, 49.2, 9, 53, 9)
    block(a, 53, 4, 21, 10, COBALT, "If late or missed", "Run A and B separately")
    arrow(a, 74.2, 9, 78, 9)
    block(a, 78, 4, 21, 10, PURPLE, "Freeze membership", "Replay, then check in gem5")
    for j, (key, title) in enumerate(
        [
            ("isolated_original_pct", "Isolated slices   /   first-line availability"),
            ("timely_pct", "Complete program   /   timely in gem5"),
        ]
    ):
        vals = [
            [number("repeat_groups", key, group=g, arm=k, window="all") for k in ARMS]
            for g in GROUPS
        ]
        ids = [
            int(number("repeat_groups", "original", group=g, arm="fast", window="all"))
            for g in GROUPS
        ]
        cells(
            f,
            [0.165 + j * 0.41, 0.219, 0.378, 0.266],
            title,
            ARM_NAMES,
            [f"{l}   {n:,}" for l, n in zip(GROUP_NAMES, ids)] if j == 0 else [""] * 4,
            vals,
            colors=COLOR,
        )
    save(f, "address_groups", pdf)


def transfer(pdf):
    f = sheet(
        "02   /   GENERALIZATION",
        "Can an earlier address pattern identify the right path?",
        "Fit on the first 75% of the early window, validate on its last 25%, then refit on all early events before testing on the later window.",
        "The right panel compares a preassigned group with the later discovery fit. Unseen means that the early context had no usable vote.",
    )
    best = data("profile_ranking")[0]
    actual = []
    for g in GROUPS:
        rows = [r for r in data("profile_transfer") if r["group"] == g]
        denom = sum(int(r["loads"]) for r in rows)
        actual.append([100 * sum(int(r[k]) for r in rows) / denom for k in [*GROUPS, "Unseen"]])
    a = pane(
        f, 0.138, 0.295, "Early validation recall", "Percent of each earlier class", GROUP_NAMES
    )
    vals = [100 * float(best[g]) for g in GROUPS]
    a.barh(range(4), vals, color=COLOR, height=0.51)
    a.set_xlim(0, 115)
    a.set_xticks(range(0, 101, 25))
    for i, v in enumerate(vals):
        a.text(v + 2, i, f"{v:.1f}%", weight="bold", va="center", color=COLOR[i], size=11)
    cells(
        f,
        [0.564, 0.222, 0.385, 0.465],
        "Later discovery group by predicted class",
        ["Fast", "A", "B", "Tied / both", "Unseen"],
        GROUP_NAMES,
        actual,
        colors=COLOR,
    )
    save(f, "transfer", pdf)


def signed(a, values, fmt, err=None):
    values = np.array(values)
    low = min(0, values.min())
    high = max(0, values.max())
    span = max(high - low, 0.001)
    a.set_xlim(low - 0.23 * span, high + 0.27 * span)
    a.axvline(0, lw=1.1, c=INK)
    for i, v in enumerate(values):
        color = TEAL if v >= 0 else AMBER
        if err is not None:
            a.barh(i, v, height=0.36, color=color)
            a.errorbar(v, i, xerr=err[i], fmt="o", color=INK, markersize=3, capsize=3)
        else:
            a.barh(i, v, height=0.52, color=color)
        dx = (0.022 * span + (err[i] if err is not None else 0)) * (1 if v >= 0 else -1)
        a.text(
            v + dx,
            i,
            fmt(v),
            ha="left" if v >= 0 else "right",
            va="center",
            color=color,
            weight="bold",
            size=10.6,
        )


def retirement(pdf):
    f = sheet(
        "03   /   RETIREMENT",
        "When does a late request still help the CPU?",
        "Wait-trained position model versus D32. The left panel compares the same loads. The right panel accounts for every cycle of the whole run.",
        "Savings are D32 minus ML. A head load counts as pending only after issue, before completion and during a cycle with zero retirement.",
    )
    groups = ["arm_only", "d32_only", "both", "neither", "outside"]
    labels = ["ML only", "D32 only", "Both timely", "Neither timely", "Outside gaps"]
    a = pane(
        f,
        0.141,
        0.327,
        "On the same retired loads",
        "Reduction in waiting   /   million cycles",
        labels,
    )
    for j, k in enumerate(["delta_wait", "delta_pending"]):
        vals = [
            -number("rob_cohorts", k, scope="all", arm="adaptive", cohort=g) / 1e6 for g in groups
        ]
        color = [COBALT, TEAL][j]
        for i, x in enumerate(vals):
            y = i - 0.17 + 0.34 * j
            a.barh(y, x, color=color, height=0.28)
            a.text(
                x + np.sign(x or 1) * 1.35,
                y,
                f"{x:+.2f}",
                color=color,
                va="center",
                ha="left" if x >= 0 else "right",
                size=10.4,
                weight="bold",
            )
    a.set_xlim(-77, 77)
    a.axvline(0, c=INK, lw=1)
    f.text(0.357, 0.733, "Wait proxy", size=10.4, color=COBALT, weight="bold")
    f.text(0.422, 0.733, "Pending", size=10.4, color=TEAL, weight="bold")
    budget = row("rob_budget", scope="all", arm="adaptive")
    b = pane(
        f,
        0.627,
        0.317,
        "Disjoint whole-run accounting",
        "Reduction   /   million cycles",
        [
            "Retiring",
            "Before issue",
            "Pending",
            "Returned",
            "Nonload head",
            "Other / boundary",
            "Total CPU cycles",
        ],
    )
    vals = [
        -float(budget["delta_" + k]) / 1e6
        for k in ("commit", "preissue", "pending", "returned", "nonload", "other", "cycles")
    ]
    vals[5] -= float(budget["delta_orphan"]) / 1e6
    assert np.isclose(sum(vals[:6]), vals[-1])
    signed(b, vals, lambda x: f"{x:+.2f}")
    save(f, "retirement", pdf)


def windows(pdf):
    f = sheet(
        "04   /   WORKLOADS",
        "Do fewer pending cycles coincide with higher IPC?",
        "Same comparison across eight later windows. Positive bars favor the neural policy. Aggregate IPC uses a geometric mean, while cycles add.",
        "Each window retires 20M instructions. The head count captures one kind of retirement stall. Other instructions can use cycles freed by an earlier return.",
    )
    ws = WINDOWS + ["all"]
    for j, (metric, title, unit) in enumerate(
        [
            (
                "delta_pending",
                "Pending at the head of the ROB",
                "Cycles avoided vs D32   /   millions",
            ),
            ("ipc_vs_conventional", "IPC versus D32", "Geometric mean change   /   percent"),
        ]
    ):
        a = pane(
            f,
            0.143 + 0.462 * j,
            0.345,
            title,
            unit,
            [label(w) for w in ws] if j == 0 else [""] * len(ws),
        )
        vals = [
            number("rob_budget" if j == 0 else "controls", metric, scope=w, arm="adaptive")
            for w in ws
        ]
        if j == 0:
            vals = [-v / 1e6 for v in vals]
        signed(a, vals, lambda x: f"{x:+.2f}")
        a.axhline(len(ws) - 1.5, c=GRID)
    save(f, "workloads", pdf)


def components(pdf):
    f = sheet(
        "05   /   COMPONENTS",
        "What changes when one decision is removed?",
        "The parent uses both neural permissions, a spatial CNN and relation attention at a fixed lead. Each row compares with a new complete execution.",
        "Positive values favor the parent. Whiskers show one sample standard deviation across five fits. The two panels use different scales.",
    )
    order = [
        "b_only",
        "linked",
        "spatial",
        "open_local",
        "open_root",
        "open",
        "counts",
        "attention1",
        "attention2",
        "geometric",
        "rank_swap",
    ]
    names = [
        "Remove A",
        "Mute A packets",
        "Remove B packets",
        "Open local gate",
        "Open root gate",
        "Open both gates",
        "A by counts",
        "A with one head",
        "A with two heads",
        "B by geometry",
        "Replace B rank",
    ]
    vals = [row("effects", arm="fixed", base=k, scope="all") for k in order]
    # Give close comparisons a magnified view without clipping them on
    # the whole-system axis. Keep the full intervention list on the left.
    for j in range(2):
        ids = (
            range(len(vals))
            if j == 0
            else [i for i, v in enumerate(vals) if abs(float(v["ipc"])) < 2]
        )
        a = pane(
            f,
            0.18 + 0.465 * j,
            0.31,
            "All replacements" if j == 0 else "Within two points of the parent",
            "Parent IPC gain over replacement   /   %",
            [names[i] for i in ids],
        )
        vv = [float(vals[i]["ipc"]) for i in ids]
        err = [float(vals[i]["ipc_sd"]) for i in ids]
        signed(a, vv, lambda x: f"{x:+.2f}", err)
        extent = max(abs(x) + s for x, s in zip(vv, err))
        a.set_xlim(
            min(0, min(x - s for x, s in zip(vv, err))) - 0.34 * extent,
            max(0, max(x + s for x, s in zip(vv, err))) + 0.38 * extent,
        )
    save(f, "components", pdf)


def local(pdf):
    f = sheet(
        "06   /   LOCAL PATH",
        "Where does A repay its computation and traffic?",
        "Adding the local gate and spatial CNN to the identical B configuration. The prefetchers run concurrently and share the memory system.",
        "All bars compare the full parent with B and its neural root gate alone. Positive traffic changes mean more bytes per thousand instructions.",
    )
    ws = WINDOWS + ["all"]
    for i, (key, title) in enumerate(
        [("ipc", "IPC gained by adding A"), ("dram", "Change in DRAM traffic")]
    ):
        a = pane(
            f,
            0.152 + i * 0.44,
            0.349,
            title,
            "Paired change   /   percent",
            [label(w) for w in ws] if not i else [""] * len(ws),
        )
        values = [number("effects", key, scope=w, arm="fixed", base="b_only") for w in ws]
        signed(a, values, lambda x: f"{x:+.2f}")
        a.axhline(len(ws) - 1.5, c=GRID)
    save(f, "local_path", pdf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=["rob", "groups"])
    opt = p.parse_args()
    if opt.only == "rob":
        retirement(None)
    elif opt.only == "groups":
        replay(None)
        transfer(None)
        local(None)
    else:
        with PdfPages(
            OUT / "Fast-Slow-and-Retirement.pdf", metadata={"CreationDate": None}
        ) as book:
            for chart in (replay, transfer, retirement, windows, components, local):
                chart(book)
