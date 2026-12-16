"""Connect the two address paths to the independent live scorecard."""

from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, plt, sheet
from list_charts import PURPLE, label
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from route_trials import OUT, load, read


def pipeline():
    fig = sheet(
        "18   /   PRODUCER POSITION",
        "A predicts where to read. B uses the value that comes back.",
        "The local and root gates may approve either path, both or neither. A position choice only follows an approved scaled relation.",
        "Commit updates need and relation histories. An optional early launch reuses a published grant and lead at completion, before retirement.",
    )
    ax = fig.add_axes([0.043, 0.14, 0.914, 0.62])
    ax.set(xlim=(-0.3, 100.3), ylim=(-0.6, 49))
    ax.axis("off")

    def block(left, top, width, height, title, lines, color):
        ax.add_patch(
            FancyBboxPatch(
                (left, top - height),
                width,
                height,
                boxstyle="round,pad=0.05,rounding_size=0.55",
                ec=color,
                fc=color + "09",
                lw=1.15,
            )
        )
        ax.text(left + 1.15, top - 1.15, title, weight="bold", va="top", color=color, size=12)
        ax.text(left + 1.15, top - 3.95, lines, va="top", linespacing=1.32, size=10.9)

    def arrow(x1, y1, x2, y2, color=DIM):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2), color=color, arrowstyle="-|>", lw=1.3, mutation_scale=13
            )
        )

    block(
        0,
        48,
        27,
        9,
        "Fast   ·   always active",
        "Stride + SPP\nRecord late, missed and timely loads.",
        INK,
    )
    block(
        31,
        48,
        35,
        9,
        "Committed loads   ·   state by PC",
        "Address, value, service time and interval\nKeep an anchor on a decline if bins are empty.",
        TEAL,
    )
    block(
        70,
        48,
        30,
        9,
        "B   ·   learn relations",
        "Four-dimensional cross-attention\nUp to two consumers per producer",
        PURPLE,
    )
    arrow(27, 43.5, 31, 43.5)
    arrow(66, 43.5, 70, 43.5)
    block(
        0,
        35,
        27,
        10,
        "Indicator   ·   local MLP",
        "12 → 8 → 1\nSpatial evidence and recent need",
        COBALT,
    )
    block(
        31,
        35,
        35,
        10,
        "Indicator   ·   root MLP",
        "12 → 8 → 6\nUse the largest need across consumers.",
        PURPLE,
    )
    block(
        70,
        35,
        30,
        10,
        "A   ·   select a position",
        "Fixed lead or a six-way wait MLP\nPick lead d for a shared read.",
        COBALT,
    )
    ax.plot([42, 42, 13.5], [39, 37, 37], color=DIM, lw=1.25)
    arrow(13.5, 37, 13.5, 35)
    arrow(48, 39, 48, 35)
    ax.plot([84, 84, 58], [39, 37, 37], color=PURPLE, lw=1.25)
    arrow(58, 37, 58, 35, PURPLE)
    arrow(66, 30, 70, 30, PURPLE)
    block(
        0,
        21,
        27,
        11,
        "A   ·   predict nearby lines",
        "CNN over eight distance bins\nChoose up to four new lines.\nSkip recent lines.",
        COBALT,
    )
    block(
        70,
        21,
        30,
        11,
        "Read one producer element",
        "VA + stride × d\nTranslate and request index[i + d].\nWait for the actual field value v.",
        INK,
    )
    block(
        31,
        21,
        35,
        11,
        "B   ·   generate a list",
        "For scaled consumer j, compute\nbase[j] + (v << shift[j]).\nMerge siblings on the same line.",
        PURPLE,
    )
    arrow(13.5, 25, 13.5, 21, COBALT)
    arrow(85, 25, 85, 21, COBALT)
    arrow(70, 15.5, 66, 15.5, PURPLE)
    for x, c in [(13.5, COBALT), (48, PURPLE), (85, INK)]:
        arrow(x, 10, x, 6.7, c)
    ax.add_patch(plt.Rectangle((0, 0.2), 100, 6.45, fc=TEAL + "0C", ec=TEAL, lw=1.15))
    ax.text(
        50,
        4.44,
        "Shared L2 issue path    ·    translation, duplicate checks, finite queues and MSHRs",
        ha="center",
        va="center",
        weight="bold",
        color=TEAL,
        size=12.3,
    )
    ax.text(
        50,
        1.86,
        "Up to two packet handoffs per 16 cycles. Indicator, A and B share 32 MAC lanes. Weights stay frozen.",
        ha="center",
        va="center",
        size=10.85,
    )
    return fig


def scorecard():
    rows = read(OUT / "scorecard.csv")
    selected = load("adaptive.json")["overall"]
    assert all(row["arm"] == selected for row in rows)
    windows = [r for r in rows if r["window"] != "all"]
    wins = [sum(float(r["pct_vs_" + ref]) > 0 for r in windows) for ref in ("fast", "d32")]
    n = len(windows)
    fig = sheet(
        "19   /   FROZEN POLICY",
        f"The early winner beats Fast on {wins[0]}/{n} windows and D32 on {wins[1]}/{n}",
        f"One configuration per seed across all windows   /   {selected}   /   Accuracy, timeliness and Fast gap recovery show changes vs D32.",
        "The final row uses geometric ratios for IPC and traffic, pooled counts for quality and five suite means for seed wins. Lower traffic is better.",
    )
    columns = [
        ("IPC vs Fast", "%", "pct_vs_fast"),
        ("IPC vs D32", "%", "pct_vs_d32"),
        ("Seed wins", "vs D32 (of 5)", "seed_wins_vs_d32"),
        ("Accuracy", "points", "accuracy"),
        ("Timeliness", "points", "timeliness"),
        ("Gaps saved", "points", "gap_coverage"),
        ("DRAM", "% vs D32", "dram_pct_vs_d32"),
    ]
    ax = fig.add_axes([0.043, 0.153, 0.914, 0.61])
    ax.set(xlim=(-1.47, len(columns)), ylim=(len(rows), -1.46))
    ax.axis("off")
    for i, row in enumerate(rows):
        is_all = row["window"] == "all"
        if is_all:
            ax.axhline(i, color=INK, linewidth=1)
        ax.text(
            -1.45,
            i + 0.5,
            label(row["window"]),
            weight="bold" if is_all else "normal",
            va="center",
            size=12,
        )
    for j, (heading, unit, key) in enumerate(columns):
        ax.text(j + 0.5, -1, heading, ha="center", weight="bold", size=11.6)
        ax.text(j + 0.5, -0.44, unit, ha="center", size=10.5, color=DIM)
        values = [float(row[key]) - float(row.get("d32_" + key, 0)) for row in rows]
        cap = max(0.01, *map(abs, values))
        for i, (row, v) in enumerate(zip(rows, values, strict=True)):
            is_all = row["window"] == "all"
            if key == "seed_wins_vs_d32":
                text = str(int(v))
                color = GRID
                opacity = 0.45
            else:
                text = f"{v:+.2f}"
                better = (v < 0) if key.startswith("dram") else (v > 0)
                color = TEAL if better else AMBER
                opacity = 0.045 + 0.255 * abs(v) / cap
            ax.add_patch(
                plt.Rectangle((j + 0.012, i + 0.027), 0.976, 0.946, fc=color, alpha=opacity)
            )
            ax.text(
                j + 0.5,
                i + 0.5,
                text,
                va="center",
                ha="center",
                size=12.2,
                weight="bold" if is_all or j == 1 else "normal",
            )
    return fig


def capacity():
    from route_trials import windows

    early = read(OUT / "capacity_screen.csv")
    final = read(OUT / "capacity_summary.csv")
    sizes = sorted({int(r["packets"]) for r in early})
    fig = sheet(
        "20   /   OUTPUT QUEUE",
        "Does matching the conventional output queue close the gap?",
        "Only the number of waiting packets changes. All policies retain the same issue budget. Each line compares the same model and seed.",
        "The late test uses D32’s queue size regardless of the early ranking. A full queue discards a proposal after translation and duplicate checks.",
    )
    parents = [load(stage + ".json")["overall"] for stage in ("advance", "adaptive")]
    leading = ("Fixed lead", "Wait MLP")
    colors = (COBALT, TEAL)
    for x, t in (
        (0.043, "Early windows   /   seed 811"),
        (0.502, "Later windows   /   five seeds"),
    ):
        fig.text(x, 0.713, t, size=14, weight="bold")
    fig.text(0.043, 0.662, "Geometric IPC change vs the original queue", size=11.7, color=DIM)
    fig.text(
        0.502, 0.662, "IPC vs D32 after increasing the neural output capacity", size=11.7, color=DIM
    )
    left = fig.add_axes([0.103, 0.258, 0.298, 0.335])
    left.grid(axis="y", color=GRID)
    left.set_axisbelow(True)
    left.axhline(0, color=DIM, lw=1)
    for p, c, t in zip(parents, colors, leading, strict=True):
        values = {int(r["packets"]): float(r["ipc_vs_original"]) for r in early if r["parent"] == p}
        left.plot(range(len(sizes)), [values[s] for s in sizes], "o-", color=c, lw=2.3, label=t)
    left.set_xticks(range(len(sizes)), [str(n) + " slots" for n in sizes])
    left.yaxis.set_major_formatter("{x:+.2f}%")
    left.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False, fontsize=11)
    ws = [*windows(), "all"]
    ax = fig.add_axes([0.502, 0.15, 0.455, 0.43])
    ax.set(xlim=(0, 1), ylim=(len(ws), 0))
    ax.axis("off")
    ax.text(0, -0.36, "D32 reference", color=DIM, weight="bold", size=10.8)
    cell = 0.183
    for i, w in enumerate(ws):
        ax.text(
            0, i + 0.5, label(w), va="center", size=11.1, weight="bold" if w == "all" else "normal"
        )
    prior = {
        (r["arm"], r["scope"]): r
        for file in ("adaptive_windows", "adaptive_summary")
        for r in read(OUT / (file + ".csv"))
    }
    current = {(r["arm"], r["scope"]): r for r in final}
    for j, p in enumerate(parents):
        for k, n in enumerate((sizes[0], sizes[-1])):
            x = 0.267 + cell * (2 * j + k)
            ax.text(
                x + cell / 2,
                -0.36,
                ("Fixed" if not j else "MLP") + f" × {n}",
                ha="center",
                size=10.8,
                color=colors[j],
                weight="bold",
            )
            for i, w in enumerate(ws):
                r = current[f"{p}_q{n}", w] if k else prior[p, w]
                v = float(r["ipc_vs_conventional"])
                color = TEAL if v > 0 else AMBER
                ax.add_patch(
                    plt.Rectangle(
                        (x + 0.002, i + 0.033), cell - 0.004, 0.934, fc=color, alpha=0.105
                    )
                )
                ax.text(
                    x + cell / 2,
                    i + 0.5,
                    f"{v:+.2f}%",
                    ha="center",
                    va="center",
                    size=10.9,
                    color=color,
                    weight="bold" if w == "all" else "normal",
                )
    return fig


def retirement():
    from address_charts import pane

    policies = ["selected", "completion"]
    data = {
        (name, r["cohort"]): r
        for name in policies
        for r in read(OUT / (name + "_wait.csv"))
        if r["scope"] == "all"
    }
    fig = sheet(
        "21   /   PAIRED LOADS",
        "ML reaches fewer unique gaps, but those loads waited longer",
        "Compare each completion policy separately with D32 on the same Fast gaps. The identities of the loads in each group can change.",
        "Negative values mean less waiting with ML. The wait proxy includes time before issue. Differences cannot be attributed to individual packets.",
    )
    keys = ("arm_only", "d32_only", "both", "neither")
    groups = ["Only ML timely", "Only D32 timely", "Both timely", "Neither timely"]
    for x, title, field, unit, div in (
        (0.158, "Fast gaps", "loads", "Million loads", 1e6),
        (0.426, "Original wait", "fast_per_load", "Cycles per load in Fast", 1),
        (0.694, "Wait change", "vs_d32_cycles", "ML − D32, million cycles", 1e6),
    ):
        ax = pane(fig, x, 0.226, title, unit, groups if field == "loads" else [""] * len(keys))
        ax.set_ylim(len(keys) - 0.45, -0.55)
        both = [[float(data[p, k][field]) / div for k in keys] for p in policies]
        lo = min(0, min(min(vals) for vals in both))
        hi = max(max(vals) for vals in both)
        pad = (hi - lo) * 0.025
        ax.set_xlim(lo - 9 * pad if lo else 0, hi + 9 * pad)
        ax.axvline(0, color=DIM, lw=0.8)
        for vals, offset, color in zip(both, (-0.17, 0.17), (COBALT, TEAL), strict=True):
            for i, v in enumerate(vals):
                y = i + offset
                ax.barh(y, v, height=0.27, color=color)
                txt = f"{v:+.2f}" if lo else f"{v:.2f}"
                ax.text(
                    v + (pad if v >= 0 else -pad),
                    y,
                    txt,
                    va="center",
                    ha="left" if v >= 0 else "right",
                    color=INK,
                    size=10.5,
                )
    for x, text, color in [
        (0.158, "Wait MLP with completion", COBALT),
        (0.426, "Fixed lead with completion", TEAL),
    ]:
        fig.text(x, 0.757, "■   " + text, size=12, color=color, weight="bold")
    return fig
