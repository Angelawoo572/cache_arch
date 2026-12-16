"""Build the figures from the published gate, wait and address tables."""

import numpy as np
from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, pane, plt, sheet
from list_charts import PURPLE, label
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from route_trials import OUT, load, read


def table(name):
    return read(OUT / (name + ".csv"))


def records(scope):
    return {
        r["arm"]: r
        for r in table("summary" if not scope.startswith("gap_") else "windows")
        if r["scope"] == scope
    }


def value(r, k):
    return float(r.get(k) or 0)


def save(fig, book, name):
    fig.texts[0].set_text("GEM5    /    NEURAL PREFETCHING")
    for t in fig.texts:
        box = t.get_window_extent(fig.canvas.get_renderer())
        assert box.x0 > 0 and box.x1 < fig.bbox.xmax, t.get_text()
    fig.savefig(OUT / (name + ".png"), dpi=144)
    if book:
        book.savefig(fig)
    plt.close(fig)


def design(book):
    fig = sheet(
        "01   /   ONLINE INFERENCE",
        "One local prediction and one shared producer read",
        "Every load can update history. A gate can decline a request without losing the evidence needed to make the next prediction.",
        "Only published observations enter the networks. The memory response supplies the real field value. Offline targets never enter this path.",
    )
    ax = fig.add_axes([0.035, 0.14, 0.93, 0.61])
    ax.set(xlim=(0, 100), ylim=(0, 50))
    ax.axis("off")

    def box(x, y, w, h, title, body, c):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=.08,rounding_size=.55", ec=c, fc=c + "09", lw=1.25
            )
        )
        ax.text(x + 1, y + h - 1.45, title, va="top", weight="bold", size=11.6, color=c)
        ax.text(x + 1, y + h - 4.1, body, va="top", size=10.5, color=INK, linespacing=1.3)

    def link(x, y, u, v, c=DIM):
        ax.add_patch(
            FancyArrowPatch((x, y), (u, v), arrowstyle="-|>", mutation_scale=12, lw=1.35, color=c)
        )

    box(1, 39, 24, 10, "Load commit", "PC, address, service, value\nMiss, late or first use", INK)
    box(
        29,
        39,
        40,
        10,
        "Delayed feedback by PC",
        "Track Fast outcomes and B uses separately.\nKeep distance evidence even after a decline.",
        TEAL,
    )
    box(73, 39, 26, 10, "Fast always runs", "Stride + SPP\nFeed back hit timing", INK)
    link(25, 44, 29, 44)
    box(
        1,
        23,
        24,
        12,
        "Local Indicator",
        "MLP   12 → 8 → 1\nRecent need, byte step,\nspatial evidence and B uses",
        COBALT,
    )
    box(
        1,
        7,
        24,
        12,
        "A   ·   Nearby lines",
        "CNN across eight distance bins\nOptional attention over history\nReturn zero to four addresses",
        COBALT,
    )
    box(
        29,
        23,
        20,
        12,
        "B   ·   Relations",
        "Cross-attention links\nproducer and consumer.\nKeep two descriptors.",
        PURPLE,
    )
    box(
        53,
        23,
        19,
        12,
        "Root Indicator",
        "MLP   12 → 8 → 6\nReuse or score with\nfirst or maximum need",
        PURPLE,
    )
    box(
        76,
        23,
        23,
        12,
        "Read one root",
        "Advance the producer.\nTranslate, fetch if needed,\nthen read the actual field.",
        PURPLE,
    )
    box(
        29,
        7,
        26,
        12,
        "Consumer gate option",
        "One MLP   15 → 8 → 1 per edge\nScore while the field returns.\nMask each sibling separately.",
        PURPLE,
    )
    box(
        59,
        7,
        40,
        12,
        "B   ·   Concrete child addresses",
        "Wait for both field and mask, then apply\neach enabled transform. Merge same-line\naddresses and preserve both continuations.",
        PURPLE,
    )
    link(13, 39, 13, 35)
    link(39, 39, 39, 35)
    link(62, 39, 62, 35)
    link(13, 23, 13, 19, COBALT)
    link(49, 29, 53, 29)
    link(72, 29, 76, 29)
    link(87, 23, 87, 19, PURPLE)
    link(55, 13, 59, 13, PURPLE)
    ax.plot([62, 62, 42], [23, 21, 21], color=PURPLE, lw=1.2)
    link(42, 21, 42, 19, PURPLE)
    ax.plot([13, 13, 82, 82], [7, 5, 5, 7], color=TEAL, lw=1.2)
    link(48, 5, 48, 3, TEAL)
    ax.text(
        48,
        1.3,
        "Shared L2 issuer    /    translation, queue and MSHR checks    /    feedback on use",
        weight="bold",
        color=TEAL,
        ha="center",
        va="center",
        size=12,
    )
    save(fig, book, "architecture")


def points(ax, values, colors, suffix="", fmt=".2f", error=None):
    y = np.arange(len(values))
    err = np.zeros(len(values)) if error is None else np.asarray(error)
    vs = np.asarray(values)
    lo = min(0, float((vs - err).min()))
    hi = max(0, float((vs + err).max()))
    span = max(0.001, hi - lo)
    ax.axvline(0, color=GRID, lw=1.3)
    ax.barh(y, vs, color=colors, height=0.48)
    if error is not None:
        ax.errorbar(vs, y, xerr=err, fmt="none", ecolor=INK, lw=1.3, capsize=3)
    for i, v in enumerate(values):
        ax.text(
            max(0, v + err[i]) + span * 0.035,
            i,
            format(v, fmt) + suffix,
            color=colors[i],
            va="center",
            size=10.9,
            weight="bold",
        )
    ax.set_xlim(lo - 0.04 * span if lo < 0 else 0, hi + 0.35 * span)


def panes(f, titles, units, labels):
    for i, (t, u) in enumerate(zip(titles, units, strict=True)):
        yield pane(f, 0.16 + i * 0.275, 0.242, t, u, labels if i == 0 else [""] * len(labels))


def startup(book):
    f = sheet(
        "02   /   ONLINE STATE",
        "A gate can prevent its own evidence from accumulating",
        "The same frozen weights see very different inputs when only accepted queries leave a distance anchor.",
        "Eight early windows, seed 811. All three corrected controls pay for the decision before updating the bank. A rejected query cannot issue a line.",
    )
    names = ["Prior Indicator", "No observation", "Only if empty", "After any decline"]
    by = []
    p = load("observation.json")["settings"]
    price = p["local"]
    parent = "max" if p["pool"] else "first"
    # FIFO-only control uses the first, tied initial cutoff.
    for phase, arm in [
        ("gate", parent + "_legacy"),
        ("watch", "fifo"),
        ("watch", "empty_" + price),
        ("watch", "always_" + price),
    ]:
        r = [x for x in table(phase) if x["arm"] == arm]
        assert len(r) == 8
        by.append(
            [
                sum(value(x, "learned_" + k) for x in r) / 1e6
                for k in ("observed_declines", "a_evaluated", "local_sent")
            ]
        )
    axes = panes(
        f,
        ["Declines recorded", "CNN evaluations", "Local packets issued"],
        ["Million observations", "Million evaluations", "Million packets"],
        names,
    )
    for i, ax in enumerate(axes):
        points(ax, [r[i] for r in by], [DIM, AMBER, COBALT, TEAL], fmt=".3f")
    save(f, book, "startup")


def metrics(book):
    f = sheet(
        "03   /   SUPPLEMENTAL REQUESTS",
        "Did the address help a demand, and did it arrive first?",
        "Accuracy and timeliness use supplemental packets. Coverage measures private first uses on the same Fast gaps across executions.",
        "Accuracy = timely first uses / issues.    Timeliness = timely / (timely + late).    Gap coverage = recovered Fast gaps / all Fast gaps.",
    )
    d = records("all")
    pairs = [
        ("conventional", "D32"),
        ("original", "Prior neural"),
        ("b_only", "Prior B only"),
        ("new_b", "New B only"),
        ("pooled_root", "Selected root"),
        ("neural_child", "Separate gates"),
    ]
    if "attention" in d:
        pairs += [("attention", "Attention A"), ("lean_attention", "Smaller gate + A")]
    axes = panes(
        f,
        ["Useful accuracy", "Timeliness", "Fast gaps now timely"],
        ["% of issues", "% of demand matches", "% of gaps"],
        [v for _, v in pairs],
    )
    for k, ax in zip(("accuracy", "timeliness", "gap_coverage"), axes, strict=True):
        points(
            ax,
            [value(d[a], k) for a, _ in pairs],
            [INK, DIM, DIM, PURPLE, COBALT, TEAL, AMBER, PURPLE][: len(pairs)],
            fmt=".1f",
            suffix="%",
        )
    save(f, book, "quality")


def performance(book):
    f = sheet(
        "04   /   FIXED WORK",
        "Where does the selected prefetcher gain IPC?",
        "The early winner compares need across consumers, keeps every granted edge and uses the spatial CNN. Whiskers show one seed standard deviation.",
        "Five training seeds per neural arm. D32 and Fast are deterministic. The all-window row uses a geometric mean within each seed.",
    )
    ws = ["all"] + list(dict.fromkeys(x["scope"] for x in table("windows")))
    d = [records(w)["pooled_root"] for w in ws]
    axes = panes(
        f,
        ["Compared with Fast", "Compared with D32", "Compared with prior ML"],
        ["IPC change (%)"] * 3,
        [label(w) for w in ws],
    )
    for ax, k in zip(axes, ("ipc_vs_fast", "ipc_vs_conventional", "ipc_vs_original"), strict=True):
        points(
            ax,
            [value(r, k) for r in d],
            [INK] + [TEAL if value(r, k) > 0 else AMBER for r in d[1:]],
            fmt="+.2f" if k == "ipc_vs_original" else "+.1f",
            error=[value(r, k + "_sd") for r in d],
        )
    save(f, book, "ipc")


def overlap(book, arm="pooled_root"):
    caption = "Prior neural" if arm == "original" else "Selected ML"
    f = sheet(
        "05   /   OUT-OF-ORDER EXECUTION",
        "How much waiting moved when these same loads ran again?",
        caption
        + " and D32. Split Fast gaps by which execution supplied a timely private first use. Follow those loads in all three runs.",
        "Head wait uses the previous retirement as a proxy. Each group can change the schedule for other loads. The fixed-work cycle count captures the whole program.",
    )
    row = {r["cohort"]: r for r in table("wait") if r["scope"] == "all" and r["arm"] == arm}
    groups = ["arm_only", "d32_only", "both", "neither"]
    labels = ["Only neural", "Only D32", "Both", "Neither"]
    a = pane(f, 0.146, 0.25, "How many loads?", "Fast gaps (millions)", labels)
    points(a, [value(row[k], "loads") / 1e6 for k in groups], [COBALT, AMBER, PURPLE, DIM])
    b = pane(
        f, 0.47, 0.47, "Wait per load in each execution", "Mean cycles per load", [""] * len(groups)
    )
    high = 0
    for j, (k, c, name) in enumerate(
        [("fast", DIM, "Fast"), ("d32", AMBER, "D32"), ("arm", COBALT, caption)]
    ):
        vs = [value(row[g], k + "_per_load") for g in groups]
        y = np.arange(len(groups)) + (j - 1) * 0.215
        b.barh(y, vs, color=c, label=name, height=0.18)
        high = max(high, max(vs))
        for i, v in enumerate(vs):
            b.text(v + 1, y[i], f"{v:.1f}", va="center", fontsize=10.4, color=c)
    b.set_xlim(0, high * 1.15)
    b.legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 1.02), frameon=False, fontsize=10)
    save(f, book, "prior_wait" if arm == "original" else "wait")


def parallel(book):
    f = sheet(
        "06   /   MEMORY-LEVEL PARALLELISM",
        "Overlap changes the relationship between coverage and CPU time",
        "How many demand L2 misses overlap under Fast? How much wait and total time change when the neural design replaces D32?",
        "Negative cycle deltas favor ML. Miss concurrency includes only retiring loads with a measured L2 miss, averaged while at least one is outstanding.",
    )
    ws = list(dict.fromkeys(r["scope"] for r in table("windows")))
    d = [records(w) for w in ws]
    axes = list(
        panes(
            f,
            ["Concurrent misses", "Change in load wait", "Change in CPU time"],
            ["Fast, while busy", "Million cycles vs. D32", "Million cycles vs. D32"],
            [label(w) for w in ws],
        )
    )
    points(axes[0], [value(r["fast"], "mlp") for r in d], [COBALT] * len(ws))
    for ax, k in zip(axes[1:], ("wait_vs_conventional", "cycles_vs_conventional"), strict=True):
        vs = [value(r["pooled_root"], k) / 1e6 for r in d]
        points(ax, vs, [TEAL if v < 0 else AMBER for v in vs], fmt="+.1f")
    save(f, book, "parallel")


def attribution(book):
    f = sheet(
        "07   /   PAIRED CONTROLS",
        "What changes when a gate computes, declines or issues?",
        "Each row compares two complete executions. Masks can change the mix of later demands, feedback and available arithmetic slots.",
        "Whiskers show one standard deviation across five paired seeds. Positive bars indicate an IPC gain. These effects do not add linearly.",
    )
    tests = [
        ("fresh local gate", "Local decision"),
        ("pool root need", "Pool root evidence"),
        ("charge for scoring every child", "Pay for mask"),
        ("apply child scores", "Use mask"),
        ("split credit with new gates", "Split A feedback"),
        ("enable new local packets", "Enable A packets"),
        ("enable all of new A", "Enable A path"),
        ("omit one program from both gates", "Omit algorithm"),
    ]
    axes = panes(
        f,
        ["Eight windows", "Excluding BC", "Excluding PageRank"],
        ["IPC change (%)"] * 3,
        [title for _, title in tests],
    )
    rows = {(r["scope"], r["change"]): r for r in table("effects")}
    for ax, scope in zip(axes, ("all", "no_bc", "no_pr"), strict=True):
        vs = [value(rows[scope, k], "ipc") for k, _ in tests]
        points(
            ax,
            vs,
            [TEAL if v > 0 else AMBER for v in vs],
            fmt="+.2f",
            error=[value(rows[scope, k], "ipc_sd") for k, _ in tests],
        )
    save(f, book, "effects")


def attention(book):
    f = sheet(
        "08   /   ADDRESS PREDICTION",
        "What does content-based attention buy over simpler history?",
        "Fixed opportunities on the logged stream. Each family uses early-fitted cutoffs. The middle comparison fixes the number of proposals in each later window.",
        "These are offline target counts. Gem5 separately charges contention, translation, mask completion and packet handoff.",
    )
    items = {r["family"]: r for r in table("attention/summary") if r["window"] == "all"}
    names = ["cnn", "mean", "relative", "attention1", "attention2"]
    axes = panes(
        f,
        ["Timely targets", "Equal proposals", "Address latency"],
        ["Distinct loads", "Distinct loads", "Cycles per query"],
        ["Spatial CNN", "Mean history", "Age weights", "One head", "Two heads"],
    )
    for ax, k in zip(axes, ["targets", "equal_count", "latency"], strict=True):
        points(
            ax,
            [value(items[name], k) for name in names],
            [DIM, AMBER, TEAL, COBALT, PURPLE],
            fmt=".0f",
        )
    save(f, book, "attention")


def root_case(book):
    f = sheet(
        "09   /   TWO CONSUMERS IN BC",
        "Does the second consumer get a chance to justify the root?",
        "Keep the new local gate. Change only which consumer need enters the root MLP. Each row follows one training seed on BC Kron.",
        "The producer at 0x4043e1 supplies an index to two arrays. Counting a grant does not require the root or its children to miss in cache.",
    )
    records0 = [r for r in table("held") if "_bc_" in r["window"]]
    sites = [r for r in table("held_sites") if "_bc_" in r["window"]]
    seeds = sorted(set(r["seed"] for r in records0), key=int)
    pcs = sorted(
        {
            r["consumer_pc"]
            for r in read(OUT.parent / "fanout/site.csv")
            if "_bc_" in r["window"] and int(r["rank"]) <= 2
        }
    )
    by = {(r["seed"], r["arm"]): r for r in records0}
    hits = {(r["seed"], r["arm"], r["pc"]): float(r["timely"]) for r in sites}
    axes = list(
        panes(
            f,
            ["Shared root grants", "Timely loads at " + pcs[0], "Timely loads at " + pcs[1]],
            ["% of scored lists", "Thousands", "Thousands"],
            seeds,
        )
    )
    for i, ax in enumerate(axes):
        high = 0
        for j, (arm, label0, c) in enumerate(
            (("local_gate", "First consumer", DIM), ("pooled_root", "Maximum need", TEAL))
        ):
            vs = [
                100
                * value(by[s, arm], "learned_list_granted")
                / value(by[s, arm], "learned_list_scored")
                if i == 0
                else hits[s, arm, pcs[i - 1]] / 1000
                for s in seeds
            ]
            high = max(high, max(vs))
            y = np.arange(len(seeds)) + (j - 0.5) * 0.32
            ax.barh(y, vs, color=c, label=label0, height=0.275)
            for t, v in zip(y, vs, strict=True):
                ax.annotate(
                    f"{v:.1f}",
                    (v, t),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    color=c,
                    fontsize=10.1,
                )
        ax.set_xlim(0, high * 1.24)
    f.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.939, 0.803),
        frameon=False,
        ncol=2,
        fontsize=10.2,
    )
    save(f, book, "bc")


def live_attention(book):
    f = sheet(
        "10   /   ONLINE ADDRESS TIMING",
        "Can a better distance prediction pay for the extra cycles?",
        "The charged CNN keeps its own fit and cutoff while paying for the selected attention schedule. Both models follow live feedback.",
        "The fourth row combines the second and third changes. Negative cycle deltas indicate less waiting. Bars show one seed standard deviation.",
    )
    changes = [
        ("refit spatial CNN at matched deadlines", "Refit CNN"),
        ("charge CNN for attention latency", "Charge extra work"),
        ("compare refitted heads at matched runtime cost", "Matched cost"),
        ("net effect of temporal attention", "Net vs. refit CNN"),
        ("swap to the smaller gate before attention", "Smaller gate"),
        ("attention behind the smaller gate", "Smaller gate, net"),
        ("replace A under the selected root gate", "Selected root, net"),
    ]
    d = {r["change"]: r for r in table("effects") if r["scope"] == "all"}
    axes = panes(
        f,
        ["IPC", "Change in timely loads", "Change in load wait"],
        ["Paired change (%)", "Thousands", "Million cycles"],
        [name for _, name in changes],
    )
    for ax, (key, scale) in zip(
        axes, (("ipc", 1), ("net", 1000), ("load_wait_roi_cycles", 1e6)), strict=True
    ):
        vs = [value(d[k], key) / scale for k, _ in changes]
        err = [value(d[k], key + "_sd") / scale for k, _ in changes]
        points(
            ax,
            vs,
            [TEAL if (v < 0) == (scale == 1e6) else AMBER for v in vs],
            fmt="+.2f",
            error=err,
        )
    save(f, book, "online_attention")


def residual_wait(book):
    f = sheet(
        "11   /   WAIT ACCOUNTING",
        "What changes even when neither prefetcher is timely?",
        "Positive numbers mean more load wait with the selected ML design. Each entry compares the same committed loads across the two executions.",
        "Late means a demand met a prefetch in flight. Other includes unmarked hits. Differences can reflect earlier partial service or changes elsewhere in the execution.",
    )
    rows = {
        r["cohort"]: r for r in table("wait") if r["arm"] == "pooled_root" and r["scope"] == "all"
    }
    names = ["arm_only", "d32_only", "both", "neither", "outside"]
    labels = [
        "Only ML timely",
        "Only D32 timely",
        "Both timely",
        "Neither timely",
        "Outside Fast gaps",
        "All loads",
    ]
    ax = pane(f, 0.151, 0.347, "Wait change by cohort", "Million cycles vs. D32", labels)
    vs = [value(rows[k], "vs_d32_cycles") / 1e6 for k in names]
    points(ax, vs + [sum(vs)], [TEAL if v < 0 else AMBER for v in vs] + [INK], fmt="+.2f")
    heat = {
        (r["d32"], r["ml"]): value(r, "difference") / 1e6
        for r in table("wait_outcomes")
        if r["scope"] == "all"
    }
    cols = ["late", "miss", "other"]
    mat = np.array([[heat[x, y] for y in cols] for x in cols])
    assert abs(mat.sum() - vs[3]) < 1e-5
    a = f.add_axes([0.62, 0.222, 0.33, 0.465])
    a.set_title("Inside the neither-timely group", loc="left", size=14, weight="bold", pad=18)
    a.set(xlim=(0, 3), ylim=(3, 0))
    a.set_xticks(np.arange(3) + 0.5, [k.title() for k in cols])
    a.set_yticks(np.arange(3) + 0.5, [k.title() for k in cols])
    a.tick_params(length=0, pad=8)
    a.set_xlabel("ML outcome", labelpad=9)
    a.set_ylabel("D32 outcome", labelpad=12)
    for (i, j), v in np.ndenumerate(mat):
        c = AMBER if v > 0 else TEAL
        a.add_patch(
            plt.Rectangle(
                (j + 0.01, i + 0.01),
                0.98,
                0.98,
                facecolor=c,
                alpha=0.05 + 0.42 * abs(v) / np.max(abs(mat)),
            )
        )
        a.text(
            j + 0.5,
            i + 0.5,
            f"{v:+.2f} M",
            ha="center",
            va="center",
            weight="bold",
            size=13,
            color=INK,
        )
    save(f, book, "untimely")


def reach(book):
    f = sheet(
        "12   /   LOCAL ADDRESS RANGE",
        "Could a perfect local ranker reach the gaps only D32 covers?",
        "Try every committed load in the 1,024 cycles before demand on the Fast timeline. Allow any of the next 32 lines, even across PCs.",
        "The last column allows 24 cycles for dispatch and the target’s Fast service time. This diagnostic ignores eligibility, ranking and contention.",
    )
    d = [
        r
        for r in table("span")
        if r["cohort"] == "d32_only" and r["pc"] == "all" and r["scope"] != "all"
    ]
    d.sort(key=lambda r: r["scope"])
    axes = panes(
        f,
        ["Only D32 timely", "In range before issue", "With time to arrive"],
        ["Thousands of loads", "% of valid targets", "% of valid targets"],
        [label(r["scope"]) for r in d],
    )
    axes = list(axes)
    points(axes[0], [value(r, "loads") / 1e3 for r in d], [INK] * len(d), fmt=",.1f")
    for ax, name, c in zip(axes[1:], ("forward", "local"), (COBALT, TEAL), strict=True):
        points(
            ax,
            [100 * value(r, name) / value(r, "valid") for r in d],
            [c] * len(d),
            fmt=".2f",
            suffix="%",
        )
    save(f, book, "reach")


def main():
    with PdfPages(OUT / "Routing-and-Wait.pdf") as book:
        for page in (design, startup, metrics, performance, overlap, parallel, attribution):
            page(book)
        if (OUT / "attention/summary.csv").exists():
            attention(book)
        root_case(book)
        if "attention" in records("all"):
            live_attention(book)
        if (OUT / "wait_outcomes.csv").exists():
            residual_wait(book)
        if (OUT / "span.csv").exists():
            reach(book)
        if (OUT / "lead_summary.csv").exists():
            from route_lead_results import lead

            lead(book)
        if (OUT / "position_summary.csv").exists():
            from route_position_charts import positions

            positions(book)
        if (OUT / "adaptive_summary.csv").exists():
            from route_adaptive_charts import adaptive

            adaptive(book)
            if (OUT / "scorecard.csv").exists():
                from route_review_charts import pipeline, scorecard

                save(pipeline(), book, "producer_path")
                save(scorecard(), book, "scorecard")
                if (OUT / "capacity_summary.csv").exists():
                    from route_review_charts import capacity, retirement

                    save(capacity(), book, "capacity")
                    save(retirement(), book, "retirement")
        overlap(None, "original")


if __name__ == "__main__":
    main()
