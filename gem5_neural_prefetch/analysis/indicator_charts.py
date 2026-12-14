"""Rebuild the discussion figures from the public tables, with no raw traces."""

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
from indicator_data import OUT, read
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, GREY, GRID = "#112e43", "#4c697b", "#d6e3e9"
BLUE, GREEN, PURPLE, AMBER, DARK = "#226eb1", "#007b6c", "#8351ab", "#c16a1d", "#153c55"
mpl.rcParams.update(
    {
        "text.color": INK,
        "font.family": "DejaVu Sans",
        "font.size": 12,
        **{"axes.spines." + k: False for k in ("top", "bottom", "left", "right")},
        "xtick.color": GREY,
        "ytick.color": INK,
        "axes.labelcolor": GREY,
        "pdf.fonttype": 42,
    }
)


def table(name):
    return read(OUT / (name + ".csv"))


def page(n, title, subtitle):
    f = plt.figure(figsize=(15.6, 8.65), facecolor="white")
    f.text(
        0.042,
        0.937,
        "GEM5    /    M12        •        THE PREFETCH INDICATOR",
        fontsize=11.4,
        weight="bold",
        color=GREEN,
    )
    f.text(0.955, 0.937, f"{n:02d}   /   08", ha="right", weight="bold", color=GREY)
    f.text(0.041, 0.858, title, size=23, weight="bold")
    f.text(0.043, 0.805, subtitle, color=GREY, size=13)
    return f


def sub(f, x, label):
    f.text(x, 0.711, label, size=14.5, weight="bold")


def finish(f, pdf, name, note, detail):
    f.add_artist(plt.Line2D([0.043, 0.955], [0.14, 0.14], transform=f.transFigure, color=GRID))
    f.text(0.043, 0.09, note, weight="bold", size=12.6)
    f.text(0.043, 0.045, detail, size=10.9, color=GREY)
    f.savefig(OUT / (name + ".png"), dpi=135)
    pdf.savefig(f)
    plt.close(f)


def axis(f, rect, grid="x"):
    a = f.add_axes(rect)
    a.set_axisbelow(True)
    a.grid(axis=grid, color=GRID, alpha=0.8)
    a.tick_params(length=0, pad=6)
    return a


def box(f, x, y, w, h, txt, subtxt, color):
    f.add_artist(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            transform=f.transFigure,
            edgecolor=color,
            facecolor=mpl.colors.to_rgba(color, 0.05),
            lw=1.4,
        )
    )
    f.text(x + 0.014, y + h - 0.038, txt, weight="bold", color=color, size=13.8, va="center")
    f.text(x + 0.014, y + h - 0.068, subtxt, size=11.4, va="top", linespacing=1.43)


def arrow(f, a, b, color=GREY):
    f.add_artist(
        FancyArrowPatch(
            a, b, arrowstyle="-|>", mutation_scale=14, lw=1.5, color=color, transform=f.transFigure
        )
    )


def schematic(pdf):
    f = page(
        1,
        "Which future gap can this event still help?",
        "Compact Design C keeps Stride and SPP running. The indicator scores an optional action at three points in time.",
    )
    for i, (name, detail, color) in enumerate(
        [
            ("C   Consumer commit", "PC, line, completed service\nCurrent Fast outcome", BLUE),
            ("P   Producer return", "Published relation, scalar\nElapsed service at return", GREEN),
            ("F   Conventional fill", "Producer page match\nFields in the returned line", PURPLE),
        ]
    ):
        y = 0.593 - 0.194 * i
        box(f, 0.048, y, 0.226, 0.139, name, detail, color)
        arrow(f, (0.281, y + 0.069), (0.339, 0.505 + (0.10 - i * 0.10)), color)
    box(
        f,
        0.347,
        0.407,
        0.296,
        0.325,
        "Indicator   /   depth-6 probe",
        "1   Read the linked consumer’s state\n     Gap history, intervals, service\n\n2   Compare integer features along\n     one learned path through the tree\n\n3   Read an 8-bit score from the leaf\n     Optional width uses two more bits",
        DARK,
    )
    box(
        f,
        0.347,
        0.205,
        0.296,
        0.139,
        "Delayed update at commit",
        "One update per cycle, eight FIFO slots\nOnly older completed updates are visible",
        AMBER,
    )
    arrow(f, (0.49, 0.354), (0.49, 0.398), AMBER)
    arrow(f, (0.65, 0.57), (0.699, 0.57))
    box(
        f,
        0.707,
        0.407,
        0.242,
        0.325,
        "Reserve or skip",
        "Below cutoff    Keep Fast alone\nAt or above      Request slots\n\nA    Signed offset at C\nB    Scalar transform at P\n       Field projection at F\n\n2 handoffs per 16 cycles incl. Fast",
        GREEN,
    )
    box(
        f,
        0.707,
        0.205,
        0.242,
        0.139,
        "Offline evaluation only",
        "Future gaps, address matches,\ndeadlines and demand stall weight",
        GREY,
    )
    arrow(f, (0.83, 0.397), (0.83, 0.354))
    finish(
        f,
        pdf,
        "indicator",
        "All three routes use the same learned gate. The experiment measures how often the gate opens and how often capacity remains.",
        "Weights stay frozen during replay. A reference decision takes 16 cycles, followed by address work, translation, handoff and service.",
    )


def timing(pdf):
    f = page(
        2,
        "The next gap can give the wrong answer",
        "480,000 held-out events sampled across eight later windows. 150,930 have a future Fast gap at the selected consumer PC.",
    )
    sub(f, 0.043, "Median lead and demand service   /   cycles")
    rows = [
        next(
            r
            for r in table("timing")
            if r["split"] == "time" and r["model"] == "all" and r["tap"] == t
        )
        for t in "CPF"
    ]
    a = axis(f, [0.134, 0.275, 0.327, 0.343])
    for i, (k, name, c) in enumerate(
        [("lead_median", "Lead", BLUE), ("service_median", "Service", AMBER)]
    ):
        v = [float(r[k]) for r in rows]
        a.bar_label(
            a.barh(np.arange(3) + (i - 0.5) * 0.31, v, height=0.28, label=name, color=c),
            padding=6,
            fmt="%.0f",
        )
    a.set_yticks(range(3), ["Commit", "Return", "Fill"])
    a.invert_yaxis()
    a.set_xlim(0, 240)
    a.legend(loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False, ncol=2)
    f.text(
        0.047,
        0.188,
        "The three paths also need 23, 24 and 34 cycles before service.",
        color=GREY,
        size=11.1,
    )
    sub(f, 0.535, "First-gap screen vs. any timely action")
    r = next(
        r
        for r in table("timing")
        if r["split"] == "time" and r["model"] == "all" and r["tap"] == "all"
    )
    passed, wrong, miss, tot = [
        int(r[k]) for k in ("feasible", "feasible_no_action", "infeasible_with_action", "gaps")
    ]
    for x, n in zip((0.727, 0.876), ("Action exists", "No action")):
        f.text(x, 0.629, n, ha="center", weight="bold", size=12)
    for y, n, pair in [
        (0.516, "In time", (passed - wrong, wrong)),
        (0.371, "Too late", (miss, tot - passed - miss)),
    ]:
        f.text(0.538, y, n, va="center", weight="bold")
        for x, v in zip((0.727, 0.876), pair):
            color = AMBER if v in (wrong, miss) else GREEN
            f.add_artist(
                plt.Rectangle(
                    (x - 0.071, y - 0.064),
                    0.142,
                    0.128,
                    transform=f.transFigure,
                    fc=mpl.colors.to_rgba(color, 0.115),
                )
            )
            f.text(x, y, f"{v:,}", ha="center", va="center", color=color, size=20, weight="bold")
    f.text(
        0.535,
        0.224,
        "A timely first gap may lack a legal address.\nA later gap can still be reachable from this event.",
        linespacing=1.45,
        size=12,
    )
    finish(
        f,
        pdf,
        "timing",
        "Even perfect first-gap timing would reject 42.2% of actionable events in this cohort. Of the events it accepts, 81.1% have no timely action.",
        "First-gap labels use the first linked PC. The address test covers all active compact routes. Medians do not describe the paired margin.",
    )


def inputs(pdf):
    f = page(
        3,
        "Which inputs and labels survive a change of algorithm?",
        "Mean within-window average precision for a timely contribution under observed demand service. Higher is better.",
    )
    p = {
        (r["model"], r["split"]): 100 * float(r["observed_ap"])
        for r in table("probes") + table("compact_probes")
        if r["model"] != "joint"
    }
    for i, (title, group) in enumerate(
        [
            (
                "Change inputs, hold the blended label",
                [
                    ("tap", "Trigger only"),
                    ("pc_tap", "Trigger + PC"),
                    ("full", "All 32 inputs"),
                    ("portable", "No raw PC or value"),
                    ("tiny", "13 inputs"),
                    ("tiny_notime", "13 minus clocks"),
                    ("timing", "Trigger + clocks"),
                ],
            ),
            (
                "Change label, hold the 28 inputs",
                [
                    ("gap", "Next gap"),
                    ("name", "Can name"),
                    ("fixed", "Timely at 128"),
                    ("observed", "Observed service"),
                    ("portable", "Blended"),
                    ("credit", "Shared credit"),
                    ("stall", "Stall weight"),
                ],
            ),
        ]
    ):
        sub(f, 0.044 + 0.485 * i, title)
        a = axis(f, [0.176 + 0.46 * i, 0.253, 0.277, 0.395])
        for j, (split, c, label) in enumerate(
            [("later", BLUE, "Later phase"), ("unseen", GREEN, "Unseen algorithm")]
        ):
            vals = [p[key, split] for key, _ in group]
            bars = a.barh(
                np.arange(len(group)) + (j - 0.5) * 0.36, vals, height=0.32, color=c, label=label
            )
            a.bar_label(bars, fmt="%.1f", padding=4, fontsize=10)
        a.set_yticks(range(len(group)), [title for _, title in group], fontsize=11.6)
        a.invert_yaxis()
        a.set_xlim(0, 26.5)
        a.set_xlabel("Average precision  ×  100")
        a.legend(
            loc="lower center", bbox_to_anchor=(0.46, 1.00), frameon=False, ncol=2, fontsize=10.8
        )
    finish(
        f,
        pdf,
        "inputs",
        "Raw PC transfers poorly. Clocks help the small input set. Discounting repeated chances improves the blended action label on both splits.",
        "All probes use depth 6 and byte scores. Each unseen fold excludes every graph for its test algorithm. The eight windows receive equal weight.",
    )


def get(gate, width=1, service=-1, delay=16, q=None, ii=4, queue=8, source="summary"):
    if q is None:
        cut = "compact_cutoffs" if source.startswith("compact_") else "cutoffs"
        q = next(
            r["cutoff"]
            for r in table(cut)
            if r["gate"] == gate.removesuffix("_one") and r["width"] == str(width)
        )
    match = [
        r
        for r in table(source)
        if r["gate"] == gate
        and r["width"] == str(width)
        and [int(r[k]) for k in ("service", "decision", "cutoff", "interval", "queue")]
        == [service, delay, int(q), ii, queue]
    ]
    assert len(match) == 1, (gate, width, service, q, source)
    return match[0]


def pct(r, num="packed", den="gaps"):
    return 100 * int(r[num]) / int(r[den]) if int(r[den]) else 0


def frontier(pdf):
    f = page(
        4,
        "A score cutoff buys different coverage in a new phase",
        "One output per launch. The same 28-input design and byte cutoffs are applied across all workloads.",
    )
    for i, (src, title) in enumerate(
        [
            ("calibration", "Earlier windows   /   out-of-fold"),
            ("summary", "Later windows   /   frozen weights"),
        ]
    ):
        sub(f, 0.044 + 0.475 * i, title)
        a = axis(f, [0.085 + 0.47 * i, 0.264, 0.385, 0.385], "both")
        for c, key, name in [
            (BLUE, "packed", "Ideal line choice"),
            (GREEN, "preset", "Fixed rule"),
        ]:
            pairs = []
            for q in (248, 224, 192, 160, 128, 96, 64, 32, 16, 8, 1):
                r = get("portable", q=q, source=src)
                x = int(r["reserved"]) / 1e6
                y = pct(r, key)
                pairs.append((x, y))
                if key == "packed" and q in (32, 16, 1):
                    a.annotate(
                        f"q = {q}",
                        (x, y),
                        xytext=(0, 10 if q != 1 else -21),
                        textcoords="offset points",
                        ha="center",
                        color=BLUE,
                        fontsize=10.2,
                    )
            a.plot(*zip(*pairs), color=c, marker="o", lw=2.5, ms=6, label=name)
        a.set(
            xlim=(-0.35, 20.5),
            ylim=(-0.7, 30),
            xlabel="Reserved outputs  /  millions",
            ylabel="Fast gaps reached  (%)",
        )
        a.set_xticks(range(0, 21, 4))
        a.legend(
            loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2, frameon=False, fontsize=10.5
        )
    finish(
        f,
        pdf,
        "frontier",
        "The early stall objective favors q = 1. The later curve peaks near q = 16. Choosing that peak now would use test outcomes.",
        "Observed demand service. Calibration weights both service screens equally. The fixed rule uses a stable direct step and the first distinct projection.",
    )


def width(pdf):
    f = page(
        5,
        "A wider launch can crowd out the next useful event",
        "Same joint score and cutoff. Each launch reserves all requested outputs, including empty and late ones. The queue holds eight.",
    )
    sub(f, 0.043, "Share of Fast gaps reached   /   %")
    a = axis(f, [0.138, 0.253, 0.337, 0.38])
    widths = [1, 2, 4, 8, "adaptive", "bytap"]
    names = ["One", "Two", "Four", "Eight", "Per event", "By trigger"]

    def at(w, s):
        return get("joint", w, s, q=1, source="compact_summary" if w == "bytap" else "summary")

    for j, (s, c, name) in enumerate([(128, BLUE, "128 cycles"), (-1, GREEN, "Observed service")]):
        v = [pct(at(w, s)) for w in widths]
        a.bar_label(
            a.barh(np.arange(6) + (j - 0.5) * 0.34, v, height=0.3, label=name, color=c),
            fmt="%.2f",
            padding=4,
            fontsize=10.4,
        )
    a.set_yticks(range(6), names)
    a.set_xlim(0, 22)
    a.invert_yaxis()
    a.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=2, fontsize=10.6)
    sub(f, 0.537, "What happens to selected events?   /   %")
    a = axis(f, [0.633, 0.253, 0.315, 0.38])
    start = np.zeros(6)
    for k, c, name in [
        ("accepted", GREEN, "Launch"),
        ("blocked_interval", "#99bace", "Interval"),
        ("blocked_queue", AMBER, "Queue"),
    ]:
        v = np.array([pct(at(w, -1), k, "selected") for w in widths])
        a.barh(np.arange(6), v, left=start, color=c, label=name, height=0.62)
        for i, z in enumerate(v):
            if z >= 9:
                a.text(
                    start[i] + z / 2,
                    i,
                    f"{z:.0f}",
                    ha="center",
                    va="center",
                    color=INK if k == "blocked_interval" else "white",
                    weight="bold",
                    size=11,
                )
        start += v
    a.set_yticks(range(6), names)
    a.invert_yaxis()
    a.set_xlim(0, 100)
    a.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        frameon=False,
        ncol=3,
        fontsize=10.4,
        columnspacing=1,
    )
    finish(
        f,
        pdf,
        "width",
        "A single slot outperforms four on both timing screens. Predicting target count per event gives nearly the same reach as one slot.",
        "Per-event widths use a joint tree. The by-trigger control learns the rounded mean capped count among positive training events at each tap.",
    )


def latency(pdf):
    f = page(
        6,
        "How much history and decision time can we afford?",
        "Change one resource at a time. The tree is retrained for each configuration. The decision sweep keeps exactly the same scores.",
    )
    sub(f, 0.043, "Tagged state   /   mean action AP × 100")
    a = axis(f, [0.091, 0.26, 0.367, 0.36], "y")
    probes = table("probes")
    states = ["state_8", "state_16", "portable", "state_64"]
    costs = [
        int(next(r for r in table("hardware") if r["model"] == k)["total_bytes"]) for k in states
    ]
    for j, (split, c, name) in enumerate(
        [("later", BLUE, "Later phase"), ("unseen", GREEN, "Unseen algorithm")]
    ):
        v = [
            100
            * float(
                next(r for r in probes if r["model"] == k and r["split"] == split)["observed_ap"]
            )
            for k in states
        ]
        a.bar_label(
            a.bar(np.arange(4) + (j - 0.5) * 0.365, v, width=0.33, color=c, label=name),
            fmt="%.1f",
            padding=3,
            fontsize=10.7,
        )
    a.set_xticks(range(4), [f"{n} tags\n{b:,} B" for n, b in zip([8, 16, 32, 64], costs)])
    a.set_ylim(0, 22)
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=10.7)
    sub(f, 0.533, "Decision latency   /   Fast gaps reached (%)")
    a = axis(f, [0.565, 0.26, 0.372, 0.36], "both")
    ds = [4, 8, 16, 32, 64]
    for i, (k, c, name) in enumerate(
        [("packed", BLUE, "Ideal line choice"), ("preset", GREEN, "Fixed rule")]
    ):
        ys = [pct(get("portable", delay=d), k) for d in ds]
        a.plot(range(5), ys, color=c, label=name, lw=2.6, marker="o", ms=7)
        for x, y in enumerate(ys):
            a.text(x, y + 0.57, f"{y:.2f}", ha="center", color=c, size=11)
    a.set_xticks(range(5), ds)
    a.set(xlim=(-0.33, 4.33), ylim=(4, 16), xlabel="Decision cycles")
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=10.7)
    finish(
        f,
        pdf,
        "latency",
        "Thirty-two tags give the highest later-phase AP, while 64 transfer better. Longer decisions lose useful launches as well as lead time.",
        "Observed service, 28 inputs, K = 1. Logical bytes include the compact M11 engine, a single query port and tracking buffers. No timing closure.",
    )


def tapwidth(pdf):
    f = page(
        7,
        "More slots help most at a conventional fill",
        "One query port, 16 decision cycles and observed demand service. Matched admissions charge failed predictions and unused slots.",
    )
    sub(f, 0.043, "Widen one trigger   /   % of gaps reached")
    a = axis(f, [0.088, 0.27, 0.37, 0.34], "y")

    def lookup(rows, gate, lane, mode):
        r = next(
            r
            for r in rows
            if r["gate"] == gate
            and r["lanes"] == lane
            and r["decision"] == "16"
            and r["service"] == "-1"
            and r["choice"] == mode
        )
        return (int(r["gained"]) + int(r["common"])) * 100 / int(r["gaps"])

    data = table("paired")
    for name, t, c in [("Commit", "C", BLUE), ("Return", "P", GREEN), ("Fill", "F", PURPLE)]:
        ys = [lookup(data, "credit", lane, "preset") for lane in ["-", t + "2", t + "4", t + "8"]]
        a.plot(range(4), ys, marker="o", color=c, lw=2.8, ms=8, label=name)
        for x, y in enumerate(ys):
            if not x and t != "F":
                continue
            off = 0.49 if t == "F" else -0.88 if t == "P" else 0.34
            a.text(x, y + off, f"{y:.2f}", color=c, ha="center", size=10.6)
    a.set_xticks(range(4), [1, 2, 4, 8])
    a.set(xlim=(-0.32, 3.31), ylim=(1, 12.7), xlabel="Slots at one trigger, one slot elsewhere")
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.04), frameon=False, ncol=3, fontsize=10.6)
    sub(f, 0.516, "Same width for every gate   /   % of gaps reached")
    a = axis(f, [0.638, 0.27, 0.302, 0.34])
    data = table("same_paired")
    keys = ["all", "react", "gap", "credit", "lean_credit"]
    for j, (name, mode, c) in enumerate(
        [("Fixed rule", "preset", GREEN), ("Ideal line choice", "packed", BLUE)]
    ):
        vals = [lookup(data, k, "F4", mode) for k in keys]
        a.bar_label(
            a.barh(np.arange(5) + (j - 0.5) * 0.34, vals, height=0.30, color=c, label=name),
            fmt="%.2f",
            padding=4,
            size=10.4,
        )
    a.set_yticks(
        range(5), ["No filter", "Reactive", "Future gap", "Shared credit", "Lean credit"], size=11
    )
    a.invert_yaxis()
    a.set_xlim(0, 21.5)
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.04), ncol=2, frameon=False, fontsize=10.6)
    finish(
        f,
        pdf,
        "by_trigger",
        "The left sweep holds the shared-credit gate fixed. The right panel gives every gate one slot at commit and return, four at fill.",
        "Later phases, 7,036,964 Fast gaps. Earlier out-of-fold stall weight favors this width pattern among the common options. Fixed-trace replay only.",
    )


def workloads(pdf):
    f = page(
        8,
        "PageRank accounts for 97% of the net gain",
        "Shared-credit gate vs. no filter. Both use one port and 1 / 1 / 4 slots at commit, return and fill. Service follows each recorded demand.",
    )
    sub(f, 0.043, "Changes to whole loads with fixed address rules")
    rows = [
        r
        for r in table("same_paired_windows")
        if r["gate"] == "credit"
        and r["decision"] == "16"
        and r["service"] == "-1"
        and r["choice"] == "preset"
    ]
    for x, k in zip([0.049, 0.292, 0.376, 0.47], ["Later window", "Gained", "Lost", "Net"]):
        f.text(x, 0.643, k, color=GREY, ha="left" if x < 0.1 else "right", weight="bold", size=11.5)
    for i, r in enumerate(rows):
        _, kernel, graph, *_ = r["window"].split("_")
        name = ("PageRank" if kernel == "pr" else kernel.upper()) + " / " + graph
        gain, loss = int(r["gained"]), int(r["lost"])
        y = 0.586 - 0.052 * i
        if kernel == "pr":
            f.add_artist(
                plt.Rectangle(
                    (0.043, y - 0.016), 0.436, 0.047, transform=f.transFigure, fc="#e8f4f0"
                )
            )
        f.text(0.049, y, name, weight="bold" if kernel == "pr" else "normal", size=11.7)
        for x, v in zip([0.292, 0.376], [gain, loss]):
            f.text(x, y, f"{v:,}", ha="right", size=11.8)
        f.text(
            0.47,
            y,
            f"{gain - loss:+,}",
            ha="right",
            size=11.8,
            weight="bold",
            color=GREEN if gain >= loss else AMBER,
        )
    sub(f, 0.53, "Useful fragments by route   /   thousands")
    a = axis(f, [0.612, 0.268, 0.326, 0.355])
    for j, (mode, c, name) in enumerate(
        [("preset", GREEN, "Fixed rule"), ("packed", BLUE, "Ideal line choice")]
    ):
        r = next(
            r
            for r in table("same_paired")
            if r["gate"] == "credit"
            and r["decision"] == "16"
            and r["service"] == "-1"
            and r["choice"] == mode
        )
        v = [int(r["fragments_" + t]) / 1000 for t in "CPF"]
        bars = a.barh(np.arange(3) + (j - 0.5) * 0.34, v, height=0.3, label=name, color=c)
        a.bar_label(
            bars, labels=[f"{x:.2f}" if x < 1 else f"{x:.1f}" for x in v], padding=4, fontsize=11
        )
    a.set_yticks(range(3), ["Commit", "Return", "Fill"])
    a.invert_yaxis()
    a.set_xlim(0, 680)
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=10.8)
    finish(
        f,
        pdf,
        "workloads",
        "Across eight windows the gate gains 145,322 loads and loses 43,762. Excluding PageRank leaves a net gain of 2,745.",
        "The two panels use different units. A split load can need two fragments. Address assignment occurs after identical reservations in the right panel.",
    )


if __name__ == "__main__":
    with PdfPages(OUT / "Indicator.pdf") as pdf:
        for chart in (schematic, timing, inputs, frontier, width, latency, tapwidth, workloads):
            chart(pdf)
