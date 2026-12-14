"""English discussion figures. Read only the published result tables."""

import matplotlib as mpl

mpl.use("Agg")
from statistics import mean, stdev

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from neural_report import MODELS, OUT, only, per_seed, ranks, reach, table

INK = "#132e42"
DIM = "#486779"
GRID = "#d6e3e8"
TEAL = "#007868"
BLUE = "#2467b1"
GOLD = "#b26017"
VIOLET = "#7751a5"
COL = {
    "tree": INK,
    "mlp": TEAL,
    "tcn": BLUE,
    "shuffled": GOLD,
    "all": DIM,
    "credit": VIOLET,
    "gap": "#965180",
}
LABEL = {
    "tree": "Dual tree",
    "mlp": "MLP",
    "tcn": "Ordered TCN",
    "shuffled": "Shuffled TCN",
    "gap": "Gap tree",
    "credit": "Credit tree",
    "all": "No filter",
}
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "text.color": INK,
        "xtick.color": DIM,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        "axes.labelcolor": DIM,
        **{"axes.spines." + k: False for k in ("top", "left", "right", "bottom")},
    }
)


def page(i, title, caption):
    f = plt.figure(figsize=(15.6, 8.65), facecolor="white")
    f.text(
        0.043,
        0.937,
        "GEM5    /    NEURAL INDICATOR     •     STRIDE + SPP",
        size=11,
        color=TEAL,
        weight="bold",
    )
    f.text(0.957, 0.937, f"{i:02d}    /    08", ha="right", weight="bold", color=DIM, size=11)
    f.text(0.041, 0.858, title, size=23, weight="bold")
    f.text(0.043, 0.804, caption, size=13, color=DIM)
    return f


def finish(f, pdf, filename, lead, note):
    f.add_artist(plt.Line2D([0.043, 0.957], [0.144, 0.144], transform=f.transFigure, color=GRID))
    f.text(0.043, 0.091, lead, size=12.7, weight="bold")
    f.text(0.043, 0.045, note, size=10.8, color=DIM)
    f.savefig(OUT / (filename + ".png"), dpi=130)
    pdf.savefig(f)
    plt.close(f)


def panel(f, xywh, title, axis="x"):
    a = f.add_axes(xywh)
    a.set_title(title, fontsize=14, loc="left", color=INK, pad=16, weight="bold")
    a.grid(axis=axis, c=GRID, alpha=0.8)
    a.set_axisbelow(True)
    a.tick_params(length=0, pad=7, labelsize=11)
    return a


def architecture(pdf):
    f = page(
        1,
        "When should a supplemental prefetch start?",
        "Fast runs continuously. The indicator reads completed observations and decides whether to request extra slots.",
    )
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_axis_off()

    def box(x, y, w, h, head, detail, c):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.004,rounding_size=.009",
                facecolor=mpl.colors.to_rgba(c, 0.062),
                edgecolor=c,
                lw=1.3,
            )
        )
        ax.text(x + 0.012, y + h - 0.026, head, va="top", weight="bold", color=c, size=12.4)
        ax.text(x + 0.012, y + h - 0.061, detail, va="top", linespacing=1.42, size=10.6)

    def arrow(x, y, xx, yy):
        ax.add_patch(
            FancyArrowPatch(
                (x, y), (xx, yy), arrowstyle="-|>", lw=1.4, color=DIM, mutation_scale=13
            )
        )

    box(
        0.046,
        0.569,
        0.219,
        0.172,
        "1   Commit feedback",
        "Current gap or late merge\nTimely Stride and SPP bits\nLine step, interval, service",
        TEAL,
    )
    box(
        0.314,
        0.569,
        0.294,
        0.172,
        "2   Publish per consumer PC",
        "32 tagged entries  •  8 pending updates\nShift four masks and update averages.\nPublish only after the ready cycle.",
        TEAL,
    )
    box(
        0.658,
        0.569,
        0.293,
        0.172,
        "3   Optional causal TCN",
        "One update per accepted commit\nTwo dilated layers, two channels each\nCache the newest vector per PC.",
        BLUE,
    )
    arrow(0.27, 0.655, 0.309, 0.655)
    arrow(0.613, 0.655, 0.653, 0.655)
    box(
        0.046,
        0.34,
        0.283,
        0.167,
        "4   Query at C, P or F",
        "Tap, width, line offset and relations\nCurrent gap at C, service if known\nAges since last access and last gap",
        INK,
    )
    box(
        0.387,
        0.34,
        0.253,
        0.167,
        "5   Neural fusion",
        "21 scalar inputs  +  optional vector\n8 clipped ReLU units, frozen INT8\nTwo independent sigmoid outputs",
        VIOLET,
    )
    box(
        0.7,
        0.34,
        0.251,
        0.167,
        "6   Require both scores",
        "Risk    ≥  learned risk cutoff\nUtility ≥  learned utility cutoff\nReject → Fast continues alone",
        VIOLET,
    )
    arrow(0.334, 0.42, 0.382, 0.42)
    arrow(0.645, 0.42, 0.695, 0.42)
    arrow(0.451, 0.565, 0.451, 0.513)
    arrow(0.695, 0.565, 0.596, 0.513)
    arrow(0.169, 0.565, 0.169, 0.513)
    box(
        0.046,
        0.183,
        0.594,
        0.099,
        "Offline supervision only",
        "Risk learns a future Fast gap within 1,024 cycles. Utility learns shared timely credit.",
        DIM,
    )
    box(
        0.7, 0.183, 0.251, 0.099, "7   Request shared slots", "C  × 1      P  × 1      F  × 4", TEAL
    )
    arrow(0.827, 0.335, 0.827, 0.288)
    finish(
        f,
        pdf,
        "architecture",
        "C is consumer commit. P is producer return. F is a typed conventional fill.",
        "The MLP skips the blue branch. The tree reads the same scalar inputs. No future service, labels or test-time weight updates enter a decision.",
    )


def generalization(pdf):
    f = page(
        2,
        "The MLP transfers better to held-out algorithms",
        "Mean window AP across five integer fits. Bars show one sample standard deviation across seeds. Each window has equal weight.",
    )
    for j, (title, split, field, limits) in enumerate(
        [
            ("Future gap  /  later", "later", "gap_ap", (0.61, 0.84)),
            ("Action  /  later", "later", "observed_ap", (0.19, 0.31)),
            ("Action  /  held out", "unseen", "observed_ap", (0.155, 0.30)),
        ]
    ):
        a = panel(f, [0.146 + 0.282 * j, 0.248, 0.24, 0.438], title)
        for i, m in enumerate(MODELS):
            for mode, dy, shape in [("all", 0.13, "o"), ("nonPR", -0.13, "s")]:
                vals = ranks(m, split, mode, field)
                a.errorbar(
                    mean(vals),
                    3 - i + dy,
                    xerr=stdev(vals),
                    fmt=shape,
                    ms=8,
                    c=COL[m],
                    mfc=COL[m] if mode == "all" else "white",
                    lw=1.5,
                    capsize=3,
                )
        a.set_xlim(*limits)
        a.set_ylim(-0.5, 3.5)
        a.set_yticks(range(4), [LABEL[m] for m in reversed(MODELS)] if j == 0 else [])
        a.set_xlabel("Average precision", labelpad=10)
    f.text(
        0.145,
        0.757,
        "●   All eight windows          □   Six windows without PageRank",
        size=11.4,
        color=DIM,
    )
    finish(
        f,
        pdf,
        "generalization",
        "Outside PageRank, held-out action AP is 0.267 for the MLP, 0.251 for ordered TCN and 0.231 for the dual tree.",
        "Action scores rank any timely contribution under recorded demand service. Held-out fits remove every graph of one algorithm. Architecture selection uses all early windows.",
    )


def signals(pdf):
    f = page(
        3,
        "What matters before reserving a slot?",
        "Refit one change at a time on 128,000 early samples. Score the same later events with five seeds. Higher action AP is better.",
    )
    a = panel(f, [0.183, 0.206, 0.316, 0.493], "Change from each core model")
    names = {
        "no_feedback": "All Fast feedback",
        "no_relation": "Relation count",
        "no_current": "Current gap",
        "no_spp": "Timely SPP",
        "no_service": "Service",
        "no_age": "Access age",
        "no_stride": "Timely Stride",
        "no_gap_age": "Gap age",
        "no_time": "All timing",
    }

    def score(model, key, label="credit", split="inputs"):
        return np.array(
            per_seed(
                only(table("ablate_" + split), family=model, inputs=key, label=label, tag="u3"),
                "observed_ap",
            )
        )

    a.axvline(0, c=INK, lw=0.9)
    for m, dy in [("mlp", 0.15), ("tcn", -0.15)]:
        vals = [score(m, k) - score(m, "core") for k in names]
        a.barh(
            np.arange(len(vals))[::-1] + dy,
            [v.mean() for v in vals],
            0.265,
            color=COL[m],
            label=LABEL[m],
        )
    a.set_yticks(np.arange(len(names))[::-1], ["Drop " + s for s in names.values()])
    a.legend(frameon=False, ncol=2, loc="lower left", fontsize=10)
    a.set_xlim(-0.1, 0.025)
    a.set_xticks([-0.10, -0.075, -0.05, -0.025, 0, 0.025])
    b = panel(f, [0.621, 0.206, 0.322, 0.493], "What should utility learn?")
    opts = [
        ("Shared credit", "credit", "inputs"),
        ("Blended", "blend", "inputs"),
        ("Recorded", "observed", "inputs"),
        ("Fixed", "fixed", "inputs"),
        ("Credit   /   held out", "credit", "transfer"),
        ("Blend   /   held out", "blend", "transfer"),
    ]
    for m, dy in [("mlp", 0.155), ("tcn", -0.155)]:
        v = [score(m, "core", label, split) for _, label, split in opts]
        b.errorbar(
            [x.mean() for x in v],
            np.arange(len(opts))[::-1] + dy,
            xerr=[stdev(x) for x in v],
            fmt="o",
            ms=7,
            lw=1.3,
            capsize=3,
            color=COL[m],
        )
    b.axhline(1.5, c=GRID)
    b.set_yticks(np.arange(len(opts))[::-1], [s for s, _, _ in opts])
    b.set_xlim(0.12, 0.28)
    finish(
        f,
        pdf,
        "inputs",
        "Removing joint Fast feedback hurts both networks. The timing features interact with the encoder.",
        "Credit divides a demand across its timely triggers. Blended labels count every successful trigger. The right panel shows mean AP ± one seed SD.",
    )


def search(pdf):
    f = page(
        4,
        "How much history fits the query budget?",
        "Five seeds per integer setting. The selection score averages AP under 128-cycle and recorded service on early validation suffixes.",
    )
    a = panel(f, [0.093, 0.254, 0.373, 0.424], "Best early score at each query interval", "y")
    t = table("stream_search")
    for m, shape in [("mlp", "s"), ("tcn", "o")]:
        rows = only(t, arch=m)
        xx = sorted({int(r["ii"]) for r in rows})
        yy = [max(float(r["utility"]) for r in rows if int(r["ii"]) == i) for i in xx]
        a.plot(xx, yy, marker=shape, ms=8, lw=2, c=COL[m], label=LABEL[m])
    rate = float(t[0]["eligible_spacing"])
    a.axvline(rate, c=INK, lw=1.3, ls="--")
    a.text(rate + 0.4, 0.326, f"{rate:.2f} cycles\nper eligible event", size=10.3)
    a.set_ylim(0.305, 0.435)
    a.set_xlabel("Minimum query spacing (cycles)", labelpad=10)
    a.legend(frameon=False, loc="lower right")
    b = panel(f, [0.566, 0.254, 0.373, 0.424], "Updates lost at the eight-entry FIFO", "y")
    allrows = table("history") + table("update")
    drops = [
        sum(int(w["dropped"]) for w in only(allrows, tag=t) if not w["window"].endswith("__o0"))
        for t in ["32", "u3", "u4", "u5"]
    ]
    loads = sum(
        int(r["events"])
        for r in table_prior()
        if r["tap"] == "C" and not r["window"].endswith("__o0")
    )
    bars = b.bar(
        ["1", "3", "4", "5"], np.array(drops) * 100 / loads, 0.56, color=[DIM, TEAL, BLUE, VIOLET]
    )
    b.bar_label(bars, fmt="%.2f%%", padding=5)
    b.set_ylim(0, 18)
    b.set_xlabel("Publication delay (cycles)", labelpad=10)
    finish(
        f,
        pdf,
        "sizing",
        "The best eligible TCN uses four steps, two channels, eight hidden units and INT8 weights.",
        "Early spacing is a mean. A seven-cycle array still drops bursty queries. The initial filter gives updates separate compute. The combined cap is tested later.",
    )


def table_prior():
    import csv

    with (OUT.parent / "indicator" / "labels.csv").open() as f:
        return list(csv.DictReader(f))


def order(pdf):
    f = page(
        5,
        "Does the order of recent commits help?",
        "Exclude both PageRank windows. Train again after permuting only valid steps. Each model sees the same state delay within a history length.",
    )
    for j, (title, field) in enumerate(
        [
            ("Recorded-service action AP", "observed_ap"),
            ("Ideal reach after reservation (%)", "packed"),
            ("Fixed-rule reach (%)", "preset"),
        ]
    ):
        a = panel(f, [0.081 + j * 0.306, 0.257, 0.252, 0.411], title, "y")
        for i, m in enumerate(MODELS):
            vals = []
            for span in (4, 8, 16):
                if j == 0:
                    q = ranks(m, subset="nonPR", field=field, span=span)
                    vals.append((mean(q), stdev(q)))
                else:
                    z = reach(m, "nonPR", field, span=span)
                    vals.append((z["reach"], z["reach_sd"]))
            a.errorbar(
                np.arange(3) + (i - 1.5) * 0.16,
                [v for v, s in vals],
                yerr=[s for v, s in vals],
                fmt="o",
                color=COL[m],
                lw=1.45,
                capsize=3,
                ms=7,
            )
        a.set_xticks([0, 1, 2], ["4  /  3", "8  /  4", "16  /  5"])
        a.set_xlim(-0.45, 2.45)
        a.set_xlabel("History steps  /  update cycles", labelpad=9)
    for i, m in enumerate(MODELS):
        f.text(0.081 + 0.19 * i, 0.74, "●   " + LABEL[m], color=COL[m], size=12, weight="bold")
    finish(
        f,
        pdf,
        "order",
        "Eight steps help AP slightly. At every length the MLP reaches more non-PageRank gaps under ideal choice.",
        "Dots show five-seed means ± one SD. All three use the same slot supply, 16 decision cycles, one query per cycle and recorded service. Longer fits are diagnostic.",
    )


def coverage(pdf):
    f = page(
        6,
        "Good timing still needs a useful address",
        "Four-step comparison  •  recorded service  •  same 16-cycle decision and query rate  •  one, one and four slots at C, P and F",
    )

    def rowlabel(x, y, s, **kw):
        f.text(x, y, s, **kw)

    rows = ["all", "gap", "credit", "tree", "mlp", "tcn", "shuffled"]
    for x, text in [
        (0.044, "Gate"),
        (0.194, "Launch"),
        (0.285, "Slots"),
        (0.401, "Ideal"),
        (0.518, "Fixed"),
        (0.658, "Ideal"),
        (0.791, "Fixed"),
        (0.922, "Net"),
    ]:
        rowlabel(
            x, 0.663, text, ha="left" if x < 0.1 else "right", color=DIM, size=11, weight="bold"
        )
    f.text(0.386, 0.728, "ALL   •   7.037M GAPS", ha="center", color=TEAL, size=11, weight="bold")
    f.text(
        0.774,
        0.728,
        "WITHOUT PAGERANK   •   1.684M GAPS",
        ha="center",
        color=TEAL,
        size=11,
        weight="bold",
    )
    for left, right in [(0.146, 0.535), (0.569, 0.953)]:
        f.add_artist(plt.Line2D([left, right], [0.704, 0.704], transform=f.transFigure, c=GRID))
    for i, m in enumerate(rows):
        y = 0.601 - i * 0.065
        if m == "mlp":
            f.add_artist(
                plt.Rectangle(
                    (0.036, y - 0.014),
                    0.923,
                    0.053,
                    transform=f.transFigure,
                    color="#e5f4ef",
                    zorder=-1,
                )
            )
        s = reach(m)
        t = reach(m, choice="preset")
        u = reach(m, "nonPR")
        v = reach(m, "nonPR", "preset")
        f.text(0.044, y, LABEL[m], size=12.7, color=COL[m], weight="bold")
        for x, val in [
            (0.194, f"{s['launch']:.2f}%"),
            (0.285, f"{s['reserved'] / 1e6:.2f}M"),
            (0.401, f"{s['reach']:.2f}%"),
            (0.518, f"{t['reach']:.2f}%"),
            (0.658, f"{u['reach']:.2f}%"),
            (0.791, f"{v['reach']:.2f}%"),
            (0.922, f"{v['net']:+,.0f}"),
        ]:
            f.text(x, y, val, size=12.6, ha="right", weight="bold" if m == "mlp" else "normal")
    finish(
        f,
        pdf,
        "reach",
        "The MLP reaches 23.22% outside PageRank with ideal choices. The fixed rule reaches 2.18% at the same launches.",
        "Net counts fixed-rule loads gained minus lost against no filter outside PageRank. The earlier six-level trees retain their original cutoffs. All learned rows average five fits.",
    )


def pressure(pdf):
    f = page(
        7,
        "A short decision can still miss the next trigger",
        "Replay every eligible event with the same calibrated thresholds. Even a negative decision consumes the query port.",
    )
    sched = ["matched", "pipe", "hardware", "split"]
    for j, (title, key, limit) in enumerate(
        [
            ("Eligible triggers scored (%)", "query", 80),
            ("Gaps reached with fixed rules (%)", "reach", 13),
        ]
    ):
        a = panel(f, [0.08 + j * 0.472, 0.264, 0.405, 0.4], title, "y")
        for i, m in enumerate(MODELS[:3]):
            vs = [reach(m, timing=k, choice="preset") for k in sched]
            bars = a.bar(np.arange(4) + (i - 1) * 0.248, [v[key] for v in vs], 0.226, color=COL[m])
            a.bar_label(bars, padding=3, fmt="%.1f", fontsize=9.5)
        a.set_xticks(
            range(4),
            ["Matched\n16 cycles", "Unrolled\nII = 1", "32 query\nlanes", "32 total\nlanes"],
        )
        a.set_ylim(0, limit)
    for i, m in enumerate(MODELS[:3]):
        f.text(0.081 + i * 0.18, 0.736, "■   " + LABEL[m], size=12, weight="bold", color=COL[m])
    finish(
        f,
        pdf,
        "throughput",
        "Sharing 32 lanes stretches TCN query spacing from 7 to 13 cycles. Its fixed reach falls from 9.06% to 5.99%.",
        "Unrolling the MLP costs 208 query lanes. The TCN needs 12 additional update lanes with the lookup. Timing and storage are analytic estimates. No synthesis or IPC claim.",
    )


def workload(pdf):
    f = page(
        8,
        "Where does the MLP still lose coverage?",
        "Matched timing and recorded service. Compare exact dynamic demands with unfiltered launches and keep the same reservations for both address choices.",
    )
    data = only(table("issuer_windows"), gate="mlp", policy="and", timing="matched", service=-1)
    a = panel(f, [0.166, 0.236, 0.343, 0.442], "Fixed-rule net gains without PageRank")
    wins = sorted({r["window"] for r in data if "_pr_" not in r["window"]})
    d = []
    for w in wins:
        q = only(data, window=w, choice="preset")
        d.append(mean(int(r["gained"]) - int(r["lost"]) for r in q))
    a.barh(range(len(d)), d, 0.52, color=[TEAL if s > 0 else GOLD for s in d])
    a.axvline(0, color=INK, lw=0.9)
    for i, x in enumerate(d):
        a.text(
            x + (-100 if x < 0 else 100),
            i,
            f"{x:+,.0f}",
            ha="right" if x < 0 else "left",
            va="center",
            size=10.5,
        )
    a.set_yticks(range(len(wins)), [w.split("_")[1].upper() + "  " + w.split("_")[2] for w in wins])
    a.set_xlim(-2550, 4700)
    a.invert_yaxis()
    b = panel(f, [0.641, 0.236, 0.298, 0.442], "Useful fragments outside PageRank")
    for c, name, dy, color in [("packed", "Ideal", 0.15, BLUE), ("preset", "Fixed", -0.15, TEAL)]:
        z = reach("mlp", "nonPR", c)
        bars = b.barh(np.arange(3)[::-1] + dy, [z[k] for k in "cpf"], 0.26, color=color, label=name)
        b.bar_label(bars, labels=[f"{z[k]:,.0f}" for k in "cpf"], padding=5, size=10.5)
    b.set_yticks([2, 1, 0], ["Commit", "Return", "Fill"])
    b.set_xlim(0, 330000)
    b.set_xticks([0, 100000, 200000, 300000], ["0", "100k", "200k", "300k"])
    b.legend(frameon=False, loc="lower right")
    finish(
        f,
        pdf,
        "workloads",
        "Of 88,039 added loads with the fixed rule, 86,370 come from PageRank. Both CC windows regress.",
        "Whole loads count once. Split loads may need two fragments. Ideal choices use future knowledge after scheduling. These results cannot predict closed-loop IPC.",
    )


def main():
    with PdfPages(
        OUT / "Neural-Indicator.pdf",
        metadata={"Title": "The neural prefetch indicator", "CreationDate": None},
    ) as pdf:
        for draw in (
            architecture,
            generalization,
            signals,
            search,
            order,
            coverage,
            pressure,
            workload,
        ):
            draw(pdf)


if __name__ == "__main__":
    main()
