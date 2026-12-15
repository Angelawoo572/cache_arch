"""Draw results from the CSV releases without private workloads or checkpoints."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, plt, sheet
from matplotlib.colors import to_rgb

OUT = Path(__file__).resolve().parents[1] / "measurement/brain"
PURPLE = "#604494"


def rows(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def save(f, stem):
    f.texts[0].set_text("GEM5    /    NEURAL PREFETCHING")
    f.savefig(OUT / (stem + ".png"), dpi=150)
    if getattr(save, "book", None) is not None:
        save.book.savefig(f)
    plt.close(f)


def labels(ws):
    return [
        w.split("_")[1].upper() + "   " + w.split("_")[2].removesuffix("20").capitalize()
        for w in ws
    ]


def frame(f, x, w, names, title, unit, y=0.21, h=0.47):
    ax = f.add_axes([x, y, w, h])
    ax.set_title(title, fontsize=14, pad=23, loc="left", weight="bold")
    ax.set_xlabel(unit, labelpad=10)
    ax.set_ylim(len(names) - 0.55, -0.45)
    ax.set_yticks(range(len(names)), names)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.tick_params(length=0, pad=6, labelsize=11)
    ax.set_axisbelow(True)
    return ax


def relation():
    f = sheet(
        "B    /    REPLAY",
        "Does the model find more useful relations?",
        "The search space matters. A simple matcher can exploit most of the same scaled addresses.",
        "Five-seed averages on the later records. Counts can overlap across transforms. Shared lead restores pooled distances to the held-out fits.",
    )
    data = {r["mode"]: r for r in rows("b/aggregate") if r["windows"] == "all"}
    names = [
        "pointer_attention",
        "geometric",
        "charged_geometric",
        "attention",
        "omitted",
        "omitted_shared_lead",
    ]
    desc = [
        "Pointers only",
        "Geometric",
        "Charged geometric",
        "Attention",
        "Held-out fit",
        "Fit + shared lead",
    ]
    ax = frame(f, 0.161, 0.35, desc, "Potentially timely targets", "Target attributions, millions")
    for i, n in enumerate(names):
        v = float(data[n]["timely"]) / 1e6
        ax.barh(i, v, height=0.58, color=[DIM, COBALT, COBALT, TEAL, AMBER, PURPLE][i])
        ax.text(v + 0.028, i, f"{v:.4f}", size=11, va="center", color=INK)
    ax.set_xlim(0, 1.82)
    masks = defaultdict(list)
    for r in rows("b/features"):
        masks[r["removed"]].append(float(r["f1"]))
    keys = [
        "all_key",
        "all_query",
        "transform",
        "lag",
        "timing",
        "consumer_gap",
        "stride",
        "width_offset",
    ]
    ax = frame(
        f,
        0.675,
        0.268,
        [
            "All key inputs",
            "Query context",
            "Transform",
            "Separation",
            "Timing",
            "Current gap",
            "Stride signal",
            "Width + offset",
        ],
        "Remove one input group",
        "Change in held-out F1 × 100",
    )
    for i, k in enumerate(keys):
        d = 100 * (mean(masks[k]) - mean(masks["intact"]))
        ax.barh(i, d, height=0.57, color=AMBER if d < 0 else TEAL)
        ax.text(
            d + (-0.13 if d < 0 else 0.13),
            i,
            f"{d:+.2f}",
            va="center",
            ha="right" if d < 0 else "left",
            size=10.5,
        )
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlim(-8.9, 2.25)
    save(f, "b/relations")


def opportunity():
    f = sheet(
        "WORKLOADS    /    FIXED TRACE",
        "Two kinds of address information",
        "A can exploit repeated local distances. B can use an earlier load value as an index or a pointer.",
        "Left uses all Fast gaps in the three-trigger replay. Right uses stall cycles of residual NoPF misses. These denominators differ.",
    )
    source = rows("opportunities")
    order = [r["window"] for r in source]
    mech = {r["window"]: r for r in rows("mechanisms") if r["arm"] == "Fast"}
    for i, (x, data, denom, names, metrics) in enumerate(
        [
            (
                0.169,
                source,
                "gaps",
                ["A only", "Both", "B only", "Neither"],
                [["a_only"], ["both", "mixed"], ["b_only"], ["neither"]],
            ),
            (
                0.596,
                [mech[w] for w in order],
                "stall",
                ["×4 / ×8", "Direct", "Bitmap", "Other"],
                [
                    ["scale4", "scale8"],
                    ["base_value"],
                    ["bitmap"],
                    ["unknown", "scale2", "unlisted"],
                ],
            ),
        ]
    ):
        ax = frame(
            f,
            x,
            0.354,
            labels(order) if not i else [""] * len(order),
            ["Which path could reach the line?", "How is the address formed?"][i],
            ["Share of Fast gaps (%)", "Share of residual stall weight (%)"][i],
            0.22,
            0.435,
        )
        left = np.zeros(len(order))
        colors = [TEAL, AMBER, PURPLE, "#D5E0E8"] if not i else [PURPLE, COBALT, AMBER, "#D5E0E8"]
        for name, terms, color in zip(names, metrics, colors, strict=True):
            width = np.array(
                [100 * sum(float(r[k]) for k in terms) / float(r[denom]) for r in data]
            )
            ax.barh(range(len(order)), width, left=left, color=color, label=name, height=0.66)
            for j, d in enumerate(width):
                if d > 10:
                    ax.text(
                        left[j] + d / 2,
                        j,
                        f"{d:.0f}",
                        ha="center",
                        va="center",
                        weight="bold",
                        size=10,
                        color=INK if color == "#D5E0E8" else "white",
                    )
            left += width
        assert np.allclose(left, 100)
        ax.legend(
            ncol=4,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.99),
            frameon=False,
            fontsize=10.3,
            columnspacing=1.3,
            handlelength=1.3,
        )
        ax.set_xlim(0, 100)
        ax.title.set_y(1.035)
    save(f, "workloads")


def summary(phase, scope="all"):
    return {r["arm"]: r for r in rows("summary") if r["phase"] == phase and r["scope"] == scope}


def full():
    f = sheet(
        "FULL GEM5    /    PERFORMANCE",
        "Which workloads finish sooner?",
        "Percent change from Stride + SPP. The last line averages per-seed geometric means. Lower traffic is better.",
        "5M warm-up and 20M measured instructions per checkpoint. Joint uses five seeds. The two D32 engines are deterministic. All share the issue cap.",
    )
    arms = ["joint", "step", "conventional"]
    table = {(r["window"], r["arm"]): r for r in rows("windows") if r["phase"] == "full"}
    ws = sorted({w for w, a in table})
    total = summary("full")
    names = labels(ws) + ["All eight"]
    for i, (x, metric, title) in enumerate(
        [
            (0.17, "ipc_vs_fast", "IPC change (%)"),
            (0.598, "traffic_vs_fast", "DRAM bytes per kinst change (%)"),
        ]
    ):
        ax = frame(f, x, 0.353, names if i == 0 else [""] * len(names), title, "", 0.18, 0.47)
        ax.axvline(0, color=INK, lw=1)
        for z, (a, c, label) in enumerate(
            zip(arms, [TEAL, COBALT, PURPLE], ["Joint neural", "D32 step", "D32 full"], strict=True)
        ):
            values = [float(table[w, a][metric]) for w in ws] + [float(total[a][metric])]
            ypos = np.arange(len(names)) + (z - 1) * 0.24
            errors = [float(table[w, a][metric + "_sd"]) for w in ws] + [
                float(total[a][metric + "_sd"])
            ]
            ax.barh(
                ypos,
                values,
                0.19,
                color=c,
                label=label,
                xerr=errors if z == 0 else None,
                error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 1.8},
            )
        ax.axhline(len(ws) - 0.5, color=GRID)
        ax.margins(x=0.075)
        ax.legend(
            ncol=3,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            frameon=False,
            fontsize=10.3,
            columnspacing=1.2,
            handlelength=1.3,
        )
        ax.title.set_y(1.04)
    save(f, "performance")


def ablations():
    f = sheet(
        "MATCHED CONTROLS    /    SHORT WINDOWS",
        "What changes if we replace one part?",
        "Each cell compares an alternate design with the joint neural design. Positive IPC is faster. Negative traffic uses fewer bytes.",
        "250k warm-up and 1M measured instructions. All comparisons use the same window and training seed. Each cell averages five paired geometric changes.",
    )
    keys = [
        "a_only",
        "b_only",
        "counts",
        "counts4",
        "gate_only",
        "degree",
        "closest",
        "matched",
        "narrow",
        "pointers",
        "depth",
        "reuse",
        "open_b",
        "charged",
        "open",
        "transfer",
        "shared_leads",
    ]
    desc = [
        "A alone",
        "B alone",
        "One-line count rule",
        "Four-line count rule",
        "Neural gate alone",
        "Switch A degree",
        "Geometric",
        "Charged geometric",
        "2-D attention",
        "Direct pointers only",
        "Switch B depth",
        "Switch decision reuse",
        "Always pass valid B",
        "Both open, charge gate",
        "Both open, skip gate",
        "Held-out fit",
        "Fit + shared lead",
    ]
    cols = ["All", "No PR", "No BFS or CC"]
    for p, key in enumerate(["ipc", "traffic"]):
        ax = f.add_axes([0.20 + p * 0.395, 0.164, 0.356, 0.50])
        ax.set_title(
            ["IPC change (%)", "DRAM traffic change (%)"][p], weight="bold", fontsize=14, pad=15
        )
        v = np.array(
            [
                [float(r[a][key + "_vs_joint"]) for a in keys]
                for r in (summary("short", s) for s in ("all", "no_pr", "no_bfs_cc"))
            ]
        ).T
        matrix = np.empty((*v.shape, 3))
        for (i, j), q in np.ndenumerate(v):
            frac = min(1, abs(q) / 7) ** 0.62
            good = q >= 0 if p == 0 else q <= 0
            matrix[i, j, :] = 1 - frac * (1 - np.array(to_rgb(TEAL if good else AMBER)))
            ax.text(
                j,
                i,
                f"{q:+.2f}",
                ha="center",
                va="center",
                size=10.4,
                color="white" if frac > 0.76 else INK,
                weight="bold",
            )
        ax.imshow(matrix, aspect="auto")
        ax.set_xticks(range(3), cols)
        ax.set_yticks(range(len(desc)), desc if p == 0 else [""] * len(desc))
        ax.tick_params(length=0, pad=5, labelsize=10.7)
        ax.xaxis.tick_top()
        for pos in [1.5, 5.5, 10.5, 14.5]:
            ax.axhline(pos, color=GRID, lw=1.5)
    save(f, "ablations")


def coverage():
    data = defaultdict(list)
    for r in rows("coverage"):
        if r["arm"] == "joint":
            data[r["window"]].append(r)
    ws = sorted(data)
    f = sheet(
        "FULL GEM5    /    TIMELINESS",
        "Which first uses did the joint design gain or lose?",
        "Each load is matched by committed ordinal, instruction PC and virtual address. A timely first use requires a marked prefetched line.",
        "Same eight checkpoints and five seeds as the IPC study. Cohort fixed to original L2 misses without prefetching. Percentage points use that cohort at each window.",
    )
    ax = frame(f, 0.165, 0.364, labels(ws), "Transitions per window", "Loads, thousands")
    pos = np.arange(len(ws))
    for sign, key, col in [(1, "gained", TEAL), (-1, "lost", AMBER)]:
        a = [sign * mean(int(r[key]) for r in data[w]) / 1000 for w in ws]
        ax.barh(pos, a, color=col, height=0.54, label=key.title())
    ax.axvline(0, color=INK, lw=0.9)
    ax.legend(loc="lower right", ncol=2, frameon=False)
    ax = frame(
        f, 0.63, 0.31, [""] * len(ws), "Net timely coverage", "Change from Fast (percentage points)"
    )
    for j, w in enumerate(ws):
        values = [100 * float(r["net_share"]) for r in data[w]]
        v = mean(values)
        ax.barh(
            j,
            v,
            color=TEAL if v >= 0 else AMBER,
            height=0.53,
            xerr=stdev(values),
            error_kw={"ecolor": INK, "capsize": 2},
        )
        ax.annotate(
            f"{v:+.2f}",
            (v, j),
            xytext=(6 if v > 0 else -6, 0),
            textcoords="offset points",
            va="center",
            ha="left" if v > 0 else "right",
            size=10.5,
        )
    ax.axvline(0, color=INK, lw=0.9)
    ax.margins(x=0.21)
    save(f, "timely")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--offline", action="store_true")
    opt = p.parse_args()
    opportunity()
    relation()
    if not opt.offline:
        full()
        ablations()
        coverage()
