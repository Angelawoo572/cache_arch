"""Render the design and measured outcomes from the public CSVs alone."""

import argparse
import csv
import json
from functools import cache

import numpy as np
from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, pane, plt, sheet
from group_charts import PURPLE, WINDOWS, arrow, block, label
from group_digest import OUT as GROUPS
from matplotlib.backends.backend_pdf import PdfPages

OUT = GROUPS.parent / "dual"
COLORS = [TEAL, COBALT, PURPLE]
FAMILIES = ["Shared MLP", "One head", "Two heads"]


@cache
def table(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def one(name, **keys):
    (r,) = [r for r in table(name) if all(r[k] == str(v) for k, v in keys.items())]
    return r


def save(fig, name, pdf):
    fig.texts[0].set_text("GEM5    /    NEURAL PREFETCHING")
    fig.canvas.draw()
    for t in fig.texts:
        box = t.get_window_extent(fig.canvas.get_renderer())
        assert box.x0 >= 0 and box.x1 < fig.bbox.xmax, t.get_text()
    fig.savefig(OUT / (name + ".png"), dpi=144)
    if pdf:
        pdf.savefig(fig)
    plt.close(fig)


def design(pdf):
    f = sheet(
        "01   /   ARCHITECTURE",
        "Where does attention change an address?",
        "Fast runs independently. Two neural permissions can admit A, B, both or neither. Only B needs a returned value to name a child line.",
        "Training uses future outcomes and Fast ROB stalls. Live weights stay frozen. The numerical lead is measured in producer strides, not cache lines.",
    )
    a = f.add_axes([0.036, 0.142, 0.928, 0.61])
    a.set(xlim=(0, 100), ylim=(0, 52))
    a.axis("off")
    for y, title in [
        (50, "01   /   ACCESS AND PERMISSIONS"),
        (35, "02   /   RELATION AND FORECAST"),
        (19.5, "03   /   MEMORY EXECUTION"),
    ]:
        a.text(1, y, title, weight="bold", color=DIM, size=10.8)
    block(a, 1, 38, 20, 9, TEAL, "Fast always on", "L1 Stride  +  L2 SPP")
    block(a, 26, 38, 23, 9, INK, "Online state", "Gap, use, timing, address")
    block(a, 54, 38, 20, 9, COBALT, "Local Indicator", "MLP  /  allow A?")
    block(a, 79, 38, 20, 9, COBALT, "A  /  spatial", "CNN or temporal heads")
    for left, right in [(21.3, 25.8), (49.3, 53.8), (74.3, 78.8)]:
        arrow(a, left, 42.5, right, 42.5)
    block(a, 1, 23, 20, 9, PURPLE, "B  /  find a source", "Cross-attention or null")
    block(a, 26, 23, 23, 9, PURPLE, "Root Indicator", "Pool need  /  allow B?")
    block(a, 54, 23, 20, 9, AMBER, "Shared encoder", "16 bytes per consumer")
    block(a, 79, 23, 20, 9, AMBER, "Lead decoder", "0, 1 or 2 attention heads")
    for left, right in [(21.3, 25.8), (49.3, 53.8), (74.3, 78.8)]:
        arrow(a, left, 27.5, right, 27.5)
    arrow(a, 37.5, 37.8, 37.5, 32.2)
    block(a, 79, 7, 20, 9, AMBER, "Read index[i + d]", "One or two positions")
    block(a, 54, 7, 20, 9, PURPLE, "Return the field", "Base + (value << shift)")
    block(a, 26, 7, 23, 9, INK, "Shared ML issuer", "Translation, merge, budget")
    block(a, 1, 7, 20, 9, TEAL, "Cache hierarchy", "L2 target  /  real demand")
    arrow(a, 89, 22.8, 89, 16.2)
    for left, right in [(78.7, 74.2), (53.7, 49.2), (25.7, 21.2)]:
        arrow(a, left, 11.5, right, 11.5)
    a.text(
        1,
        2,
        "A sends local lines to the same issuer. B can start at producer completion using a previously published decision. Every root and child competes for issue.",
        color=DIM,
        size=11.5,
    )
    save(f, "architecture", pdf)


def deadlines(pdf):
    (w,) = [w for w in WINDOWS if w.startswith("gap_bc_")]
    pair = one("../groups/shared", window=w, arm="fixed")
    rows = [one("../groups/elements", window=w, consumer=pair[k]) for k in ("right", "left")]
    sample = one("samples_2", window=w, label="fast")
    f = sheet(
        "02   /   BC KRON",
        "The same index feeds two very different deadlines",
        f"Fast, later checkpoint. Both consumers match the same index in {int(pair['common']):,} cases. In {int(pair['both_gaps']):,}, Fast was late or missed on both.",
        "Slack subtracts the consumer's Fast service from the time between index return and issue. Percentiles use valid gaps at each PC separately.",
    )
    a = f.add_axes([0.043, 0.527, 0.914, 0.221])
    a.axis("off")
    a.set(xlim=(0, 100), ylim=(0, 20))
    block(
        a, 0.5, 5, 21, 10, INK, pair["producer"] + "   /   index", f"{int(pair['roots']):,} fields"
    )
    for j, (r, c) in enumerate(zip(rows, [COBALT, PURPLE])):
        y = 11.5 - 10.5 * j
        arrow(a, 21.7, 10, 28, y + 3.7)
        block(
            a,
            28,
            y,
            29,
            7.4,
            c,
            r["consumer"] + "   /   base + " + str(2 ** int(r["shift"])) + " × index",
            f"{int(r['matching_roots']):,} matched fields",
        )
        arrow(a, 57.3, y + 3.7, 62, y + 3.7)
        block(
            a,
            62,
            y,
            37,
            7.4,
            c,
            f"{int(r['gaps']):,} gaps   /   {int(r['pending']) / 1e6:.2f}M head cycles",
            f"Median issue {float(r['issue_after_value_p50']):,.0f} cycles after index return",
        )
    a = f.add_axes([0.123, 0.231, 0.377, 0.219])
    a.set_title(
        "Time left after service   /   p10, median, p90", loc="left", size=13, pad=14, weight="bold"
    )
    a.set_yticks([1, 0], [r["consumer"] for r in rows])
    a.axvline(0, color=INK, lw=1)
    for j, (r, c) in enumerate(zip(rows, [COBALT, PURPLE])):
        lo, med, hi = [float(r["lead_after_service_p" + str(q)]) for q in (10, 50, 90)]
        a.plot([lo, hi], [1 - j] * 2, c=c, lw=4, solid_capstyle="round")
        a.scatter([med], [1 - j], s=120, color=c, edgecolor="white", zorder=5)
        a.text(med, 1.2 - j, f"{med:+.0f}", ha="center", color=c, weight="bold")
    a.set_ylim(-0.45, 1.52)
    a.tick_params(length=0)
    a.set_xlabel("Cycles relative to the last feasible start", labelpad=7)
    f.text(0.565, 0.45, "Which future index could help both?", size=13, weight="bold")
    f.text(0.565, 0.39, f"{int(sample['sampled_pairs']):,} sampled two-consumer queries", color=DIM)
    f.text(
        0.565,
        0.338,
        f"{int(sample['both_eligible']):,} have a feasible lead for each consumer.",
        weight="bold",
    )
    f.text(
        0.565,
        0.282,
        f"{int(sample['common_lead']):,} allow one shared lead",
        color=TEAL,
        size=14,
        weight="bold",
    )
    f.text(
        0.565,
        0.235,
        f"{int(sample['different_leads']):,} require two different leads",
        color=AMBER,
        size=14,
        weight="bold",
    )
    f.text(
        0.565,
        0.177,
        f"Offline ceiling over 12 leads, with {sample['base_delay']} base cycles.",
        color=DIM,
        size=11.5,
    )
    save(f, "deadlines", pdf)


def measured(pdf):
    def values(kind, key):
        return np.array(
            [float(one("matched", heads=h, kind=kind, scope="all")[key]) for h in range(3)]
        )

    f = sheet(
        "03   /   MATCHED MODELS",
        "What does a second attention head buy?",
        f"Same training recipe and {values('native', 'pairs')[0]:,.0f} paired queries. Offline forecasts count each distinct reachable Fast gap once per seed.",
        "Bars show five-fit means. Whiskers show one seed SD. The offline deadlines include service and fresh inference but omit live reuse and queue contention.",
    )
    a = f.add_axes([0.128, 0.243, 0.363, 0.411])
    a.set_yticks(range(3), FAMILIES)
    a.set_ylim(2.5, -0.5)
    a.set_xlabel("Distinct targets reached on time", labelpad=11)
    a.grid(axis="x", color=GRID)
    a.set_axisbelow(True)
    a.tick_params(length=0)
    for k, offset, color, title in [
        ("native", -0.157, TEAL, "Own delay"),
        ("equal", 0.157, COBALT, "All at 35 cycles"),
    ]:
        x = values(k, "fast_targets")
        a.barh(
            np.arange(3) + offset,
            x,
            height=0.26,
            xerr=values(k, "fast_targets_sd"),
            color=color,
            label=title,
            error_kw={"ecolor": INK, "capsize": 3},
        )
        for j, v in enumerate(x):
            a.text(
                v + 44, j + offset, f"{v:,.0f}", va="center", color=color, weight="bold", size=11
            )
    a.set_xlim(0, 1620)
    a.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=2, fontsize=11)
    f.text(0.043, 0.731, "Do the rankings change at equal delay?", size=14, weight="bold")
    f.text(0.547, 0.731, "Cost of a fresh pair", size=14, weight="bold")
    xs = [0.55, 0.681, 0.773, 0.855, 0.954]
    for x, t in zip(xs, ["Decoder", "MACs", "Cycles", "+ bytes", "Lead 8"]):
        f.text(x, 0.66, t, ha="right" if x > xs[0] else "left", color=DIM, weight="bold", size=11)
    for j in range(3):
        r = one("cost", heads=j, width=4)
        cells = [
            FAMILIES[j],
            r["macs_2"],
            r["latency_2"],
            f"{int(r['bytes']):,}",
            f"{100 * values('native', 'd8')[j] / values('native', 'pairs')[j]:.1f}%",
        ]
        for x, t in zip(xs, cells):
            f.text(
                x,
                0.60 - j * 0.063,
                t,
                ha="right" if x > xs[0] else "left",
                color=COLORS[j],
                weight="bold",
            )
    f.text(0.55, 0.374, "Mask the sibling and score both rows separately", weight="bold", size=12)
    for h in [1, 2]:
        p = 100 * values("independent", "position_changes")[h] / values("native", "pairs")[h]
        t = values("independent", "fast_targets")[h] - values("native", "fast_targets")[h]
        f.text(
            0.55,
            0.37 - 0.057 * h,
            f"{FAMILIES[h]}     {p:.2f}% of leads change     {t:+.0f} timely targets",
            color=COLORS[h],
            size=11.7,
        )
    f.text(0.55, 0.18, "Keep the weights, aggregation rule and latency fixed.", size=11, color=DIM)
    save(f, "paired", pdf)


def local(pdf):
    keys = [
        "original",
        "same_shape_timely",
        "pending_current",
        "pending_no_source",
        "pending_no_time",
        "pending_all",
        "pending",
    ]
    labels = [
        "Previous gate",
        "8 inputs, timely",
        "Current",
        "Without B uses",
        "Without timing",
        "All inputs",
        "8 inputs, stalls",
    ]
    rows = [one("gate/summary", kind=k, scope="all") for k in keys]
    f = sheet(
        "04   /   LOCAL INDICATOR",
        "Does learning about retirement change admission?",
        f"Later shadow sample of {int(float(rows[0]['samples'])):,} queries. Every row uses the same candidate lines. The last five train on pending ROB cycles.",
        "Matching admissions uses a retrospective rank cutoff. The deployed gate uses its own early cutoff. Exposure counts Fast cycles on reachable targets.",
    )
    for j, (key, title, unit) in enumerate(
        [
            ("pending_ap", "Average precision", "Predicting a target with pending cycles"),
            (
                "equal_cycles",
                "Exposure reached at equal admissions",
                "Share of available Fast pending cycles (%)",
            ),
        ]
    ):
        a = pane(f, 0.177 + 0.459 * j, 0.30, title, unit, labels if not j else [""] * len(labels))
        for i, r in enumerate(rows):
            v = float(r[key]) * (100 / float(r["available_cycles"]) if j else 1)
            color = TEAL if i == len(rows) - 1 else COBALT if i in (0, 1) else DIM
            a.barh(i, v, height=0.53, color=color)
            a.text(
                v + (0.002 if not j else 2),
                i,
                f"{v:.4f}" if not j else f"{v:.2f}",
                color=color,
                va="center",
                weight="bold",
                size=11,
            )
        a.set_xlim(0, 0.124 if not j else 125)
        a.set_xticks([0, 0.025, 0.05, 0.075, 0.1] if not j else [0, 25, 50, 75, 100])
    save(f, "indicator", pdf)


def live(pdf):
    choice = json.loads((OUT / "choice.json").read_text())["winner"]
    arms = ["exposed_gate", "constant", "shared", "one", "two", "split", "joint"]
    names = [
        "Local gate",
        "Constant",
        "Shared MLP",
        "One head",
        "Two heads",
        "Split",
        "Gate + head",
    ]
    names = [x + (" *" if k == choice else "") for k, x in zip(arms, names)]
    f = sheet(
        "05   /   INTACT PROGRAMS",
        "Which change survives the full memory system?",
        "Later IPC relative to the fixed 32-step neural system. All variants still run Fast, the neural Indicator, spatial A and relation B.",
        "Full-program results use the eight checkpoint windows. Dots show five-seed geometric gains averaged over fits. Whiskers show one seed SD.",
    )
    a = pane(f, 0.158, 0.31, "Paired IPC change", "Change from fixed lead (%)", names)
    a.axvline(0, c=INK, lw=1)
    for i, k in enumerate(arms):
        r = one("results", arm=k, scope="all")
        val, sd = float(r["ipc_vs_fixed"]), float(r["ipc_vs_fixed_sd"])
        a.errorbar(val, i, xerr=sd, fmt="o", ms=9, capsize=4, color=TEAL if val > 0 else AMBER)
    a.margins(x=0.12)
    f.text(0.527, 0.722, "Paired IPC change by workload (%)", weight="bold", size=14)
    b = f.add_axes([0.535, 0.222, 0.42, 0.465])
    vals = np.array(
        [[float(one("results", arm=k, scope=w)["ipc_vs_fixed"]) for w in WINDOWS] for k in arms]
    )
    scale = max(0.01, abs(vals).max())
    b.set_xticks(range(len(WINDOWS)), [label(w).replace(" ", "\n") for w in WINDOWS], fontsize=9)
    b.set_yticks([])
    b.tick_params(length=0, pad=8)
    b.set(xlim=(-0.5, len(WINDOWS) - 0.5), ylim=(len(arms) - 0.44, -0.56))
    for (i, j), v in np.ndenumerate(vals):
        c = TEAL if v >= 0 else AMBER
        b.add_patch(
            plt.Rectangle(
                (j - 0.48, i - 0.48), 0.96, 0.96, color=c, alpha=0.07 + 0.86 * abs(v) / scale
            )
        )
        b.text(
            j,
            i,
            "0.00" if abs(v) < 0.005 else f"{v:+.2f}",
            ha="center",
            va="center",
            weight="bold",
            color="white" if abs(v) / scale > 0.7 else INK,
            size=9.7,
        )
    title = "Fixed control" if choice == "control" else names[arms.index(choice)].rstrip(" *")
    f.text(
        0.043,
        0.139,
        "Early IPC winner   /   "
        + title
        + "       •       Constant added after inspecting offline lead use.",
        color=DIM,
        size=10.7,
    )
    save(f, "outcomes", pdf)


def controls(pdf):
    f = sheet(
        "06   /   POSITION AND ATTENTION",
        "Did learned attention weights change IPC?",
        "The two-head decoder runs in each arm at the same modeled cost. Only the final position or the mixing weights change.",
        "Five training seeds. Each dot compares the two-head decoder against the named intervention in the same window. Whiskers show one seed SD.",
    )
    ws = WINDOWS + ["all"]
    for j, (arm, t) in enumerate(
        [
            ("charged", "Allow the lead to vary from 32"),
            ("uniform", "Learn weights instead of a 50/50 mean"),
        ]
    ):
        a = pane(
            f,
            0.158 + 0.445 * j,
            0.348,
            t,
            "Paired IPC change (%)",
            [label(w) for w in ws] if not j else [""] * len(ws),
        )
        a.axvline(0, color=INK, lw=1)
        for i, w in enumerate(ws):
            r = one("results", arm="two", scope=w)
            key = "ipc_vs_" + arm
            v, sd = float(r[key]), float(r[key + "_sd"])
            a.errorbar(
                v,
                i,
                xerr=sd,
                fmt="o",
                ms=8,
                capsize=3,
                color=(TEAL if v > 0 else AMBER if v < 0 else DIM),
            )
        a.axhline(len(ws) - 1.5, color=GRID)
        a.margins(x=0.15)
    save(f, "controls", pdf)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--offline", action="store_true")
    opt = cli.parse_args()
    pages = (design, deadlines, measured, local)
    if opt.offline:
        for page in pages:
            page(None)
        return
    with PdfPages(OUT / "Consumer-Forecasts.pdf", metadata={"CreationDate": None}) as pdf:
        for page in (*pages, live, controls):
            page(pdf)


if __name__ == "__main__":
    main()
