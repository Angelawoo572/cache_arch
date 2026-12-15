"""Render the address-list experiment from its published CSV files."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, plt, sheet
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "measurement/brain/lists"
PURPLE = "#6B5195"
COLORS = {"l2": COBALT, "llc": AMBER, "leaf": TEAL}
NAME = {"l2": "L2", "llc": "LLC", "leaf": "Mixed"}
ARMS = list(NAME)
NAMES = {
    "single": "One consumer",
    "pair": "Two consumers",
    "four": "Four consumers",
    "need": "Rank by need",
    "one_out": "Remember two, emit one",
    "all_a": "A on every valid load",
    "local1": "A after one witness",
    "local2": "A after two witnesses",
    "broad": "One witness, price 0.25",
    "relaxed": "One witness, price 0.5",
    "balanced": "One witness, price 1",
    "strict": "One witness, price 2",
}


def rows(stem):
    with (OUT / (stem + ".csv")).open() as f:
        return list(csv.DictReader(f))


def policy():
    return json.loads((OUT / "policy.json").read_text())


def data(scope="all"):
    return {
        r["arm"]: {k: float(v) for k, v in r.items() if k not in ("scope", "arm") and v}
        for r in rows("summary" if not scope.startswith("gap_") else "windows")
        if r["scope"] == scope
    }


def workloads():
    return list(dict.fromkeys(r["scope"] for r in rows("windows")))


def label(w):
    if w == "all":
        return "All windows"
    _, algo, graph, *_ = w.split("_")
    return algo.upper() + " " + graph.removesuffix("20").capitalize()


def save(f, stem, book):
    f.texts[0].set_text("GEM5    /    NEURAL PREFETCHING")
    f.savefig(OUT / (stem + ".png"), dpi=140)
    if book:
        book.savefig(f)
    plt.close(f)


def design(book):
    f = sheet(
        "DESIGN    /    ONLINE INFERENCE",
        "How a single returned value can generate several prefetches",
        "Stride and SPP stay on. A predicts nearby lines. B predicts a future producer address, then reads the value before computing children.",
        "Weights stay fixed. Only published observations and verified relations enter the next decision. All ML packets share the existing issue budget.",
    )
    deployed(f, book)


def diagram(f):
    ax = f.add_axes([0.04, 0.13, 0.92, 0.61])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, title, lines, c=INK):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.07,rounding_size=0.5", fc=c + "0A", ec=c, lw=1.2
            )
        )
        ax.text(x + 1.15, y + h - 1.12, title, color=c, va="top", size=12.4, weight="bold")
        ax.text(x + 1.15, y + h - 3.48, lines, color=INK, va="top", size=10.8, linespacing=1.46)

    def line(*points, c=DIM):
        if len(points) > 2:
            ax.plot(*zip(*points[:-1]), color=c, lw=1.5)
        ax.add_patch(
            FancyArrowPatch(
                points[-2],
                points[-1],
                arrowstyle="-|>",
                mutation_scale=13,
                color=c,
                shrinkA=0,
                shrinkB=1,
                lw=1.5,
            )
        )

    return ax, box, line


def deployed(f, book):
    ax, box, line = diagram(f)
    box(
        0.4,
        24,
        18,
        14,
        "Committed load",
        "PC, VA, width, value\nService and spacing\nFast and ML feedback\nCurrent producer step",
    )
    box(
        22,
        24,
        22,
        14,
        "A eligibility",
        "Last eight observations\nForward move in range\nGap, late or ML use\nCount meets threshold",
        COBALT,
    )
    box(
        0.4,
        3,
        18,
        14,
        "B discovery",
        "Consumer query\nRecent producer keys\nCross-attention + null\nDelayed verification",
        TEAL,
    )
    box(
        22,
        3,
        22,
        14,
        "B eligibility",
        "One producer tag\nSeparate consumer slots\nConfirm each transform\nGroup by predicted root",
        TEAL,
    )
    box(
        48,
        13,
        18.1,
        15.5,
        "Indicator",
        "12 → 8 → 6 MLP\nA, B, joint and time\nEligibility on reuse\nOne grant per list\nNo grant → Fast only",
        PURPLE,
    )
    box(
        70,
        26,
        17,
        12,
        "A  ·  Spatial CNN",
        "Five taps over bins\nRank offsets or skip\nDeduplicate lines",
        COBALT,
    )
    box(
        70,
        3,
        17,
        16,
        "B  ·  Address list",
        "Issue the root once\nWait for real data v\nApply each transform\nMerge equal lines\nFollow saved links",
        TEAL,
    )
    box(
        90.5,
        3,
        9,
        35,
        "Issuer",
        "Shared\nqueue\n\n2 issues\nper 16\ncycles\n\nL2\nLLC\nor mixed\n\nNative\nqueues\nstay on",
    )
    line((18.4, 31), (22, 31), c=COBALT)
    line((9.4, 24), (9.4, 17), c=TEAL)
    line((18.4, 10), (22, 10), c=TEAL)
    line((44, 31), (46, 31), (46, 25), (48, 25), c=COBALT)
    line((44, 10), (46, 10), (46, 16.5), (48, 16.5), c=TEAL)
    line((66.1, 25), (68, 25), (68, 32), (70, 32), c=COBALT)
    line((66.1, 16.5), (68, 16.5), (68, 11), (70, 11), c=TEAL)
    line((87, 32), (90.5, 32), c=COBALT)
    line((87, 11), (90.5, 11), c=TEAL)
    ax.text(56.9, 33.7, "32 shared MAC lanes", ha="center", weight="bold", size=11, color=DIM)
    ax.text(56.9, 31.5, "No fixed A/B quota", ha="center", size=11, color=DIM)
    ax.text(56.9, 8.4, "Committed feedback", ha="center", weight="bold", size=11, color=DIM)
    ax.text(56.9, 6.2, "updates both histories", ha="center", size=11, color=DIM)
    save(f, "design", book)


def panel(f, x, y, w, h, title, labels):
    ax = f.add_axes([x, y, w, h])
    ax.set_title(title, fontsize=13, weight="bold", loc="left", pad=18)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.tick_params(length=0, labelsize=10.8, pad=6)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    return ax


def screen(book):
    pick = policy()
    ranking = rows("policies")
    source = {r["arm"]: r for r in rows("screen") if r["phase"] != "placement"}
    chosen = pick["arm"]
    labels = [NAMES[r["arm"]] for r in ranking]
    f = sheet(
        "SELECTION    /    EARLY WINDOWS",
        "Which loads should qualify for A, and how many consumers fit?",
        f"The highest-IPC list policy was ‘{NAMES[chosen]}’. The sweep changed eligibility, cutoffs and list width with all neural weights fixed.",
        "Eight early windows at seed 811. Higher IPC ranks first. DRAM includes reads and writes. A share is the fraction of issued ML requests from A.",
    )
    for j, (key, title, x, width) in enumerate(
        (
            ("ipc", "IPC", 0.222, 0.212),
            ("dram", "DRAM bytes per kinst", 0.49, 0.195),
            ("a_sent_pct", "A share of ML issues", 0.748, 0.194),
        )
    ):
        ax = panel(f, x, 0.186, width, 0.503, title, labels if j == 0 else [""] * len(labels))
        vals = [float(r[key] if key in r else source[r["arm"]][key]) for r in ranking]
        lo = min(vals) * 0.99 if j < 2 else 0
        span = max(max(vals) - lo, 0.01)
        ax.set_xlim(lo - span * 0.04, lo + span * 1.37)
        for i, (v, r) in enumerate(zip(vals, ranking, strict=True)):
            c = TEAL if r["arm"] == chosen else (COBALT if int(r["witness"]) >= 0 else DIM)
            ax.plot([lo, v], [i, i], color=GRID, lw=1.2)
            ax.plot(v, i, "o", color=c, ms=6)
            fmt = [f"{v:.5f}", f"{v:,.0f}", f"{v:.2f}%"][j]
            ax.text(
                v + span * 0.035,
                i,
                fmt,
                va="center",
                color=c,
                size=10,
                weight="bold" if r["arm"] == chosen else "normal",
            )
        ax.set_xticks([])
    save(f, "selection", book)


def paired(book, placement):
    scopes = workloads() + ["all"]
    panels = [data(w) for w in scopes]
    labels = [label(w) for w in scopes]
    if placement:
        f = sheet(
            "DESTINATION    /    LATER WINDOWS",
            "Where should the same ML prefetcher send its requests?",
            "All changes are relative to L2. Mixed keeps B’s root and intermediate fields in L2 and sends final lines to the LLC.",
            "Dots show the five-seed mean. Whiskers span one sample standard deviation. The bottom row uses a geometric change across the eight windows per seed.",
        )
        lines = [("llc", "l2", "All to LLC", AMBER), ("leaf", "l2", "Mixed", TEAL)]
    else:
        f = sheet(
            "MECHANISMS    /    LATER WINDOWS",
            "What does the extra work buy?",
            "Each comparison changes one design choice at L2. Both alternatives keep the same ordering and relation table as the selected policy.",
            "Changes are relative to the simpler configuration in each pair. Error bars show variability across the five trained models on identical workloads.",
        )
        a_on = policy()["config"][2] >= 0
        lines = [
            ("l2", "one_line", "Allow a list instead of one output", TEAL),
            (("l2" if a_on else "toggle_a"), ("toggle_a" if a_on else "l2"), "Enable A", COBALT),
        ]
    for j, (arm, base, name, color) in enumerate(lines):
        x = 0.132 + 0.32 * j
        f.text(x, 0.73, "●", color=color, size=15)
        f.text(x + 0.017, 0.732, name, color=color, size=11.5, weight="bold")
    for j, (metric, title) in enumerate(
        [
            ("ipc", "IPC change (%)   ·   higher is faster"),
            ("dram", "DRAM change (%)   ·   lower uses less traffic"),
        ]
    ):
        ax = panel(
            f, 0.132 + 0.433 * j, 0.196, 0.38, 0.45, title, labels if j == 0 else [""] * len(scopes)
        )
        ax.axvline(0, color=INK, lw=1)
        ax.axhspan(len(labels) - 1.5, len(labels) - 0.5, fc=GRID, alpha=0.52)
        for a, (arm, base, name, c) in enumerate(lines):
            k = metric + "_vs_" + base
            for i, panel_data in enumerate(panels):
                avg, sd = panel_data[arm][k], panel_data[arm][k + "_sd"]
                ax.errorbar(
                    avg,
                    i + (0.143 if a else -0.143),
                    xerr=sd,
                    fmt="o",
                    color=c,
                    ms=6.5,
                    elinewidth=1.65,
                    capsize=3,
                )
        ax.margins(x=0.08)
    save(f, "placement" if placement else "mechanisms", book)


def quality(book):
    f = sheet(
        "ACCURACY    /    COVERAGE    /    TIMING",
        "Which predictions helped, and were they early enough?",
        "The first two panels follow supplemental requests. The third follows Fast’s late or missed loads in the fixed private-cache cohort.",
        "A useful LLC request can still leave a private miss. Each score pools eight windows per seed, then averages the five seeds. D32 has one deterministic run per window.",
    )
    source = {
        r["arm"]: r for r in rows("quality") if r["unit"] == "supplement" and r["scope"] == "all"
    }
    names = {
        "conventional": "D32",
        "joint": "Previous A + B",
        "b_only": "Previous B only",
        "toggle_a": "New B without A",
        "one_line": "A + single output",
        "l2": "A + list, L2",
        "leaf": "A + list, mixed",
        "llc": "A + list, LLC",
    }
    for j, (key, title, unit) in enumerate(
        [
            ("accuracy", "Useful accuracy", "Timely first uses / issues"),
            ("timeliness", "Timeliness", "Timely / (timely + late)"),
            ("gap_coverage", "Private gap coverage", "Fast gaps now timely / Fast gaps"),
        ]
    ):
        ax = panel(
            f,
            0.169 + 0.271 * j,
            0.222,
            0.238,
            0.447,
            title,
            list(names.values()) if j == 0 else [""] * len(names),
        )
        ax.set_xlabel(unit + " (%)", fontsize=10.5, labelpad=9)
        for i, a in enumerate(names):
            v = float(source[a][key])
            sd = float(source[a][key + "_sd"])
            c = COLORS.get(a, INK if a == "conventional" else DIM)
            ax.barh(i, v, height=0.5, color=c)
            ax.errorbar(v, i, xerr=sd, fmt="none", color=INK, capsize=2, lw=1.2)
            ax.text(v + sd + 2, i, f"{v:.1f}", va="center", color=c, size=10.4, weight="bold")
        ax.set_xlim(0, 107)
        ax.set_xticks([0, 25, 50, 75, 100])
    save(f, "quality", book)


def routes(book, records, preview=False):
    active = [r for r in records if r["arm"] == "l2"]
    other = {(r["window"], r["seed"]): r for r in records if r["arm"] == "toggle_a"}
    seeds = sorted({r["seed"] for r in active}, key=int)
    windows = list(dict.fromkeys(r["window"] for r in sorted(active, key=lambda q: q["window"])))
    f = sheet(
        ("PRELIMINARY    /    " if preview else "L2    /    ") + str(len(seeds)) + " SEEDS",
        "Which workloads use A and B?",
        "A sends local lines. B can turn one returned field into several addresses. The last column compares IPC with A enabled and disabled.",
        "A issues and additional B addresses are means per window. B counts distinct extra first-hop addresses before translation. Each dot is one paired seed.",
    )
    groups = [[r for r in active if r["window"] == w] for w in windows]
    assert len(other) == len(active) and all(len(g) == len(seeds) for g in groups)
    for j, (key, title, c) in enumerate(
        [
            ("learned_local_sent", "A  ·  Requests issued", COBALT),
            ("learned_list_children", "B  ·  Extra addresses", TEAL),
        ]
    ):
        ax = panel(
            f,
            0.132 + 0.27 * j,
            0.2,
            0.47 / 2,
            0.46,
            title,
            [label(w) for w in windows] if j == 0 else [""] * len(windows),
        )
        values = [mean(int(r.get(key) or 0) for r in g) for g in groups]
        largest = max(values)
        for i, v in enumerate(values):
            ax.barh(i, v, height=0.45, color=c)
            ax.text(
                v + 0.025 * largest, i, f"{v:,.0f}", va="center", size=10.6, weight="bold", color=c
            )
        ax.set_xlim(0, largest * 1.42)
        ax.set_xticks([])
    ax = panel(f, 0.688, 0.2, 0.254, 0.46, "IPC change from enabling A (%)", [""] * len(windows))
    ax.axvline(0, lw=1, color=DIM)
    for i, g in enumerate(groups):
        for j, r in enumerate(g):
            paired = other[r["window"], r["seed"]]
            val = 100 * (float(paired["online_ticks"]) / float(r["online_ticks"]) - 1)
            ax.plot(
                val,
                i + (j - (len(seeds) - 1) / 2) * 0.12,
                "o",
                color=COBALT if val >= 0 else AMBER,
                ms=6,
                alpha=0.85,
            )
    ax.margins(x=0.09)
    save(f, "routes", book)


def permission(book):
    f = sheet(
        "BETWEENNESS CENTRALITY    /    L2",
        "The same producer can lead to very different work",
        "Each row uses a separate training seed. Both runs can remember two consumers. Only the green run may produce a second first-hop address.",
        "The left panel counts grants among completed list decisions in BC Kron. The right panel compares measured IPC on the same checkpoint and seed.",
    )
    items = [r for r in rows("consumers") if "_bc_" in r["window"] and r["rank"] == "1"]
    assert len(items) == int(data()["l2"]["seeds"])
    items.sort(key=lambda r: int(r["seed"]))
    ax = panel(f, 0.122, 0.203, 0.31, 0.436, "List permissions", [r["seed"] for r in items])
    ax.set_xlabel("Share of scored lists granted (%)", labelpad=8)
    ax.set_ylabel("Training seed", labelpad=9)
    ax.set_xlim(0, 116)
    ax.set_xticks([0, 25, 50, 75, 100])
    for i, r in enumerate(items):
        v = 100 * int(r["window_list_granted"]) / int(r["window_list_scored"])
        ax.barh(i, v, height=0.41, color=PURPLE)
        ax.text(v + 2, i, f"{v:.1f}%", va="center", size=11, color=PURPLE)
    ax = panel(f, 0.523, 0.203, 0.41, 0.436, "IPC with one or two outputs", [""] * len(items))
    ax.set_xlabel("Instructions per cycle", labelpad=8)
    for i, r in enumerate(items):
        x, y = float(r["window_ipc_one"]), float(r["window_ipc_list"])
        ax.plot([x, y], [i, i], color=GRID, lw=4, zorder=1)
        for val, c, v, desc in ((x, COBALT, 0.23, "One"), (y, TEAL, -0.23, "List")):
            ax.plot(val, i, "o", ms=9, mec="white", mew=1, color=c)
            ax.text(
                val,
                i + v,
                f"{desc}  {val:.4f}",
                ha="center",
                va="center",
                size=10.2,
                color=c,
                weight="bold",
            )
    ax.margins(x=0.18)
    save(f, "permission", book)


def effects(book):
    f = sheet(
        "ATTRIBUTION    /    L2",
        "Which change earned its place?",
        "Each row compares otherwise matched runs. The two middle pairs repeat the list and A comparisons with the other feature switched on or off.",
        "Mean paired change ± one standard deviation across five seeds. The combined change compounds the individual ratios for each seed.",
    )
    descriptions = {
        "threshold": "Recalibrate B alone",
        "capacity": "Remember a second relation",
        "list_without_a": "Emit a list with A off",
        "a_with_list": "Enable A with a list",
        "a_without_list": "Enable A with one output",
        "list_with_a": "Emit a list with A on",
        "combined": "All changes vs. original B only",
    }
    records = {r["effect"]: r for r in rows("effects") if r["scope"] == "all"}
    for j, (key, title) in enumerate(
        [("ipc_pct", "IPC change (%)"), ("dram_pct", "DRAM change (%)")]
    ):
        ax = panel(
            f,
            0.262 + 0.365 * j,
            0.18,
            0.18,
            0.505,
            title,
            list(descriptions.values()) if j == 0 else [""] * len(records),
        )
        ax.axvline(0, color=DIM, lw=1)
        ax.axhspan(5.5, 6.5, fc=GRID, alpha=0.52)
        for i, (tag, name) in enumerate(descriptions.items()):
            avg, sd = (float(records[tag][k]) for k in (key, key + "_sd"))
            color = TEAL if tag.startswith("list_") else COBALT if tag.startswith("a_") else INK
            ax.errorbar(avg, i, xerr=sd, fmt="o", color=color, capsize=4, elinewidth=1.65, ms=7)
            ax.text(
                1.07,
                i,
                f"{avg:+.2f} ± {sd:.2f}",
                va="center",
                transform=ax.get_yaxis_transform(),
                size=11.5,
                weight="bold" if tag == "combined" else "normal",
                color=color,
            )
        ax.margins(x=0.11)
    save(f, "effects", book)


def comparison(book):
    all_data = data()
    winner = json.loads((OUT / "destination.json").read_text())["arm"]
    f = sheet(
        "SYSTEM    /    LATER WINDOWS",
        "Where do the cycles and memory requests go?",
        "The early placement sweep selected "
        + NAME[winner]
        + ". Each column uses the same routing policy and five sets of trained weights.",
        "Coverage uses the original no-prefetch L2 miss cohort. An LLC first use can still be an L2 miss. Net timely change counts private hits only.",
    )
    lines = [
        ("IPC vs. Stride + SPP", "ipc_vs_fast", "{:+.2f}%"),
        ("IPC vs. conventional D32", "ipc_vs_conventional", "{:+.2f}%"),
        ("DRAM vs. Stride + SPP", "dram_vs_fast", "{:+.2f}%"),
        ("DRAM vs. conventional D32", "dram_vs_conventional", "{:+.2f}%"),
        ("Requests at L2  /  LLC", ("issued_btu_l2", "issued_btu_l3"), "{:,.0f}"),
        ("Private timely gained  /  lost", ("gained", "lost"), "{:,.0f}"),
        ("Net private timely change", "net", "{:+,.0f}"),
        ("ML first uses at LLC", "marked_l3", "{:,.0f}"),
        ("L2 demand misses per kinst", "l2_demand_misses_per_ki", "{:.2f}"),
        ("Cycles per L2 demand miss", "l2_demand_miss_cycles", "{:.1f}"),
        ("In service at L2  /  LLC", ("l2_in_service", "l3_in_service"), "{:.2f}"),
        ("ML queue occupancy", "issuer_mean", "{:.3f}"),
    ]
    for j, a in enumerate(ARMS):
        f.text(
            0.487 + 0.185 * j, 0.71, NAME[a], size=14, color=COLORS[a], weight="bold", ha="center"
        )
    for i, (desc, k, fmt) in enumerate(lines):
        y = 0.658 - i * 0.044
        if i in (0, 4, 8):
            f.add_artist(
                plt.Line2D([0.052, 0.942], [y + 0.032] * 2, transform=f.transFigure, color=GRID)
            )
        f.text(0.054, y, desc, size=11.8, weight="bold" if i in (0, 4, 8) else "normal")
        for j, a in enumerate(ARMS):
            r = all_data[a]
            value = (
                "   /   ".join(fmt.format(r[n]) for n in k)
                if isinstance(k, tuple)
                else fmt.format(r[k])
            )
            f.text(
                0.487 + 0.185 * j,
                y,
                value,
                size=11.8,
                ha="center",
                color=COLORS[a],
                weight="bold" if i in (0, 1, 2, 3, 6) else "normal",
            )
    save(f, "comparison", book)


def exposure(book):
    f = sheet(
        "MATCHED LOADS    /    L2",
        "What do the neural and conventional predictors reach?",
        "Start with loads that Fast missed or reached late. Each load belongs to one row according to whether it was timely with the two supplements.",
        "Weighted by the original Fast wait from ROB head to data return. These fixed reference cycles describe exposure. They cannot establish cycles saved.",
    )
    groups = ["new_only_vs_d32", "d32_only_vs_new", "both_vs_d32", "neither_vs_d32"]
    names = ["Only A + list", "Only D32", "Both", "Neither"]
    r = next(x for x in rows("overlap") if x["window"] == "all")
    for j, (key, title, unit) in enumerate(
        [
            ("", "Share of Fast gaps", "Loads (%)"),
            ("_cycles", "Share of baseline wait", "Fast wait (%)"),
            ("per", "Mean wait per load", "Fast cycles"),
        ]
    ):
        ax = panel(
            f, 0.17 + 0.272 * j, 0.302, 0.208, 0.36, title, names if j == 0 else [""] * len(names)
        )
        ax.set_xlabel(unit, labelpad=8)
        for i, k in enumerate(groups):
            val = (
                float(r[k + "_cycles"]) / float(r[k])
                if key == "per"
                else 100 * float(r[k + key]) / float(r["fast_gap" + key])
            )
            c = [COBALT, TEAL, PURPLE, DIM][i]
            ax.barh(i, val, height=0.45, color=c)
            ax.text(
                val + (2 if key == "per" else 1),
                i,
                f"{val:.1f}",
                va="center",
                size=11,
                weight="bold",
                color=c,
            )
        ax.set_xlim(0, 110 if key == "per" else 52)
    f.text(0.17, 0.19, "Fast gaps", color=DIM, weight="bold", size=12)
    f.text(0.27, 0.19, f"{float(r['fast_gap']):,.0f}", color=INK, size=13)
    f.text(0.44, 0.19, "Neural only", color=COBALT, weight="bold", size=12)
    f.text(0.56, 0.19, f"{float(r[groups[0]]):,.0f}", color=INK, size=13)
    f.text(0.713, 0.19, "D32 only", color=TEAL, weight="bold", size=12)
    f.text(0.818, 0.19, f"{float(r[groups[1]]):,.0f}", color=INK, size=13)
    save(f, "exposure", book)


def local_path(book):
    f = sheet(
        "LOCAL PREDICTION    /    L2",
        "Where do the CNN evaluations turn into requests?",
        "Five-seed means from the live system. The first two columns count completed evaluations. Each nonempty plan can produce up to four packets.",
        "The bounded feedback directory records tagged load uses. It can lose tags and does not measure the causal effect of A on IPC.",
    )
    measures = [
        ("a_evaluated", "Evaluations", 0.30),
        ("nonempty", "Nonempty plans", 0.473),
        ("local_sent", "Packets issued", 0.643),
        ("use_local", "Tagged uses", 0.80),
        ("ipc", "IPC with A", 0.91),
    ]
    for k, title, x in measures:
        f.text(x, 0.702, title, ha="right", color=INK, size=12, weight="bold")
    for i, scope in enumerate(workloads() + ["all"]):
        y = 0.641 - 0.054 * i
        r = data(scope)["l2"]
        r["nonempty"] = r["a_evaluated"] - r["abstain"]
        r["ipc"] = r["ipc_vs_toggle_a"]
        bold = "bold" if scope == "all" or "bfs_urand" in scope else "normal"
        if scope == "all":
            f.add_artist(
                plt.Line2D([0.052, 0.932], [y + 0.036] * 2, transform=f.transFigure, color=GRID)
            )
        f.text(0.056, y, label(scope), weight=bold, size=12.3)
        for k, _, x in measures:
            color = INK
            if k == "ipc":
                color = TEAL if r[k] > 0 else AMBER
            elif k == "use_local":
                color = COBALT
            v = f"{r[k]:+.2f}%" if k == "ipc" else f"{r[k]:,.0f}"
            f.text(x, y, v, ha="right", color=color, size=12.3, weight=bold)
    save(f, "local_path", book)


def local_fit(book):
    f = sheet(
        "A    /    OFFLINE REFIT",
        "Can a better distance ranking cover what Fast and B miss?",
        "The first panel uses each model’s cutoff. The others match the early winner’s proposal count per window. The holdout excludes each algorithm from A training.",
        "Mean ± SD over five seeds. Dashed lines show distance counts alone under opposite time orders for ties. Full-window ranking is an offline diagnostic.",
    )
    keys = [
        ("prior", "shared"),
        ("fast", "shared"),
        ("residual", "shared"),
        ("residual", "position"),
        ("residual", "service"),
        ("residual", "pace"),
    ]
    names = [
        "Earlier label",
        "Fast gaps",
        "Fast + B gaps",
        "+ Position",
        "+ Service",
        "+ Step and interval",
    ]
    table = {
        (r["label"], r["mode"], r["training"]): r
        for r in rows("local_windows")
        if r["window"] == "all"
    }
    for j, (mode, metric, title) in enumerate(
        [
            ("full", "targets", "Early cutoff"),
            ("full", "policy_targets", "Matched budget"),
            ("omit", "policy_targets", "Holdout, matched budget"),
        ]
    ):
        ax = panel(
            f, 0.196 + j * 0.272, 0.239, 0.171, 0.422, title, names if j == 0 else [""] * len(names)
        )
        high = max(
            float(table[(*k, mode)][metric]) + float(table[(*k, mode)][metric + "_sd"])
            for k in keys
        )
        if j:
            for field in ("policy_count_only", "policy_count_reverse"):
                count_only = float(table[(*keys[0], mode)][field])
                ax.axvline(count_only, color=INK, ls="--", lw=1.2, zorder=4)
                high = max(high, count_only)
        ax.set_xlim(0, max(1, high) * 1.06)
        ax.set_xlabel("Timely targets", labelpad=8)
        ax.ticklabel_format(axis="x", style="plain")
        ax.locator_params(axis="x", nbins=4)
        for i, k in enumerate(keys):
            row = table[(*k, mode)]
            avg, sd = [float(row[metric + suffix]) for suffix in ["", "_sd"]]
            c = DIM if i < 2 else TEAL if i == 2 else COBALT
            ax.barh(i, avg, height=0.45, color=c, alpha=0.82)
            ax.errorbar(avg, i, xerr=sd, fmt="none", color=INK, capsize=4, lw=1.2)
            ax.text(
                1.035,
                i,
                f"{avg:,.0f} ± {sd:,.0f}",
                transform=ax.get_yaxis_transform(),
                va="center",
                size=10.2,
                color=c,
            )
    save(f, "local_fit", book)


def proposal(book):
    f = sheet(
        "NEXT EXPERIMENT    /    PROPOSAL",
        "One decision for the root, one for each distinct line",
        "Fast stays on. A can act as soon as its own score is ready. A future B prediction cannot block it until a concrete address is known.",
        "Only the A readouts are compared offline here. The split gate, source-specific history and earlier cross-path merge still need an end-to-end test.",
    )
    ax, box, line = diagram(f)
    box(
        0.5,
        24,
        19.5,
        14,
        "Local history",
        "Fast late or miss\nA tagged use\nB use kept separate\nStep and service",
        COBALT,
    )
    box(
        0.5,
        3,
        19.5,
        14,
        "B discovery",
        "Cross-attention\nVerified relations\nProducer step\nConsumer histories",
        TEAL,
    )
    box(
        24,
        24,
        19.5,
        14,
        "A gate",
        "MLP scores the chance\nthat a local prediction\ncan add a timely line\nabove Fast and B.",
        PURPLE,
    )
    box(
        24,
        3,
        19.5,
        14,
        "Root gate",
        "MLP sees evidence\nfrom both consumers.\nCan either justify\nthe shared read?",
        PURPLE,
    )
    box(
        47.5,
        24,
        20,
        14,
        "A distances",
        "Five-tap CNN\nRank nearby bins\nAllow several lines\nor return none",
        COBALT,
    )
    box(
        47.5,
        3,
        20,
        14,
        "B addresses",
        "Read future root once\nWait for actual value\nApply both transforms\nRetain continuations",
        TEAL,
    )
    box(
        71.5,
        3,
        15,
        14,
        "Child choice",
        "One score per\ndistinct child\nReuse weights\nacross edges",
        PURPLE,
    )
    box(
        71.5, 24, 15, 14, "Line check", "Merge known\nrequests from\nboth paths\nKeep earliest", INK
    )
    box(
        90,
        3,
        9.6,
        35,
        "Issuer",
        "Shared\nslots\n\nCheck\ncache,\nqueue,\nMSHR\n\nRebook\nif busy\n\nL2",
        INK,
    )
    for y, c in [(31, COBALT), (10, TEAL)]:
        for x in [20, 43.5, 67.5]:
            line((x, y), (x + 4, y), c=c)
    line((79, 17), (79, 24), c=TEAL)
    line((86.5, 31), (90, 31))
    ax.text(
        34,
        20.55,
        "Delayed feedback updates per-PC state. Network weights stay frozen.",
        ha="center",
        va="center",
        size=11,
        weight="bold",
        color=DIM,
    )
    save(f, "proposal", book)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", action="store_true")
    args = parser.parse_args()
    if args.design:
        design(None)
        return
    with PdfPages(
        OUT / "Address-Lists.pdf", metadata={"Title": "Neural prefetching across cache levels"}
    ) as book:
        design(book)
        if (OUT / "quality.csv").exists():
            quality(book)
        screen(book)
        if (OUT / "effects.csv").exists():
            effects(book)
        paired(book, False)
        routes(book, rows("later"))
        permission(book)
        paired(book, True)
        comparison(book)
        if (OUT / "overlap.csv").exists():
            exposure(book)
        local_path(book)
        if (OUT / "local_windows.csv").exists():
            local_fit(book)
        proposal(book)


if __name__ == "__main__":
    main()
