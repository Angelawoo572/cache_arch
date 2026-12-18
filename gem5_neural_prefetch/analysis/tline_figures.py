"""Plot the marginal effect of the timeline separately from the whole system."""
import argparse
import csv
from pathlib import Path
from math import sqrt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


OUT = Path(__file__).resolve().parents[1] / "measurement/brain/timeline"
INK, MUTE, RULE = "#18334B", "#4B6578", "#DCE5E9"
JADE, RED, BLUE = "#067D73", "#B64A21", "#2956A2"
PALE, GRAY = "#EDF4FC", "#F2F6F8"
LABELS = {"self": "Self-attention · 1 head", "self2": "Self-attention · 2 heads",
          "cross": "Cross-attention", "gru": "GRU", "lstm": "LSTM",
          "tcn": "TCN", "tgnn": "Temporal GNN", "mlp": "MLP"}
SHORT = {"walk_test": "List · 98,304", "unseen_walk": "List · 114,688",
         "unseen_tree": "Tree · 393,216", "bucket_test": "Deeper hash", "radix4": "4-way trie"}


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def color(v):
    return JADE if v > 0 else RED if v < 0 else MUTE


def value(v, signed=True):
    if v == "":
        return "—"
    n = float(v)
    if n == 0:
        return "0"
    sign = "−" if n < 0 else "+" if signed else ""
    if abs(n) < .0001:
        return sign + f"{abs(n):.1e}"
    places = 4 if abs(n) < .01 else 3 if abs(n) < 1 else 2
    return sign + f"{abs(n):.{places}f}"


def canvas(width, height):
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def text(ax, x, y, msg, size=10, c=INK, bold=False, ha="left"):
    ax.text(x, y, msg, size=size, ha=ha, va="center", color=c,
            weight="bold" if bold else "normal")


def band(ax, x, y, w, h, c, alpha=1):
    ax.add_patch(Rectangle((x, y), w, h, color=c, linewidth=0, alpha=alpha, zorder=-2))


def save(fig, stem):
    fig.savefig(OUT / (stem + ".png"), dpi=160, facecolor="white")
    plt.close(fig)


def focus(windows, summary):
    groups = {r["arm"]: r for r in summary if r["group"] == "all"}
    kinds = list(groups)
    names = list(dict.fromkeys(r["name"] for r in windows))
    results = {(r["arm"], r["name"]): r for r in windows}
    assert set(kinds) == set(LABELS) and set(names) == set(SHORT)
    count = sum(int(r["runs"]) for r in groups.values())
    fits = count // len(kinds) // len(names)
    fig, ax = canvas(14.8, 10.55)
    text(ax, .49, .43, "Does a learned timeline improve A?", 21, bold=True)
    text(ax, .5, .85, f"{count} gem5 runs   ·   {fits} paired fits per input   ·   "
         "Each model extends the same Fast, Indicator, A and B system.", 11.5, MUTE)
    text(ax, .5, 1.38, "IPC CHANGE FROM THE PREVIOUS FULL SYSTEM  (%)", 11, BLUE, True)
    text(ax, 14.3, 1.38, "Faster", 10.5, JADE, True, "right")
    text(ax, 13.45, 1.38, "Slower", 10.5, RED, True, "right")
    text(ax, .5, 1.8, "Timeline model", 10, MUTE, True)
    start, step = 3.07, 1.877
    for j, n in enumerate(names + ["all"]):
        text(ax, start + step * (j + .5), 1.8, SHORT.get(n, "Geomean"), 10, MUTE, True, "center")
    bound = max(abs(float(r["ipc_vs_prior_pct"])) for r in windows) or 1
    for i, k in enumerate(kinds):
        y = 2.25 + .5 * i
        text(ax, .5, y, LABELS[k], 10.8, INK, True)
        for j, r in enumerate([results[k, n] for n in names] + [groups[k]]):
            x = start + step * (j + .5)
            v = float(r["ipc_vs_prior_pct"])
            sd = value(r["sd_vs_prior_pp"], signed=False)
            band(ax, x - step/2 + .01, y - .24, step - .02, .48,
                 color(v), .045 + .18 * sqrt(abs(v)/bound))
            text(ax, x, y - .087, value(v), 11.2, color(v), True, "center")
            text(ax, x, y + .11, f"± {sd}", 9.1, MUTE, ha="center")
    text(ax, .5, 6.28, "Values show geometric mean IPC changes. The smaller number is the standard "
         "deviation across paired fits in percentage points.", 10, MUTE)
    text(ax, .5, 6.83, "COST AND COVERAGE ACROSS THE FIVE INPUTS", 11, BLUE, True)
    cols = [(4.22, "IPC vs MLP (%)"), (5.57, "Model (B)"), (6.62, "Cycles"),
            (8.16, "MACs / load"), (9.58, "Gained"), (10.95, "Lost"),
            (12.35, "Net timely"), (14.3, "DRAM change (%)")]
    text(ax, .5, 7.21, "Timeline model", 9.7, MUTE, True)
    for x, label in cols:
        text(ax, x, 7.21, label, 9.7, MUTE, True, "right")
    for i, k in enumerate(kinds):
        r = groups[k]
        y = 7.54 + i * .306
        if i % 2 == 0:
            band(ax, .43, y - .145, 13.95, .29, GRAY)
        text(ax, .5, y, LABELS[k], 10)
        v, net = float(r["ipc_vs_mlp_pct"]), float(r["net"])
        data = [value(v), r["network_bytes"], r["model_cycles"], value(r["tl_macs_per_load"], False),
                *(f"{float(r[z]):,.1f}" for z in ("gained", "lost", "net")), value(r["dram_vs_prior_pct"])]
        for j, ((x, _), msg) in enumerate(zip(cols, data)):
            c = color(v) if j == 0 else color(net) if j == 6 else INK
            text(ax, x, y, msg, 10.1, c, j in (0, 6), "right")
    text(ax, .5, 10.07, "Model bytes include the network image, state and scratch. Cycles cover one update "
         "before queuing. MACs count timeline work per retired load.", 9.6, MUTE)
    text(ax, .5, 10.31, "Gained and lost count NoPF misses that changed timely status relative to "
         "the previous system, averaged over fits. DRAM uses pooled bytes per instruction.", 9.6, MUTE)
    save(fig, "focus_ipc")


def transfer(windows, summary, prefix="transfer"):
    kind, = {r["arm"] for r in windows}
    overall, = [r for r in summary if r["group"] == "all"]
    n = len(windows)
    assert n == int(overall["inputs"]) == len({r["name"] for r in windows})
    fig, ax = canvas(15.35, 3.95 + n * .337)
    text(ax, .5, .45, f"Full-system IPC across {n} inputs", 21, bold=True)
    text(ax, .51, .90, f"{LABELS[kind]} {'with walk priority' if prefix=='priority' else 'timeline'}   ·   {overall['runs']} gem5 runs   ·   "
         "Prior includes Fast, both gates, the existing A and B. Fast runs Stride and SPP.", 11.5, MUTE)
    text(ax, .51, 1.42, "INPUT", 10.5, BLUE, True)
    text(ax, 4.35, 1.42, "IPC", 10.5, BLUE, True)
    text(ax, 7.68, 1.42, "TIMELINE EFFECT", 10.5, BLUE, True)
    text(ax, 12.0, 1.42, "FULL SYSTEM", 10.5, BLUE, True)
    heads = [(5.04, "Fast"), (6.1, "Prior"), (7.18, "New"), (10.39, "vs prior (%)"),
             (11.49, "SD (pp)"), (13.13, "vs Fast (%)"), (14.86, "vs NoPF (%)")]
    text(ax, .52, 1.81, "Family", 10, MUTE, True)
    text(ax, 1.92, 1.81, "Program or size", 10, MUTE, True)
    for x, label in heads:
        text(ax, x, 1.81, label, 10, MUTE, True, "right")
    x0 = 8.43
    bound = max(abs(float(r["ipc_vs_prior_pct"])) for r in windows) or 1
    text(ax, x0, 1.81, "0", 9.8, MUTE, True, "center")
    last = None
    for i, r in enumerate(windows + [overall]):
        total = i == n
        y = 2.18 + i * .337 + (.17 if total else 0)
        family = r.get("family")
        if total or i % 2 == 0:
            band(ax, .43, y - .16, 14.51, .32, PALE if total else GRAY)
        if total:
            text(ax, .52, y, "Geomean across all inputs", 10.3, BLUE, True)
        else:
            if last != family:
                text(ax, .52, y, family, 10.2, BLUE, True)
                ax.plot([.43, 14.94], [y - .17] * 2, lw=.65, color=RULE)
                last = family
            suffix = " *" if r["name"] == "tree" else " †" if not int(r["same_values"]) else ""
            text(ax, 1.92, y, " ".join(r["description"].split()) + suffix, 10.3)
        v = float(r["ipc_vs_prior_pct"])
        bar = v * .815 / bound
        band(ax, min(x0, x0 + bar), y - .088, abs(bar), .176, color(v))
        data = [*(f"{float(r[k]):.4f}" for k in ("fast_ipc", "prior_ipc", "ipc")),
                value(v), value(r["sd_vs_prior_pp"], False),
                value(r["ipc_vs_fast_pct"]), value(r["ipc_vs_nopf_pct"])]
        for j, ((x, _), msg) in enumerate(zip(heads, data)):
            text(ax, x, y, msg, 10.3, color(v) if j == 3 else INK, total or j == 3, "right")
    ax.plot([x0] * 2, [2.01, y + .14], lw=.7, color=MUTE)
    text(ax, .51, y + .46, "Bars use a common linear scale. SD shows fit-to-fit variation "
         "in the IPC change relative to the prior system. Each input has equal weight.", 9.8, MUTE)
    text(ax, .51, y + .76, "* Original tree used in earlier design work.   † NoPF and Fast "
         "returned different values on these inputs. Every committed load PC and address matched.", 9.8, MUTE)
    save(fig, prefix + "_ipc")



def tradeoffs(windows, summary, prefix="transfer"):
    names = list(dict.fromkeys(r["family"] for r in windows)) + ["all"]
    index = {r["group"]: r for r in summary}
    groups = [index[n] for n in names]
    fig, ax = canvas(14.5, 9.25)
    text(ax, .49, .43, "How often can A use a remembered path?", 20, bold=True)
    text(ax, .5, .89, f"{LABELS[groups[0]['arm']]} {'with walk priority' if prefix=='priority' else 'timeline'}   ·   A miss can trigger a lookup. "
         "Hits still compete for the shared MACs and issue ports.", 11.5, MUTE)
    for y0, title, cols in (
        (1.46, "FROM HISTORY LOOKUP TO PROPOSAL", (
            (3.57, "Hits (%)", "tl_hit_pct"), (5.20, "Scored (%)", "tl_updates_pct"),
            (6.94, "Old rows (%)", "tl_old_pct"), (8.68, "Wait (cycles)", "tl_wait_per_update"),
            (11.09, "Timeline MACs / load", "tl_macs_per_load"),
            (13.94, "Proposals / 1k loads", "tl_proposals_per_kl"))),
        (5.28, "CHANGE FROM THE PREVIOUS FULL SYSTEM", (
            (3.57, "Gained", "gained"), (5.20, "Lost", "lost"), (6.94, "Net timely", "net"),
            (8.68, "DRAM (%)", "dram_vs_prior_pct"),
            (11.09, "CPU cycles saved", "cycles_saved"),
            (13.94, "IPC (%)", "ipc_vs_prior_pct"))),
    ):
        text(ax, .5, y0, title, 11, BLUE, True)
        text(ax, .52, y0 + .39, "Input family", 10, MUTE, True)
        for x, label, _ in cols:
            text(ax, x, y0 + .39, label, 10, MUTE, True, "right")
        for i, r in enumerate(groups):
            y = y0 + .72 + i * .319
            all_rows = r["group"] == "all"
            if i % 2 == 0 or all_rows:
                band(ax, .42, y - .153, 13.6, .306, PALE if all_rows else GRAY)
            text(ax, .52, y, f"{names[i].capitalize()} ({r['inputs']})", 10.3,
                 BLUE if all_rows else INK, all_rows)
            for x, _, key in cols:
                v = r[key]
                c = color(float(v)) if key in ("net", "cycles_saved", "ipc_vs_prior_pct") else INK
                s = (f"{float(v):,.1f}" if key in ("gained", "lost", "net", "cycles_saved")
                     else value(v, key.endswith("_prior_pct")))
                text(ax, x, y, s, 10.3, c, all_rows, "right")
    text(ax, .5, 4.83, "Scored is the share of hits processed. Old rows are over 65,536 retired loads "
         "old when scored. Wait counts MAC queue cycles per update. A dash marks an empty denominator.", 9.15, MUTE)
    text(ax, .5, 8.84, "Gained and lost refer to NoPF misses. Counts are totals averaged over fits. "
         "DRAM uses bytes per instruction. IPC is the geometric mean of paired ratios.", 9.5, MUTE)
    save(fig, prefix + "_tradeoffs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("focus", "transfer", "priority"))
    mode = p.parse_args().mode
    windows = read(mode + "_windows")
    summary = read(mode + "_summary")
    if mode == "focus":
        focus(windows, summary)
    else:
        transfer(windows, summary, mode)
        tradeoffs(windows, summary, mode)
