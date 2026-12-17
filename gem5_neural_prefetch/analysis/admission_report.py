"""Compare the operating point with each baseline using the same eight windows."""

import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from paired_choices import compare, load

ROOT = Path(__file__).resolve().parents[1] / "measurement/brain"
OUT = ROOT / "admission"
ARM = "root_broad"
NAMES = {
    "fast": "Stride + SPP",
    "conventional": "D32",
    "fixed": "Original B cutoff",
    "rules": "Rules, same compute delay",
    "quick_rules": "Rules, neural compute removed",
}


def save(name, data):
    with (OUT / name).open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def paired():
    rows = load(ROOT / "producer/comparison_by_seed.csv")
    db = {(r["arm"], r["scope"], int(r["seed"])): r for r in rows}
    assert len(db) == len(rows)
    seeds = sorted({s for a, w, s in db if a == ARM})
    windows = sorted({w for a, w, s in db if a == ARM and w != "all"})
    assert len(windows) == 8 and len(seeds) == 5
    detail, summary = [], []
    for ref in NAMES:
        for w in ["all", *windows]:
            controls = [s for a, k, s in db if a == ref and k == w]
            assert len(controls) == 1 or sorted(controls) == seeds
            group = []
            for s in seeds:
                b = controls[0] if len(controls) == 1 else s
                d = compare(db[ARM, w, s], db[ref, w, b])
                group.append(d)
                detail.append(dict(window=w, control=ref, seed=s, reference_seed=b, **d))
            out = {
                "window": w,
                "control": ref,
                "fits": len(group),
                "wins": sum(d["ipc_pct"] > 0 for d in group),
            }
            for key in group[0]:
                out[key] = mean(r[key] for r in group)
                out[key + "_sd"] = stdev(r[key] for r in group)
            summary.append(out)
    save("paired_by_seed.csv", detail)
    save("paired.csv", summary)
    for r in summary:
        if r["window"] == "all":
            print(
                r["control"],
                *(
                    round(r[k], 4)
                    for k in ("ipc_pct", "ipc_pct_sd", "dram_pct", "cpu_cycles", "pending_cycles")
                ),
            )
    return {(r["window"], r["control"]): r for r in summary}


def permissions():
    rows = load(ROOT / "dual/later.csv")
    data = []
    for r in rows:
        if r["arm"] != ARM:
            continue
        item = {"window": r["window"], "seed": r["seed"]}
        for tag, field in (("a", "local_scored"), ("b", "linked_scored")):
            eligible = int(r["learned_" + field] or 0)
            passed = int(r["learned_pass_" + tag] or 0)
            assert 0 <= passed <= eligible
            item[tag + "_decisions"] = eligible
            item[tag + "_passed"] = passed
            item[tag + "_pct"] = 100 * passed / eligible if eligible else ""
        for k in ("local_sent", "roots_sent", "children_sent", "mac_indicator", "mac_a", "mac_b"):
            item[k] = int(r["learned_" + k] or 0)
        data.append(item)
    assert len(data) == 40 and len({(r["window"], r["seed"]) for r in data}) == 40
    for tag in ("a", "b"):
        hits = sum(d[tag + "_passed"] for d in data)
        total = sum(d[tag + "_decisions"] for d in data)
        print(tag, hits, total, round(100 * hits / total, 3))
    save("permissions.csv", data)


def label(w):
    if w == "all":
        return "All eight"
    _, prog, graph = w.split("__")[0].split("_")
    family = "Kron" if graph.startswith("kron") else "Urand"
    return ("PageRank" if prog == "pr" else prog.upper()) + " " + family


def draw(pairs):
    ink, muted, teal, rust = "#112f49", "#466479", "#00776f", "#b84b21"
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 6.2), sharey=True)
    fig.subplots_adjust(left=0.158, right=0.963, top=0.718, bottom=0.169, wspace=0.265)
    fig.text(
        0.035,
        0.918,
        "Where does the full neural design gain IPC?",
        fontsize=21,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.035,
        0.849,
        "Fast + Indicator + A + B     /     Same eight gem5 windows, three separate reference systems",
        fontsize=13,
        color=muted,
    )
    ws = sorted(
        {w for w, k in pairs if w != "all"},
        key=lambda w: pairs[w, "conventional"]["ipc_pct"],
        reverse=True,
    ) + ["all"]
    names = ["Conventional D32", "Rules at equal delay", "Rules without neural work"]
    for ax, ref, title in zip(axs, ("conventional", "rules", "quick_rules"), names, strict=True):
        ax.set_title(title, loc="left", fontsize=12, color=ink, pad=14, weight="bold")
        ax.axvline(0, color=muted, lw=0.9)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dfebf1", lw=0.7)
        ax.axhspan(-0.46, 0.46, color="#eef5f9", zorder=-3)
        ax.set_yticks(list(range(len(ws))), [label(w) for w in ws[::-1]])
        ax.set_ylim(-0.55, len(ws) - 0.5)
        lo, hi = 0, 0
        for i, w in enumerate(ws[::-1]):
            r = pairs[w, ref]
            x, sd = r["ipc_pct"], r["ipc_pct_sd"]
            c = teal if x > 0 else rust
            ax.hlines(i, 0, x, color=c, lw=2, alpha=0.6)
            ax.errorbar(x, i, xerr=sd, fmt="o", color=c, capsize=3, ms=6, lw=1.5)
            sign = 1 if x >= 0 else -1
            ax.annotate(
                f"{x:+.2f}",
                (x + sign * sd, i),
                xytext=(7 * sign, 0),
                textcoords="offset points",
                ha="left" if sign > 0 else "right",
                va="center",
                fontsize=9.4,
                color=ink,
                weight="bold" if i == 0 else "normal",
            )
            lo, hi = min(lo, x - sd), max(hi, x + sd)
        pad = 0.245 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.locator_params(axis="x", nbins=5)
        ax.tick_params(axis="both", length=0, pad=7, labelcolor=muted)
        ax.spines[:].set_visible(False)
    fig.text(
        0.035,
        0.047,
        "Points show mean IPC change ± one sample SD across five fits. Each fit gives equal weight to all eight windows in its geometric mean.",
        fontsize=10.3,
        color=muted,
    )
    fig.savefig(OUT / "ipc.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    permissions()
    draw(paired())
