"""Compare the operating point with each baseline using the same eight windows."""

import csv
from pathlib import Path
from statistics import geometric_mean, mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1] / "measurement/brain"
OUT = ROOT / "admission"
ARM = "root_broad"
NAMES = {
    "fast": "Fast (Stride + SPP)",
    "conventional": "Conventional D32",
    "fixed": "Original B cutoff",
}
METRICS = {
    "ipc_vs_d32": "ipc_pct",
    "dram_vs_d32": "dram_pct",
    "acc": "accuracy_pp",
    "coverage": "coverage_pp",
    "timeliness": "timeliness_pp",
    "net": "net_loads",
    "elapsed": "cpu_cycles",
    "pending": "pending_cycles",
}


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def compare(a, b):
    # Cancel the common D32 denominator before averaging over training fits.
    delta = {}
    for k, field in METRICS.items():
        x, y = float(a[k]), float(b[k])
        delta[field] = 100 * (x - y) / (100 + y) if k.endswith("_vs_d32") else x - y
    return delta


def save(name, data):
    with (OUT / name).open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def early():
    """Match each broader-cutoff run to the original neural policy at the same checkpoint."""

    def selected(folder, arm):
        runs = [r for r in load(folder / "early.csv") if r["arm"] == arm]
        stamps = {
            (r["window"], r["seed"]): r["manifest"]
            for r in load(folder / "early_audit.csv")
            if r["arm"] == arm
        }
        index = {(r["window"], r["seed"]): r for r in runs}
        assert len(runs) == len(index) == 8 and index.keys() == stamps.keys()
        for key, r in index.items():
            assert r["run"].endswith(stamps[key][:16])
        return index

    broad = selected(OUT, ARM)
    original = selected(ROOT / "dual", "control")
    assert broad.keys() == original.keys()
    (seed,) = {s for w, s in broad}
    pairs = []
    for key in sorted(broad):
        a, b = broad[key], original[key]
        assert all(a[k] == b[k] for k in ("warmup", "roi_insts", "load_commits"))
        pairs.append((a, b))

    def delta(window, runs):
        def pct(field):
            ratio = geometric_mean(float(a[field]) / float(b[field]) for a, b in runs)
            return 100 * (ratio - 1)

        return {
            "window": window,
            "seed": seed,
            "windows": len(runs),
            "wins": sum(float(a["ipc"]) > float(b["ipc"]) for a, b in runs),
            "ipc_pct": pct("ipc"),
            "dram_pct": pct("dram_bytes_per_ki"),
        }

    rows = [delta("all", pairs), *(delta(r[0]["window"], [r]) for r in pairs)]
    save("early_vs_original.csv", rows)
    print("early", rows[0])


def paired():
    rows = load(ROOT / "producer/comparison_by_seed_dual.csv")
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


def permission_row(r):
    item = {"arm": r["arm"], "window": r["window"], "seed": r["seed"]}

    def counter(name):
        return int(r["learned_" + name] or 0)

    for tag, field in (("a", "local_scored"), ("b", "linked_scored")):
        eligible, passed = counter(field), counter("pass_" + tag)
        assert 0 <= passed <= eligible
        item[tag + "_decisions"] = eligible
        item[tag + "_passed"] = passed
        item[tag + "_pct"] = 100 * passed / eligible if eligible else ""
    for k in (
        "shared_scored",
        "a_only",
        "b_only",
        "both",
        "neither",
        "local_gate_busy",
        "local_gate_macs",
        "evaluated",
        "reused",
        "local_sent",
        "roots_sent",
        "children_sent",
        "mac_indicator",
        "mac_a",
        "mac_b",
    ):
        item[k] = counter(k)
    # Each trigger counts once, even when both paths have candidates.
    assert item["a_passed"] == item["a_only"] + item["both"]
    assert item["b_passed"] == item["b_only"] + item["both"]
    total = item["a_decisions"] + item["b_decisions"] - item["shared_scored"]
    assert sum(item[k] for k in ("a_only", "b_only", "both", "neither")) == total
    # A failed reservation is not a network evaluation. A cached permission
    # consumes no root MACs. At the ROI boundary a job can remain in flight.
    item["local_evaluations"] = item["a_decisions"] - item["local_gate_busy"]
    assert item["local_gate_macs"] == (12 + 1) * 8 * item["local_evaluations"]
    assert item["mac_indicator"] == item["local_gate_macs"] + (12 + 6) * 8 * item["evaluated"]
    return item


def permissions():
    runs = {}
    for source, arm in (("groups/head", "fixed"), ("dual/later", ARM)):
        rows = [permission_row(r) for r in load(ROOT / (source + ".csv")) if r["arm"] == arm]
        ids = {(r["window"], r["seed"]) for r in rows}
        assert len(rows) == len(ids) == 40
        runs[arm] = ids
        for tag in ("a", "b"):
            hits = sum(d[tag + "_passed"] for d in rows)
            total = sum(d[tag + "_decisions"] for d in rows)
            print(arm, tag, hits, total, round(100 * hits / total, 3))
        save("permissions.csv" if arm == ARM else "permissions_original.csv", rows)
    assert runs[ARM] == runs["fixed"]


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
    for ax, (ref, title) in zip(axs, NAMES.items(), strict=True):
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
        pad = 0.32 * (hi - lo)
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
    early()
    permissions()
    draw(paired())
