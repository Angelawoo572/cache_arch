"""Put rank, timing and prior controls side by side on the same eight records."""

import csv
import os
from collections import defaultdict
from statistics import mean, stdev

from address_data import LATER, SEEDS
from bitmap_a_data import OUT, WORK, read, save

RULES = {"counts", "paced", "counts4", "counts4_paced", "counts4_best"}


def calculate():
    with (OUT.parents[1] / "routing/a/windows.csv").open() as f:
        old = {(r["model"], r["window"]): r for r in csv.DictReader(f)}
    global_net = {w: float(old["counts", w]["global_net"]) for w in LATER}
    tag = "degree" + read("selected")[0]["degree"]
    values = read("later") + read("sensitivity_windows") + read("rule_windows")
    groups = defaultdict(dict)
    for r in values:
        groups[r["tag"], r["window"]][int(r["seed"])] = r
    tags = list(dict.fromkeys(k for k, _ in groups))
    per_window = []
    for name in tags:
        for w in LATER:
            rows = groups[name, w]
            assert set(rows) == ({0} if name in RULES else set(SEEDS))
            fields = [
                "net",
                "gained",
                "lost",
                "proposals",
                "issued",
                "extra",
                "extra_matches",
                "onset_net",
                "pf_gain",
                "pf_loss",
                "queue_drops",
                "compute_drops",
            ]
            avg = {k: mean(int(r[k]) for r in rows.values()) for k in fields}
            if name == "counts":
                assert all(
                    avg[k] == float(old["counts", w][k])
                    for k in ("net", "gained", "lost", "proposals")
                )
            per_window.append(dict(tag=name, window=w, global_net=global_net[w], **avg))
    save("windows", per_window)
    paired = []
    for name in tags:
        for scope in ("all", "no_pr"):
            windows = [w for w in LATER if scope == "all" or w.split("_")[1] != "pr"]
            metrics = {}
            for k in ("net", "proposals"):
                diff = []
                for seed in SEEDS:
                    diff.append(
                        sum(
                            int(groups[tag, w][seed][k])
                            - int(groups[name, w][0 if name in RULES else seed][k])
                            for w in windows
                        )
                    )
                metrics[k + "_diff"] = mean(diff)
                metrics[k + "_diff_sd"] = stdev(diff)
            paired.append(dict(selected=tag, control=name, scope=scope, **metrics))
    save("paired", paired)
    tests = []
    for name in tags:
        subset = [r for r in per_window if r["tag"] == name]
        n = sum(r["net"] for r in subset)
        p = sum(r["proposals"] for r in subset)
        wins = sum(r["net"] >= r["global_net"] for r in subset)
        tests.append(
            {
                "tag": name,
                "net": round(n, 2),
                "proposals": round(p, 2),
                "wins": wins,
                "passes": int(n >= 30000 and p <= 1500000 and wins >= 6),
            }
        )
    save("criteria", tests)


def plot():
    os.environ["MPLCONFIGDIR"] = str((WORK / "mpl").resolve())
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    with (OUT.parents[1] / "routing/a/summary.csv").open() as f:
        refs = {(r["model"], r["split"]): r for r in csv.DictReader(f)}
    current = {(r["tag"], r["scope"]): r for r in read("summary") + read("rule_summary")}
    names = {
        "selected": "Earlier TCN",
        "scalar": "Earlier MLP",
        "conv": "Earlier spatial CNN",
        "counts": "One-line counts",
        "paced": "One line at CNN timing",
        "counts4": "Four-line counts",
        "counts4_best": "Four-line counts, best net",
        "counts4_paced": "Four counts at CNN timing",
        "degree1": "One line",
        "degree2": "Up to two lines",
        "degree4": "Up to four lines",
        "clamp": "Four-line model limited to one",
        "rerank": "CNN size, count ranking",
        "omit": "Held-out algorithm",
    }
    ink = "#14283b"
    accent = "#007973"
    blue = "#3872ad"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13, 7.4), gridspec_kw={"width_ratios": [1.55, 1]}
    )
    fig.subplots_adjust(left=0.215, right=0.975, top=0.80, bottom=0.185, wspace=0.18)
    fig.text(
        0.045,
        0.91,
        "A shared spatial filter can propose several lines at once",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.045,
        0.855,
        "Frozen gate and producer/fill paths   /   8 later windows   /   mean of 5 seeds for each trained model",
        fontsize=11,
        color="#455e73",
    )
    for axis in (left, right):
        axis.set_axisbelow(True)
        axis.set_ylim(-0.65, len(names) - 0.35)
        axis.invert_yaxis()
        axis.grid(axis="x", color="#dee7ed")
        axis.tick_params(length=0, pad=6)
        axis.axvline(0, color="#adc0cd", lw=1)
    left.set_yticks(range(len(names)), names.values())
    right.set_yticks([])
    left.set_xlabel("Net timely loads vs. preset (thousands)", labelpad=9)
    right.set_xlabel("Line proposals (millions)", labelpad=9)
    for i, key in enumerate(names):
        rows = current if (key, "all") in current else refs
        total = rows[key, "all"]
        net = float(total["net"]) / 1000
        sd = float(total["net_sd"] or 0) / 1000
        p = float(total["proposals"]) / 1e6
        color = accent if key == "degree4" else blue if rows is current else "#7a8b9b"
        left.barh(i, net, color=color, height=0.58)
        if sd:
            left.errorbar(net, i, xerr=sd, ecolor=ink, capsize=2, lw=1.1)
        right.barh(i, p, color=color, height=0.58)
        left.annotate(
            f"{net:.1f}",
            (net + sd, i),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
        right.annotate(
            f"{p:.2f}",
            (p, i),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7},
        )
    for axis in (left, right):
        lo, hi = axis.get_xlim()
        axis.set_xlim(lo, hi * 1.14)
    right.axvline(1.5, color="#ac4c2c", lw=1.5, ls="--")
    left.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))
    fig.text(
        0.045,
        0.04,
        "Whiskers show one seed SD. The dashed line marks the 1.5M proposal cap. This replay measures timeliness on a fixed trace.",
        fontsize=10,
        color="#455e73",
    )
    fig.savefig(OUT / "sets.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    calculate()
    plot()
