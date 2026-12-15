"""Visualize the highest-stall site whose selected updates all lose to another edge."""

import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

OUT = Path(__file__).resolve().parents[1] / "measurement/brain/fanout"


def read(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def pair():
    sites = {(r["window"], r["rank"]): r for r in read("site")}
    tracked = [
        r
        for r in read("rival")
        if r["prior"] != "0" and r["incoming"] != "0" and int(r["decrements"]) > 0
    ]
    blocked = []
    for r in tracked:
        loser = sites[r["window"], r["incoming"]]
        winner = sites[r["window"], r["prior"]]
        if int(loser["writes"]) == 0 and int(winner["eligible"]) > 0:
            blocked.append((loser, winner))
    return max(blocked, key=lambda pair: float(pair[0]["share_of_residual_stall"]))


def plot(book=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FuncFormatter

    hot, peer = pair()
    rows = [
        r
        for r in read("lead")
        if r["table"] == "two" and r["window"] == hot["window"] and r["rank"] == hot["rank"]
    ]
    lead = [int(r["lead"]) for r in rows]
    locked = int(hot["distance"])
    index = lead.index(locked)
    teal, navy, orange, slate, pale = "#098373", "#15365a", "#b74d27", "#55677e", "#dce4eb"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": navy,
            "axes.labelcolor": navy,
            "xtick.color": slate,
            "ytick.color": slate,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": pale,
        }
    )
    fig = plt.figure(figsize=(12.3, 5.85), facecolor="white")
    fig.text(
        0.036,
        0.918,
        f"Producer {hot['producer_pc']} feeds two different loads",
        weight="bold",
        fontsize=21,
    )
    workload = hot["window"].split("_")[1].upper()
    share = 100 * float(hot["share_of_residual_stall"])
    fig.text(
        0.037,
        0.863,
        f"{workload}   /   Later Fast trace   /   The blocked relation accounts for {share:.1f}% of residual stall cycles.",
        color=slate,
        fontsize=11,
    )
    fig.text(0.037, 0.766, "How far each relation gets", weight="bold", fontsize=14)
    ax = fig.add_axes([0.036, 0.144, 0.45, 0.574])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 10)
    ax.text(0.02, 9.48, "Consumer load", color=slate)
    for s, x in [(hot, 0.675), (peer, 0.98)]:
        label = f"{s['consumer_pc']}  ×{1 << int(s['shift'])}"
        ax.text(x, 9.48, label, ha="right", weight="bold")
        s["skipped"] = sum(int(s[k]) for k in ("full", "duplicate", "pending"))
    columns = [
        ("Exact candidate", "offered"),
        ("Chosen for update", "selected"),
        ("Full, duplicate or pending", "skipped"),
        ("Blocked by other relation", "blocked"),
        ("Table writes", "writes"),
        ("Eligible with one record", "eligible"),
        ("Eligible with two records", "second"),
    ]
    for i, (label, key) in enumerate(columns):
        y = 8.42 - i * 1.16
        accent = key in ["blocked", "eligible", "second"]
        bg = (
            "#fff1ec"
            if key == "blocked"
            else "#e7f6f2"
            if key == "second"
            else "#f1f5f9"
            if i % 2
            else "#ffffff"
        )
        ax.add_patch(Rectangle((0, y - 0.56), 1, 1.12, facecolor=bg, edgecolor="none"))
        ax.text(0.02, y, label, va="center")
        for s, x in [(hot, 0.675), (peer, 0.98)]:
            ax.text(
                x,
                y,
                format(int(s[key]), ","),
                ha="right",
                va="center",
                weight="bold" if accent else "normal",
                color=orange
                if key == "blocked" and s is hot
                else teal
                if key == "second" and s is hot
                else navy,
            )
    ax.axhline(9.06, color=pale, lw=1)
    fig.text(0.54, 0.766, "Timing sensitivity with two records", weight="bold", fontsize=14)
    fig.text(
        0.54,
        0.72,
        f"Possible timely gaps for {hot['consumer_pc']} before gating",
        fontsize=10.2,
        color=slate,
    )
    ax = fig.add_axes([0.592, 0.237, 0.375, 0.409])
    ax.set_xscale("log", base=2)
    ax.set_xticks(lead, labels=[str(i) for i in lead])
    ax.set_xlim(0.87, max(lead) * 1.15)
    ax.grid(axis="y", color=pale, lw=0.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: str(int(v / 1000)) + "k" if v else "0"))
    ax.axvline(locked, color=slate, lw=1, ls=":")
    peak = max(int(r["unbounded"]) for r in rows)
    ax.set_ylim(-peak * 0.025, peak * 1.19)
    for key, color, ls, label in [
        ("timely", teal, "-", "Within 1,024 cycles"),
        ("unbounded", orange, "--", "No commit cutoff"),
    ]:
        values = [int(r[key]) for r in rows]
        ax.plot(lead, values, ls=ls, marker="o", ms=5, color=color, lw=2, label=label)
        ax.annotate(
            format(values[index], ","),
            (locked, values[index]),
            xytext=(4, 10),
            textcoords="offset points",
            fontsize=10,
            color=color,
            weight="bold",
        )
    ax.set_xlabel("Lead in producer occurrences", labelpad=7)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.43), frameon=False, ncol=2, fontsize=9.3)
    fig.text(
        0.037,
        0.042,
        f"Vertical line marks the frozen lead of {locked}. Both curves use the same observed root data and issue deadlines. Neither models eviction or traffic.",
        color=slate,
        fontsize=9.8,
    )
    fig.savefig(OUT / "competition.png", dpi=160)
    if book is not None:
        book.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    with TemporaryDirectory(dir=OUT) as tmp:
        os.environ.update(MPLCONFIGDIR=tmp, XDG_CACHE_HOME=tmp, MPLBACKEND="Agg")
        plot()
