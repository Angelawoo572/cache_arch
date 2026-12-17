"""Show the two denominators on separate axes for each matched comparison."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(rows):
    ink, muted = "#192f46", "#476278"
    teal, rust = "#00766c", "#a44816"
    figure, axes = plt.subplots(1, 2, figsize=(12, 6.4))
    figure.subplots_adjust(top=0.754, bottom=0.158, left=0.253, right=0.975, wspace=0.19)
    figure.text(
        0.033, 0.927, "Which neural decisions beat simple rules?", size=21, color=ink, weight="bold"
    )
    figure.text(
        0.033,
        0.858,
        "Each row compares the fixed neural system with the substitution on the left. Both pay the same modeled inference costs.",
        color=muted,
        size=11,
    )
    labels = [
        ("counts", "A by bin count"),
        ("rank_swap", "B by geometry, learned veto"),
        ("geometric", "B by geometry, no veto"),
        ("open_local", "Open A gate"),
        ("open_root", "Open B gate"),
        ("open", "Open both gates"),
        ("rules", "All three use rules"),
    ]
    idx = {r["second"]: r for r in rows if r["first"] == "fixed" and r["scope"] == "all"}
    for ax, key, title, scale, digits in zip(
        axes,
        ["ipc_pct", "dram_pct"],
        ["IPC change (%)", "DRAM bytes per 1,000 instructions (%)"],
        [(-1.62, 0.65), (-6.2, 2.8)],
        [3, 2],
    ):
        ax.set_xlim(*scale)
        ax.set_ylim(6.6, -0.6)
        ax.set_title(title, color=ink, loc="left", pad=11, fontsize=12, weight="bold")
        ax.set_yticks(range(7), [s for _, s in labels] if key == "ipc_pct" else [""] * 7)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", colors=muted, labelsize=10, length=0, pad=8)
        ax.grid(axis="x", color="#e4eaf1", zorder=0)
        ax.axvline(0, color=muted, lw=1)
        ax.axhline(5.5, color="#bbcbd5")
        for i, (name, _) in enumerate(labels):
            r = idx[name]
            x = float(r[key])
            sd = float(r[key + "_sd"])
            color = teal if (x > 0) == (key == "ipc_pct") else rust
            ax.errorbar(x, i, xerr=sd, fmt="o", color=color, lw=1.6, capsize=4, markersize=6)
            positive = x > 0
            ax.annotate(
                f"{x:+.{digits}f}",
                (x + (sd if positive else -sd), i),
                xytext=(8 if positive else -8, 0),
                textcoords="offset points",
                va="center",
                ha="left" if positive else "right",
                color=color,
                fontsize=10,
            )
    figure.text(
        0.033,
        0.042,
        "Teal favors the neural system. Each point is a paired mean over five fits on eight windows. Whiskers show one sample SD.",
        color=muted,
        size=10,
    )
    return figure


if __name__ == "__main__":
    path = Path("measurement/brain/groups")
    with (path / "neural_vs_rules.csv").open() as f:
        draw(list(csv.DictReader(f))).savefig(path / "neural_vs_rules.png", dpi=160)
