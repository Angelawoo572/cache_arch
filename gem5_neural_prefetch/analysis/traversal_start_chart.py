#!/usr/bin/env python3
"""Compare seven early-start configurations on the very same matched windows."""
import argparse
from pathlib import Path

from traversal_charts import NAVY, RED, TEAL, pretty, plt, read, np
from traversal_rollup import arm_name

ARMS = [arm_name("step", h=1), arm_name("step"), arm_name("line"), arm_name("fill"),
        arm_name("return"), arm_name(), arm_name("plus")]
LABELS = ["Step 1", "Step 2", "Line", "Fill", "Return", "All", "All + R"]


def draw(source, dest):
    rows = read(source / "report/per_window.csv")
    index = {(r["window"], r["arm"]): r for r in rows if r["arm"] in ARMS}
    windows = sorted({w for w, _ in index})
    if len(windows) != 20 or len(index) != 140 or any(
            r["reference"] != arm_name("fast") for r in index.values()):
        raise ValueError("requires all starts and the matched B2 control on all 20 windows")
    fig, axes = plt.subplots(1, 2, figsize=(15, 9.4), sharey=True)
    fig.subplots_adjust(left=.135, right=.98, bottom=.105, top=.81, wspace=.08)
    fig.text(.031, .938, "Early starts   /   Which windows gain, and at what traffic cost?",
             weight="bold", size=19)
    fig.text(.031, .891, "Changes in percent vs. Stride + SPP under the same budget of 2 issues "
             "per 16 cycles.   D = 64, W = 4.   H = 2 except Step 1.", size=11)
    for ax, metric, label, reverse in zip(axes,
            ("ipc_ratio_vs_fast", "dram_bytes_ratio_vs_fast"),
            ("IPC change (%)", "DRAM bytes change (%)"), (False, True)):
        z = np.array([[float(index[w, a][metric]) - 1 for a in ARMS] for w in windows])
        # A shared nonlinear colour scale gives sub-10% regressions visibility.
        for (i, j), v in np.ndenumerate(z):
            good = v < 0 if reverse else v > 0
            depth = min(.96, .95 * np.sqrt(abs(v)))
            colour = TEAL if good else RED
            ax.add_patch(plt.Rectangle((j-.493, i-.481), .986, .962, color=colour,
                                       alpha=depth, linewidth=0))
            ax.text(j, i, f"{100*v:+.1f}" if abs(v) >= .0005 else "0.0",
                    fontsize=9.4, ha="center", va="center", color="white" if depth > .65 else NAVY,
                    weight="bold" if abs(v) >= .1 else "normal")
        ax.set(xlim=(-.5, 6.5), ylim=(19.5, -.5))
        ax.set_xticks(range(7), LABELS)
        ax.xaxis.tick_top()
        ax.set_yticks(range(20), [pretty(w) if w.startswith("gap_")
                                  else w.split("__")[0][6:].upper() for w in windows])
        ax.tick_params(length=0, pad=6)
        ax.set_title(label, pad=14)
        ax.axhline(15.5, color=NAVY, lw=1.5)
        for y in (1.5, 5.5, 9.5, 13.5):
            ax.axhline(y, color=NAVY, lw=.55, alpha=.5)
    fig.text(.031, .053, "Teal = higher IPC or lower traffic. Red = lower IPC or higher traffic. "
             "Darker tones mean larger changes. Values below 0.05% round to zero.", size=10)
    fig.text(.031, .026, "All = Step + Line + Fill. All + R also follows a producer at return. "
             "The last four rows are structural microbenchmarks and are excluded from GAP means.", size=10)
    with dest.open("xb") as f:
        fig.savefig(f, format="png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    draw(args.source, args.output)
