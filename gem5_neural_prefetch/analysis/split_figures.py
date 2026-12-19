"""Draw the two local paths and the measured effect of each."""
import argparse
import csv
from math import sqrt
from pathlib import Path

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt

from tline_figures import canvas, text, band, color, value, JADE, BLUE, INK, PALE, GRAY, MUTE, RULE

OUT = Path(__file__).resolve().parents[1] / "measurement/brain/split"
GREEN = "#E7F5F1"
ARMS = (("neither", "Neither"), ("tree", "A only"), ("chase", "C only"), ("both", "A and C"))


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def save(fig, stem):
    fig.savefig(OUT / (stem + ".png"), dpi=160, facecolor="white")
    plt.close(fig)


def architecture():
    fig, ax = canvas(13.5, 8.9)

    def box(x, y, w, h, title, lines, c=INK, fill=GRAY):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=.075",
                                    facecolor=fill, edgecolor=RULE, linewidth=.9))
        text(ax, x + .17, y + .26, title, 11, c, True)
        for j, label in enumerate(lines):
            text(ax, x + .17, y + .55 + .214 * j, label, 9.1, INK)

    def arrow(x, y, z, t, c=MUTE):
        ax.add_patch(FancyArrowPatch((x, y), (z, t), color=c, arrowstyle="-|>",
                                     mutation_scale=12, lw=1.25))

    text(ax, .4, .4, "One job for each local path", 19, INK, True)
    text(ax, .42, .82, "A needs a key to choose a child.    /    C needs a line it has visited "
         "before.    /    B needs an index value. B is unchanged.", 10, MUTE)
    band(ax, .42, 1.13, 12.62, .015, RULE)
    text(ax, .43, 1.48, "A     /     TREE PATH", 10, JADE, True)
    text(ax, 4.93, 1.48, "C     /     CHASE PATH", 10, BLUE, True)
    text(ax, 9.23, 1.48, "UNCHANGED", 10, MUTE, True)
    w = 3.8
    box(.43, 1.8, w, 1.24, "Starts from a key", ["A regular stream of key loads, or a",
        "retired comparison of a key with a", "loaded pivot. No history of the node."], JADE, GREEN)
    box(.43, 3.42, w, 1.24, "Key walk", ["Read a future key early. Walk from the",
        "root. An MLP picks the child field at", "each level. 16 walks can be in flight."],
        JADE, GREEN)
    box(.43, 5.04, w, 1.24, "Comparison walk", ["A 24 KiB directory maps a key range",
        "to a subtree. Cross-attention ranks", "the next nodes to request."], JADE, GREEN)
    box(4.93, 1.8, w, 1.24, "Starts from a remembered line", ["An L1 miss on a line that an earlier",
        "pass recorded. A first traversal", "has nothing to offer."], BLUE, PALE)
    box(4.93, 3.42, w, 1.24, "Timeline", ["512 rows keep four later line visits.",
        "A TCN scores which of them to send.", "It yields when key walks are busy."], BLUE, PALE)
    box(4.93, 5.04, w, 1.24, "Visit memory and relay", ["256 rows name the lines that followed.",
        "An MLP ranks them. The relay then reads", "real pointers out of returned lines."],
        BLUE, PALE)
    box(9.23, 1.8, w + .01, 1.24, "Fast", ["Stride and SPP keep predicting in",
        "every configuration.", "They never wait for a learned path."])
    box(9.23, 3.42, w + .01, 1.24, "Indicator", ["One MLP decides when B may read a",
        "producer early. A and C each start", "with a gate MLP of their own."])
    box(9.23, 5.04, w + .01, 1.24, "B", ["Predict a producer and read it early.",
        "Use the returned index to form the", "addresses of its consumers."])
    for x, c in ((2.33, JADE), (6.83, BLUE), (11.13, MUTE)):
        arrow(x, 6.3, x, 6.75, c)
    # The only place where one path reads the other's state.
    arrow(4.27, 4.04, 4.9, 4.04, INK)
    text(ax, 4.58, 3.82, "4 live", 8.6, INK, True, "center")
    box(.43, 6.8, 12.61, .96, "Shared by A, C and B    /    L2 destination",
        ["One 32-MAC unit runs every network. One eight-entry decision queue and 96 job slots "
         "hold what waits for translation and issue.",
         "Each request carries its owner, so issued, useful, late and unused lines "
         "are counted per path."])
    text(ax, .44, 8.14, "Arbiter", 9.5, INK, True)
    text(ax, 1.3, 8.14, "With four or more live key walks, a timeline hit skips inference. "
         "Nothing else in C reads the state of A. Both still compete for the shared unit.",
         9, MUTE)
    text(ax, .44, 8.48, "Names", 9.5, INK, True)
    text(ax, 1.3, 8.48, "In the source, tree_path.hh is A and chase_path.hh is C. "
         "The older file brain_c.hh is the Indicator.", 9, MUTE)
    save(fig, "architecture")


def paths():
    groups = {(r["group"], r["arm"]): r for r in read("groups")}
    effects = {r["group"]: r for r in read("effects")}
    labels = list(effects)
    fig, ax = canvas(14.2, 3.72 + .386 * len(labels))
    text(ax, .44, .45, "Which path does which job?", 18, INK, True)
    runs = len(read("live"))
    text(ax, .45, .9, f"{runs} gem5 runs   /   Five fits per input   /   Fast, the Indicator and B "
         "are on in every column.", 10, MUTE)
    text(ax, .45, 1.53, "INPUT", 9.5, BLUE, True)
    text(ax, 3.2, 1.53, "IPC OVER FAST (%)", 9.5, BLUE, True)
    text(ax, 8.72, 1.53, "SHARE OF USEFUL LEARNED LINES WITH A AND C (%)", 9.5, BLUE, True)
    text(ax, 2.7, 1.92, "Count", 9.5, MUTE, True, "right")
    start, step = 3.2, 1.32
    for j, (_, label) in enumerate(ARMS):
        text(ax, start + step * (j + 1) - .12, 1.92, label, 9.5, MUTE, True, "right")
    shares = (("a", "A"), ("c", "C"), ("root", "B producer"), ("child", "B consumer"))
    for j, (_, label) in enumerate(shares):
        text(ax, 8.72 + 1.3 * (j + 1) - .12, 1.92, label, 9.5, MUTE, True, "right")
    bound = max(abs(float(groups[g, a]["ipc_vs_fast_pct"])) for g in labels for a, _ in ARMS)
    for i, g in enumerate(labels):
        y = 2.35 + i * .386
        total = g == "All"
        if i % 2 == 0 or total:
            band(ax, .27, y - .18, 13.66, .36, GRAY if not total else "#E3F2EF")
        text(ax, .45, y, g, 10, INK, total)
        text(ax, 2.7, y, effects[g]["inputs"], 10, INK, total, "right")
        for j, (arm, _) in enumerate(ARMS):
            v = float(groups[g, arm]["ipc_vs_fast_pct"])
            x = start + step * (j + 1) - .12
            band(ax, x - step + .2, y - .16, step - .12, .32, color(v),
                 .03 + .2 * sqrt(abs(v) / bound))
            text(ax, x, y, value(v), 10, color(v), total or arm == "both", "right")
        for j, (part, _) in enumerate(shares):
            v = groups[g, "both"][part + "_share_of_useful"]
            text(ax, 8.72 + 1.3 * (j + 1) - .12, y, value(v, False) if v != "" else "—",
                 10, INK, total, "right")
    y = 2.35 + len(labels) * .386 + .12
    band(ax, .32, y, 13.56, .012, RULE)
    text(ax, .46, y + .36, "Each IPC entry is a geometric mean over inputs and fits of whole "
         "executions. Removing a path removes its lines from the plan and changes no weight.",
         9, MUTE)
    text(ax, .46, y + .68, "Shares count learned lines that a demand access used. They do not "
         "divide the speedup. Fast's own lines are outside these four columns.", 9, MUTE)
    save(fig, "paths")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("figure", choices=("architecture", "paths", "all"))
    args = p.parse_args()
    if args.figure != "paths":
        architecture()
    if args.figure != "architecture":
        paths()
