"""Measured versus modeled lookahead, and the cost of widening Gate A."""
import numpy as np

from lead_probe import OUT, BRANCH, read
from query_plots import plt, header, INK, JADE, BLUE, PURPLE, RED, MUTE, LIGHT, RULE, LABELS


def save(fig, path, caption):
    fig.text(.045, .032, caption, fontsize=9.4, color=MUTE)
    fig.savefig(OUT / path, dpi=155, facecolor="white")
    plt.close(fig)


def lead():
    data = read(OUT / "labels.csv")
    early = [r for r in read(OUT / "screen.csv") if int(r["lead"]) >= 0]
    checks = [r for r in read(OUT / "margins.csv") if r["split"] == "validation"]
    n = sum(int(r["n_strictly_increasing"]) for r in checks)
    assert n == sum(int(r["queries"]) for r in checks)
    count = int(data[0]["common_targets"])
    fig = plt.figure(figsize=(14.3, 7.4))
    header(fig, "How early should A read the next search key?",
           "The training label measures potential timely hops on a recorded execution. Live gem5 also captures shorter intervals between searches and contention.")
    ax = fig.add_axes([.106, .288, .345, .423])
    ax.set_title("Validation labels at matched destinations", pad=18)
    y = np.array([100 * float(r["aligned_gain"]) / float(r["ceiling"]) for r in data])
    x = np.arange(len(data))
    bars = ax.bar(x, y, width=.64, color=[BLUE]*(len(x)-2)+[JADE]*2, zorder=3)
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in y], color=INK, fontsize=10, padding=4)
    ax.set_xticks(x, [r["lead"] for r in data])
    ax.set_xlabel("Distance in key positions")
    ax.set_ylim(0, 117)
    ax.set_ylabel("Share of maximum modeled gain")
    ax.grid(axis="y", color=RULE)
    ax = fig.add_axes([.583, .288, .343, .423])
    ax.set_title("Fixed distances on early gem5 windows", pad=18)
    x = np.arange(len(early))
    y = np.array([float(r["ipc_vs_neural_pct"]) for r in early])
    ax.axhline(0, color=MUTE, lw=.9)
    for k, color, style, label in [("key_train4_pct", BLUE, "--", "Four-way"),
                                   ("key_train2_pct", PURPLE, "--", "Two-way")]:
        ax.plot(x, [float(r[k]) for r in early], style, color=color, lw=1.5, label=label)
    ax.plot(x, y, "o-", color=JADE, label="Both", lw=2.3)
    for i in range(4, len(early)):
        pos = [-38., 8., 11., -16.][i-4]
        ax.text(i, pos, f"{y[i]:+.2f}%", fontsize=9.3, ha="center", color=JADE,
                weight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=.4))
    ax.set_xlim(-.53, len(x)-.45)
    ax.set_ylim(-86, 18)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    ax.set_xticks(x, [r["lead"] for r in early])
    ax.set_ylabel("IPC change vs revised Gate A (%)")
    ax.set_xlabel("Distance in key positions")
    ax.grid(axis="y", color=RULE)
    fig.text(.045, .148, f"Leads 8 and 16 earned identical credit on all {count:,} common targets. Scores rose strictly with distance in all {n:,} validation decisions.",
             weight="bold", fontsize=11.3)
    fig.text(.045, .093, "Live gem5 revealed the cost of using 8. A lead of 32 gave the highest mean IPC among the tested constants.", color=MUTE)
    save(fig, "distance.png", "The original gate evaluates six distances up to 16. The fixed controls override only the final action and keep all inference costs. Each live point averages five fits geometrically.")


def transfer():
    data = read(OUT / "effects.csv")
    rows = {(d["group"], d["arm"]): d for d in data}
    names = [*BRANCH, "all"]
    labels = [LABELS[n] for n in BRANCH] + ["All four"]
    wide, = {d["arm"] for d in data if d["arm"].startswith("wide")}
    fig = plt.figure(figsize=(14.6, 7.7))
    header(fig, "What transfers to the four branching inputs?",
           "All runs use the same field MLP, prior temporal path and B. The baseline is the original six-distance network after unique-credit calibration.")
    ax = fig.add_axes([.165, .226, .39, .497])
    y = np.arange(len(names))
    ax.axhspan(len(y)-1.49, len(y)-.51, color=LIGHT)
    ax.axvline(0, color=MUTE, lw=.9)
    arms = ["lead16", "lead32", wide]
    colors = [BLUE, PURPLE, JADE]
    lo = hi = 0.
    titles = ["Fixed 16", "Fixed 32", f"Learned, {wide[4:]} hidden units"]
    for i, (arm, color, title) in enumerate(zip(arms, colors, titles)):
        v = [float(rows[n,arm]["ipc_vs_neural_pct"]) for n in names]
        lo = min(lo, min(v))
        hi = max(hi, max(v))
        bars = ax.barh(y+(i-1)*.264, v, height=.222, color=color, zorder=3)
        ax.bar_label(bars, labels=[f"{t:+.2f}" for t in v], padding=3, fontsize=9.2, color=color)
        fig.text([.055,.158,.267][i], .797, "■  "+title, color=color, weight="bold", fontsize=10.7)
    ax.set_yticks(y, labels)
    ax.set_xlim(lo-.21*(hi-lo), hi+.21*(hi-lo))
    ax.set_ylim(len(y)-.42, -.58)
    ax.set_xlabel("IPC change vs revised Gate A (%)")
    ax.grid(axis="x", color=RULE)
    fig.text(.62,.797,"Aggregate over five matched fits",weight="bold",size=12)
    for x, h in zip([.765,.844,.919], ["Win / tie / loss", "Fit SD", "MACs/load"]):
        fig.text(x,.704,h,weight="bold",ha="center",fontsize=10.1)
    for j, (arm, c, t) in enumerate(zip(arms, colors, ["Fixed 16", "Fixed 32", "Learned"])):
        r = rows["all",arm]
        v = .624-j*.094
        fig.text(.62,v,t,color=c,weight="bold")
        fig.text(.765,v,f"{r['wins']} / {r['ties']} / {r['losses']}",ha="center")
        fig.text(.844,v,f"{float(r['sd_pp']):.2f} pp",ha="center")
        fig.text(.919,v,f"{float(r['macs_per_load']):.2f}",ha="center")
    fig.text(.62,.317,"The fixed controls still run the original network.",color=MUTE)
    fig.text(.62,.272,"The extended gate pays for all eight scores.",color=MUTE)
    fig.text(.62,.227,"MACs/load includes the rest of A and B.",color=MUTE)
    fig.text(.045,.097,"Each bar uses the geometric mean of five execution ratios. The three alternatives were specified on the earlier inputs.",color=INK,weight="bold")
    save(fig, "branch.png", "The matched pairs use the same warm-up and measured load stream. Fit SD measures variation in the four-input geometric mean across five training seeds.")


if __name__ == "__main__":
    lead()
    if (OUT/"effects.csv").exists():
        transfer()
