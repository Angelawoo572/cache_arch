"""Draw the permit flow and paired ablations from committed results."""

from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, pane, plt, sheet
from matplotlib.patches import FancyBboxPatch
from path_summary import OUT, read


def save(fig, name):
    fig.texts[0].set_text("GEM5    /    SHARED INDICATOR")
    fig.savefig(OUT / (name + ".png"), dpi=140)
    plt.close(fig)


def flow():
    r = next(
        row
        for row in read("test_summary")
        if row["variant"] == "selected" and row["scope"] == "all"
    )

    def count(k):
        return f"{float(r[k]):,.0f}"

    fig = sheet(
        "01    /    EXECUTION",
        "One frozen MLP controls two ways to predict a line",
        "Both paths read published history. A uses the current load. B looks up the consumer learned for the producer that just committed.",
        "Stride and SPP remain active. Discovery learns even after denial. Counts show mean opportunities across five seeds in eight later replay windows.",
    )
    a = fig.add_axes([0.035, 0.137, 0.93, 0.615])
    a.set_xlim(0, 100)
    a.set_ylim(0, 50)
    a.axis("off")

    def box(x, y, w, h, c, first, *body):
        a.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.1,rounding_size=0.8",
                edgecolor=c,
                lw=1.35,
                facecolor=c + "0A",
            )
        )
        a.text(x + 1.15, y + h - 2.8, first, fontsize=12, weight="bold", color=c, va="center")
        for i, v in enumerate(body):
            a.text(x + 1.15, y + h - 6.0 - 2.65 * i, v, fontsize=10.8, color=INK, va="center")

    def arrow(x, y, u, v, c=DIM):
        a.annotate(
            "",
            (u, v),
            (x, y),
            arrowprops={"arrowstyle": "-|>", "lw": 1.6, "color": c, "shrinkA": 2, "shrinkB": 2},
        )

    box(
        1,
        32,
        21,
        14,
        COBALT,
        "A   Consumer commit",
        "Distance counts and yield",
        "Published byte step",
        "Gap and late history",
    )
    box(
        1,
        11,
        21,
        16,
        TEAL,
        "B   Producer commit",
        "Cross-attention over",
        "recent returned operands",
        "Verified consumer + offset",
        "Stride and support",
    )
    box(25, 11, 22, 35, INK, "Indicator   21 → 4 → 2", "Delayed per-PC state", "Two integer scores")
    a.text(26.2, 33.6, "A     risk ≥ 32, utility ≥ 1", color=COBALT, size=11, weight="bold")
    a.text(26.2, 26, "B     risk ≥ 32", color=TEAL, size=11, weight="bold")
    for j, (k, v) in enumerate(
        [("evaluated", "scored"), ("rejected", "rejected"), ("allowed", "permitted")]
    ):
        a.text(26.2, 22.6 - 3 * j, count(k) + "   " + v, size=10.8)
    a.text(26.2, 12.6, "6 cycles after lookup", size=10.7, color=DIM)
    box(
        50,
        32,
        29,
        14,
        COBALT,
        "A   Distance head",
        "Pick one of eight bins or abstain",
        "Skip the last four issued targets",
        "Add the chosen distance to the line",
    )
    box(
        50,
        11,
        29,
        16,
        TEAL,
        "B   Authorized pointer read",
        "Read eight producer strides ahead",
        "Wait for the requested word",
        "Add the voted displacement",
        "Child keeps its parent’s permission",
    )
    box(
        82,
        11,
        17,
        35,
        INK,
        "Shared issuer",
        "Rebook at ready",
        "Deduplicate",
        "Translate",
        "Check queues",
    )
    a.text(83.15, 25, "Issued lines", weight="bold", size=11)
    for j, (k, v) in enumerate([("a_lines", "A"), ("roots", "root"), ("children", "child")]):
        a.text(83.15, 21.6 - 3 * j, count(k) + "   " + v, size=10.8)
    for y, c in [(39, COBALT), (19, TEAL)]:
        for x, u in [(22, 25), (47, 50), (79, 82)]:
            arrow(x, y, u, y, c)
    a.plot([90, 90, 11], [11, 6.5, 6.5], color=DIM, lw=1.4)
    arrow(11, 6.5, 11, 11)
    a.text(
        50,
        2.35,
        "Delayed feedback from demand use and completed gaps updates state. Weights stay fixed.",
        size=11.5,
        ha="center",
        color=DIM,
    )
    save(fig, "flow")


def pairs():
    fig = sheet(
        "02    /    PAIRED REPLAY",
        "The vote beats Delta. The gate’s benefit depends on PageRank.",
        "Each bar compares two otherwise matched runs. A positive value favors the selected distance MLP and attention with a displacement vote.",
        "Totals over eight windows or six without PageRank. Error bars show one sample SD of the five paired seed differences. Traffic can differ between rows.",
    )
    keys = [
        "nearest",
        "delta",
        "bypass",
        "charged",
        "old_cut",
        "conv",
        "local_lead_selected",
        "local_rule",
    ]
    labels = [
        "Geometric B",
        "B with Delta",
        "Skip B gate",
        "Pass every score",
        "Old thresholds",
        "Distance CNN",
        "Onset TCN",
        "A count rule",
    ]
    for x, scope, title in [
        (0.143, "all", "All workloads"),
        (0.624, "no_pr", "Excluding PageRank"),
    ]:
        a = pane(fig, x, 0.323, title, "Change in net timely loads", labels)
        data = {r["b"]: r for r in read("paired") if r["a"] == "selected" and r["scope"] == scope}
        for j, k in enumerate(keys):
            r = data[k]
            v = float(r["delta"])
            sd = float(r["sd"])
            c = TEAL if v >= 0 else AMBER
            a.barh(j, v, height=0.48, color=c)
            a.errorbar(v, j, xerr=sd, color=INK, lw=1.1, capsize=3)
            a.text(
                max(v + sd, 0) + 310,
                j,
                f"{v:+,.0f}",
                va="center",
                size=10.6,
                color=c,
                weight="bold",
            )
        a.axvline(0, color=DIM, lw=0.85)
        a.set_xticks([-4000, 0, 4000, 8000, 12000], ["−4k", "0", "4k", "8k", "12k"])
        a.set_xlim(-5350, 13800)
        for sep in [1.5, 4.5]:
            a.axhline(sep, color=GRID, lw=0.9)
    save(fig, "paired")


if __name__ == "__main__":
    flow()
    pairs()
