"""Draw B's offline discovery test from the public tables."""

import csv
from functools import cache

from address_charts import COBALT, DIM, GRID, INK, TEAL, plt, sheet
from group_digest import OUT as GROUPS
from list_charts import PURPLE
from matplotlib.ticker import MaxNLocator

OUT = GROUPS.parent / "producer"
HEADS = (1, 2, 4)
COLORS = (TEAL, COBALT, PURPLE)


@cache
def table(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def one(name, **query):
    (row,) = [r for r in table(name) if all(r[k] == str(v) for k, v in query.items())]
    return row


def save(f, stem, pdf):
    f.texts[0].set_text("GEM5    /    PRODUCER DISCOVERY")
    f.canvas.draw()
    for t in f.texts:
        box = t.get_window_extent(f.canvas.get_renderer())
        assert box.x0 >= 0 and box.x1 < f.bbox.xmax, t.get_text()
    f.savefig(OUT / (stem + ".png"), dpi=144)
    if pdf:
        pdf.savefig(f)
    plt.close(f)


def signed(x, digits=2):
    return f"{x:.{digits}f}".lstrip("-") if abs(x) < 0.5 * 10**-digits else f"{x:+.{digits}f}"


def cells(f, rect, columns, rows, colors, dividers=()):
    """Center the numeric cells at the same heights as the paired estimates."""
    a = f.add_axes(rect)
    a.set(xlim=(-0.5, len(columns) - 0.5), ylim=(len(rows) - 0.5, -0.5))
    a.axis("off")
    for j, title in enumerate(columns):
        a.text(j, -0.5, title, ha="center", va="bottom", color=DIM, size=10.5, weight="bold")
    for i, row in enumerate(rows):
        assert len(row) == len(columns)
        a.axhspan(i - 0.45, i + 0.45, color=colors[i], alpha=0.054, lw=0)
        for j, value in enumerate(row):
            a.text(
                j,
                i,
                value,
                ha="center",
                va="center",
                size=11,
                color=colors[i] if j == 0 else INK,
                weight="bold" if j == 0 else "normal",
            )
    for i in dividers:
        a.axhline(i - 0.5, color=GRID, lw=1)


def dots(f, rect, title, names, rows, colors, key="ipc_vs_fixed", dividers=()):
    a = f.add_axes(rect)
    a.set_title(title, loc="left", size=12.5, weight="bold", pad=14)
    a.set_ylim(len(rows) - 0.5, -0.5)
    a.set_yticks(range(len(names)), names)
    a.tick_params(length=0, pad=7, labelsize=10.7)
    a.xaxis.set_major_locator(MaxNLocator(nbins=4))
    a.ticklabel_format(axis="x", style="plain", useOffset=False)
    a.grid(axis="x", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    if key != "f1":
        a.axvline(0, color=INK, lw=1)
    for i, r in enumerate(rows):
        a.errorbar(
            float(r[key]), i, xerr=float(r[key + "_sd"]), fmt="o", ms=8, capsize=3, color=colors[i]
        )
    for i in dividers:
        a.axhline(i - 0.5, color=GRID, lw=1)
    a.margins(x=0.12)


def discovery(pdf):
    rows = [one("later_summary", heads=h, scope="all") for h in HEADS]
    cost = [one("cost", heads=h) for h in HEADS]
    keys = max(int(k.split("_")[1]) for k in cost[0] if k.startswith("latency_"))
    n, amb = (int(float(rows[0][k])) for k in ("n", "ambiguous"))
    f = sheet(
        "01   /   OFFLINE DISCOVERY",
        "Does B choose a different producer with more heads?",
        f"Of {n:,} later queries, {amb:,} have multiple legal producers. A hit requires a verified relation to a later Fast gap.",
        "Scorer bytes include weights, lookup and scratch. Isolated latency includes null scoring and excludes queueing, verification and publication.",
    )
    dots(
        f,
        [0.14, 0.514, 0.241, 0.164],
        "Discovery F1   /   mean ± SD",
        ["One head", "Two heads", "Four heads"],
        rows,
        COLORS,
        key="f1",
    )
    cells(
        f,
        [0.404, 0.514, 0.553, 0.164],
        ["F1", "Hits", "Shared\nchoices", "Changed\nwinner", "Hits\ngained", "Hits\nlost"],
        [
            [f"{float(r['f1']):.5f}", f"{float(r['hits']):,.1f}"]
            + (
                [
                    f"{float(r[k]):,.1f}"
                    for k in ("common_ambiguous", "rank_changes", "rank_gains", "rank_losses")
                ]
                if i
                else ["—"] * 4
            )
            for i, r in enumerate(rows)
        ],
        COLORS,
    )
    f.text(
        0.043,
        0.425,
        "The last four columns compare against one head on multi-key queries admitted by both models. Counts are means across five fits.",
        size=11.4,
        color=DIM,
    )
    f.text(0.043, 0.362, "Hardware for producer selection", size=13.5, weight="bold")
    cells(
        f,
        [0.043, 0.146, 0.914, 0.147],
        [
            "Heads ×\nwidth",
            "Weights\n(bytes)",
            "Scorer\n(bytes)",
            "Divider\nlanes",
            "MACs\n1 key",
            f"MACs\n{keys} keys",
            "Cycles\n1 key",
            "Cycles\n2 keys",
            f"Cycles\n{keys} keys",
        ],
        [
            [
                f"{r['heads']} × {r['dim']}",
                r["parameters"],
                r["bytes"],
                r["divider_lanes"],
                r["macs_1"],
                r[f"macs_{keys}"],
                r["latency_1"],
                r["latency_2"],
                r[f"latency_{keys}"],
            ]
            for r in cost
        ],
        COLORS,
    )
    save(f, "discovery", pdf)


if __name__ == "__main__":
    discovery(None)
