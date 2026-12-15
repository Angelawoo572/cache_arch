"""Draw the live implementation. Render with the same type as other study figures."""

from pathlib import Path

from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "measurement/brain"
PURPLE = "#64499A"


def architecture(book=None):
    fig = plt.figure(figsize=(17, 11.6), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")

    def line(x, y, s, size=12, color=INK, bold=False, align="left"):
        ax.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            ha=align,
            va="center",
        )

    def zone(x, y, w, h, fill, stroke=GRID):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=0.7",
                facecolor=fill,
                edgecolor=stroke,
                lw=1.15,
            )
        )

    def arrow(x1, y1, x2, y2, color=DIM):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 1.6,
                "color": color,
                "mutation_scale": 14,
                "shrinkA": 0,
                "shrinkB": 1,
            },
        )

    def card(x, y, w, h, tag, title, body, fill, color):
        zone(x, y, w, h, fill)
        line(x + 1.4, y + h - 2.3, tag, 10, color, True)
        line(x + 1.4, y + h - 5.5, title, 14, INK, True)
        for i, t in enumerate(body):
            line(x + 1.4, y + h - 8.6 - 2.42 * i, t, 11.5)

    line(4, 96, "GEM5    /    ONLINE PREFETCHING", 11, TEAL, True)
    line(96, 96, "OFFLINE FIT    /    FROZEN INTEGER WEIGHTS", 11, DIM, True, "right")
    line(4, 91.2, "Which future lines still need help?", 25, INK, True)
    line(
        4,
        87.2,
        "Each commit updates the evidence. A shared neural gate decides whether to spend an issue opportunity.",
        14,
        DIM,
    )
    zone(4, 78, 92, 6, "#EDF3F7")
    line(5.4, 81, "Committed load", 14, INK, True)
    line(
        20,
        81,
        "PC and address  ·  width and returned value  ·  time in service  ·  miss, late and timely feedback",
        13,
        DIM,
    )
    x0 = 4
    x1 = 29.5
    x2 = 63
    card(
        x0,
        54,
        22.5,
        20,
        "ALWAYS ON",
        "Stride + SPP",
        [
            "Conventional predictors keep",
            "running on their own events.",
            "All requests compete for the",
            "same two slots per 16 cycles.",
        ],
        "#F2F5F7",
        DIM,
    )
    card(
        x1,
        54,
        30.5,
        20,
        "PUBLISHED HISTORY",
        "Per-PC state",
        [
            "Last 8 outcomes, interval and service,",
            "age of last gap, line step and run length.",
            "Actual timely ML uses restore evidence.",
            "Weights stay fixed throughout the run.",
        ],
        "#EBF7F4",
        TEAL,
    )
    card(
        x2,
        54,
        33,
        20,
        "B    /    LEARN ON COMMIT",
        "4-D cross-attention",
        [
            "Query the last 8 loads for a producer.",
            "Score legal transforms and a null key.",
            "Two distinct pairs publish a relation.",
            "Keep its base, width, shift and stride.",
        ],
        "#F3F0F9",
        PURPLE,
    )
    arrow(44.75, 78, 44.75, 74, TEAL)
    arrow(79.5, 78, 79.5, 74, PURPLE)
    arrow(26.5, 64, 29.5, 64)
    zone(29.5, 37.5, 66.5, 12.5, "#E9F1FC", "#A4BDD9")
    line(31, 47.5, "NEURAL INDICATOR    /    12 → 8 → 6", 11, COBALT, True)
    line(
        31,
        44.2,
        "Score A, B and their joint benefit. Predict no gap, a near gap or a later gap.",
        13.5,
        INK,
        True,
    )
    line(
        31,
        40.8,
        "Reuse a matching recent decision or run the gate. B requires a supported producer link.",
        12.2,
        DIM,
    )
    arrow(44.75, 54, 44.75, 50, TEAL)
    arrow(79.5, 54, 79.5, 50, PURPLE)
    card(
        x1,
        13,
        30.5,
        20,
        "A    /    SPATIAL CNN",
        "Generate a set of lines",
        [
            "Five taps scan 8 distance bins.",
            "Reward, byte step and service shift",
            "all scores. Skip recent lines.",
            "Propose zero to four local lines.",
        ],
        "#EBF7F4",
        TEAL,
    )
    card(
        x2,
        13,
        33,
        20,
        "B    /    EXECUTE THE LINK",
        "Read a root, then use its value",
        [
            "Root = address + stride × lead.",
            "Wait for real data before computing",
            "base + transform(value). A second",
            "published link can extend the chain.",
        ],
        "#F3F0F9",
        PURPLE,
    )
    arrow(44.75, 37.5, 44.75, 33, TEAL)
    arrow(79.5, 37.5, 79.5, 33, PURPLE)
    line(46, 35.3, "A or both", 10.5, TEAL, True)
    line(80.75, 35.3, "B or both", 10.5, PURPLE, True)
    arrow(29.5, 44, 24.3, 44, DIM)
    line(26.8, 46, "Neither", 10, DIM, True, "center")
    arrow(24.3, 54, 24.3, 8.9, DIM)
    zone(4, 19, 18.6, 15, "#FFF5E9", "#EEDAC2")
    line(5.4, 31.4, "SHARED COMPUTE", 10, AMBER, True)
    line(5.4, 28, "32 integer MAC lanes", 13.5, INK, True)
    line(5.4, 25, "Bounded queues charge for", 11.5)
    line(5.4, 22.5, "discovery, gating and A.", 11.5)
    arrow(44.75, 13, 44.75, 8.9, TEAL)
    arrow(79.5, 13, 79.5, 8.9, PURPLE)
    zone(4, 2.7, 92, 6.2, INK, INK)
    line(5.4, 5.8, "Shared issue path", 14, "white", True)
    line(
        22,
        5.8,
        "Rebook when late    →    translate    →    check tags and MSHRs    →    issue    →    feed back actual use",
        12.5,
        "white",
    )
    fig.savefig(OUT / "architecture.png", dpi=165)
    fig.savefig(OUT / "architecture.pdf", metadata={"CreationDate": None})
    if book is not None:
        book.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    architecture()
