"""Live datapath and trigger timing. Numerical labels come from the archived model images."""

from pathlib import Path

from address_charts import AMBER, COBALT, DIM, INK, TEAL, plt, sheet
from list_charts import PURPLE
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1] / "measurement/brain"
OUT = ROOT / "schedule"


def image(name):
    p = next(iter(sorted((ROOT / name / "models").glob("full_*.txt"))))
    return p.read_text().splitlines()[0].split()


def box(f, x, y, width, h, color, title, lines):
    c = FancyBboxPatch(
        (x, y),
        width,
        h,
        transform=f.transFigure,
        boxstyle="round,pad=0.001,rounding_size=0.006",
        lw=1.4,
        facecolor=color + "09",
        edgecolor=color,
    )
    f.add_artist(c)
    f.text(
        x + width / 2,
        y + h * 0.73,
        title,
        size=12.6,
        weight="bold",
        color=color,
        ha="center",
        va="center",
    )
    for j, line in enumerate(lines):
        f.text(
            x + width / 2,
            y + h * (0.45 - 0.21 * j),
            line,
            ha="center",
            va="center",
            size=10.7,
            color=INK,
        )


def arrow(f, x1, x2, y):
    f.add_artist(
        plt.matplotlib.patches.FancyArrowPatch(
            (x1 + 0.003, y),
            (x2 - 0.003, y),
            arrowstyle="-|>",
            mutation_scale=13,
            color=DIM,
            linewidth=1.3,
            transform=f.transFigure,
        )
    )


def main():
    a, b, c = (image(k) for k in ("a", "b", "c"))
    local = next(iter(sorted((ROOT / "routing/models").glob("local_*.txt")))).read_text().split()
    f = sheet(
        "ONLINE   /   ONE SHARED CORE",
        "A predicts nearby lines. B reads a value to name the next lines.",
        "Fast stays active. Two MLPs can admit A, B, both or neither. The broad B cutoff favors recall. Online feedback updates state.",
        "Two packets per 16 cycles across all paths. The pressure controller and consumer order tests run separately.",
    )
    f.texts[0].set_text("GEM5    /    NEURAL PREFETCHING")
    x = [0.044, 0.27, 0.496, 0.722]
    w = 0.201
    h = 0.129

    def flow(y, label, cards):
        f.text(0.044, y + h + 0.018, label, color=DIM, size=11, weight="bold")
        for i, (color, head, lines) in enumerate(cards):
            box(f, x[i], y, w, h, color, head, lines)
            if i:
                arrow(f, x[i - 1] + w, x[i], y + h / 2)

    flow(
        0.597,
        "01    /    DEMAND AND CONVENTIONAL PREFETCHING",
        [
            (TEAL, "CPU demand", ["Load PC and address", "Issue and data return"]),
            (TEAL, "Fast", ["L1 stride and L2 SPP", "Predict on their own events"]),
            (TEAL, "Memory hierarchy", ["Admit or merge requests", "Track demand and fills"]),
            (INK, "At retirement", ["Publish outcomes and time", "Update histories by load PC"]),
        ],
    )
    flow(
        0.392,
        "02    /    LOCAL PREDICTION AT COMMIT",
        [
            (
                COBALT,
                "Spatial evidence",
                ["Resolved gaps and rescues", "Line distances and recency"],
            ),
            (
                COBALT,
                "Local permission",
                [f"{local[1]} → {local[2]} → 1    /    MLP", "Read state and decide on A"],
            ),
            (
                COBALT,
                "A   /   spatial CNN",
                [f"{a[1]} bins    /    up to {a[9]} lines", "Skip recent predictions"],
            ),
            (
                INK,
                "Queue local lines",
                ["Translate and check the cache", "Compete for real packets"],
            ),
        ],
    )
    flow(
        0.187,
        "03    /    VALUE-DEPENDENT PREDICTION AT COMMIT OR ON A LATER COMPLETION",
        [
            (
                PURPLE,
                "B   /   cross-attention",
                ["A consumer queries past loads", "Keep a relation or abstain"],
            ),
            (
                PURPLE,
                "Root permission",
                [f"{c[1]} → {c[2]} → 6    /    MLP", "Reuse a tagged B decision"],
            ),
            (
                AMBER,
                "Fetch a future field",
                ["Producer address + d × stride", f"Index lead d = {b[6]} strides"],
            ),
            (
                PURPLE,
                "Queue consumer lines",
                ["Wait for the real value", "Apply up to two transforms"],
            ),
        ],
    )
    f.text(
        0.044,
        0.136,
        "A completion needs a previously published grant. A new relation learned at retirement cannot rescue an earlier completion.",
        size=11.2,
        color=DIM,
    )
    f.canvas.draw()
    for t in f.texts:
        box_t = t.get_window_extent(f.canvas.get_renderer())
        assert 0 < box_t.x0 < box_t.x1 < f.bbox.xmax, t.get_text()
    f.savefig(OUT / "path.png", dpi=150)
    f.savefig(OUT / "path.pdf", metadata={"CreationDate": None})
    plt.close(f)


if __name__ == "__main__":
    main()
