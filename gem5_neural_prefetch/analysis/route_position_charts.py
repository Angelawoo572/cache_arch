"""Show producer-position opportunities and the cost of choosing a lead online."""

import numpy as np
from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, plt, sheet
from list_charts import label
from matplotlib.colors import to_rgb
from route_trials import OUT, load, read, windows

LEFT, RIGHT, END = 0.043, 0.593, 0.957
METHODS = {"mlp": "MLP", "one": "1 head", "two": "2 heads"}


def sections(fig, left, right):
    for x, (title, detail) in zip((LEFT, RIGHT), (left, right), strict=True):
        fig.text(x, 0.712, title, weight="bold", size=14)
        fig.text(x, 0.669, detail, color=DIM, size=11.1)


def legend(fig, x, items):
    for offset, color, caption in items:
        fig.add_artist(
            plt.Rectangle(
                (x + offset, 0.146),
                0.011,
                0.016,
                transform=fig.transFigure,
                fc=color,
            )
        )
        fig.text(x + offset + 0.017, 0.154, caption, va="center", size=10.6, color=DIM)


def matrix(fig, cols, rows, values, captions, signed=False, extra=()):
    """Position counts share a scale within each row. IPC shares one scale throughout."""
    n = len(cols)
    m = len(rows)
    ax = fig.add_axes([0.139, 0.205, 0.420, 0.392])
    ax.set(xlim=(0, n), ylim=(m + len(extra), 0))
    ax.axis("off")
    for j, text in enumerate(cols):
        ax.text(
            j + 0.5,
            -0.067 * (m + len(extra)),
            text,
            ha="center",
            va="center",
            size=10.1 if signed else 10.5,
            weight="bold",
            color=DIM,
            linespacing=1.12,
        )
    for i, name in enumerate([*rows, *(x[0] for x in extra)]):
        ax.text(
            -0.013 * n,
            i + 0.5,
            name,
            ha="right",
            va="center",
            weight="bold" if i >= m else "normal",
            size=10.7,
        )
    maximum = np.abs(values).max() if signed else values.max(axis=1, keepdims=True)
    strength = np.abs(values) / np.maximum(maximum, 1e-6)
    for (i, j), v in np.ndenumerate(values):
        color = (AMBER if v < 0 else TEAL) if signed else COBALT
        # Blend in RGB so the annotated cells have the same contrast in PDF and PNG.
        t = 0.055 + 0.945 * strength[i, j]
        fill = (1 - t) * np.ones(3) + t * np.asarray(to_rgb(color))
        ax.add_patch(plt.Rectangle((j + 0.016, i + 0.027), 0.968, 0.946, fc=fill))
        ax.text(
            j + 0.5,
            i + 0.5,
            captions[i][j],
            ha="center",
            va="center",
            size=10.6 if signed else 9.4,
            color="white" if t > 0.74 else INK,
            weight="bold" if strength[i, j] > 0.94 else "normal",
        )
    if extra:
        ax.axhline(m, color=INK, lw=1)
    for i, (_, entries) in enumerate(extra):
        for j, text in enumerate(entries):
            ax.text(
                j + 0.5,
                m + i + 0.5,
                text,
                ha="center",
                va="center",
                weight="bold" if not i else "normal",
                color=INK if not i else DIM,
                size=10.7,
            )


def detail(fig, headers, stops, lines):
    """Pair each row of exact values with a horizontal bar on a common scale."""
    ax = fig.add_axes([RIGHT, 0.205, END - RIGHT, 0.392])
    ax.set(xlim=(0, 1), ylim=(len(lines), 0))
    ax.axis("off")
    for i, (x, name) in enumerate(zip(stops, headers, strict=True)):
        ax.text(
            x,
            -0.067 * len(lines),
            name,
            ha="right" if i else "left",
            va="center",
            size=10.6,
            color=DIM,
            weight="bold",
        )
    for i, (numbers, pieces) in enumerate(lines):
        for j, (x, text) in enumerate(zip(stops, numbers, strict=True)):
            ax.text(
                x,
                i + 0.30,
                text,
                ha="right" if j else "left",
                va="center",
                size=11.1,
                weight="bold" if j == 0 else "normal",
            )
        ax.add_patch(plt.Rectangle((0, i + 0.565), 1, 0.185, fc=GRID, alpha=0.4))
        start = 0
        for value, color in pieces:
            ax.add_patch(plt.Rectangle((start, i + 0.565), value, 0.185, fc=color))
            start += value


def offline():
    config = load("fields/choice.json")
    leads = config["leads"]
    use = {
        r["window"]: r
        for r in read(OUT / "fields/early.csv")
        if r["part"] == "1" and r["label"] == "residual"
    }
    ws = [w.split("__")[0] + "__o0" for w in windows()]
    counts = np.array([[int(use[w][f"d{d}"]) for d in leads] for w in ws])
    labels = [
        [f"{v:,}" if int(use[w]["sampled"]) else "—" for v in row]
        for row, w in zip(counts, ws, strict=True)
    ]
    held = {r["method"]: r for r in read(OUT / "fields/summary.csv") if r["scope"] == "all"}
    methods = {"fixed": f"Fixed {config['fixed']}", **METHODS}
    maximum = max(1.0, *(float(held[k]["free_residual"]) for k in methods))
    fig = sheet(
        "14   /   PRODUCER POSITIONS",
        "Which producer element could reach the missing line?",
        "A lead counts producer steps ahead. A target is a distinct consumer load that both Fast and the shadow missed or reached late.",
        "Targets can appear under several leads. The later replay holds execution fixed and charges each model its own delay before issuing.",
    )
    sections(
        fig,
        (
            "Earlier calibration windows",
            "Distinct targets per lead. Darkest blue marks each row’s maximum.",
        ),
        ("Later replay", "MLP and attention heads each choose one position."),
    )
    matrix(fig, [str(d) for d in leads], [label(w) for w in ws], counts, labels)
    fig.text(
        LEFT,
        0.147,
        "Zero means no timely targets. A dash means no sampled queries.",
        size=10.6,
        color=DIM,
    )
    lines = []
    for kind, title in methods.items():
        r = held[kind]
        free = float(r["free_residual"])
        timed = float(r["residual"])
        cost = int(float(r["extra_cycles"]))
        assert 0 <= timed <= free
        numbers = [f"{title}   +{cost}", f"{free:,.1f}", f"{timed:,.1f}", f"{free - timed:,.1f}"]
        lines.append((numbers, [(timed / maximum, TEAL), ((free - timed) / maximum, AMBER)]))
    detail(fig, ["Rule + cycles", "No delay", "Timed", "Lost"], [0, 0.505, 0.766, 1], lines)
    legend(fig, RIGHT, [(0, TEAL, "Still timely"), (0.155, AMBER, "Lost to decision time")])
    return fig


def live():
    lock = load("position.json")
    fixed = load("fields/choice.json")["fixed"]
    summary = {r["arm"]: r for r in read(OUT / "position_summary.csv") if r["scope"] == "all"}
    held = {(r["arm"], r["scope"]): r for r in read(OUT / "position_windows.csv")}
    arms = ["pooled_root", *lock["arms"]]
    ws = windows()
    columns, names = [], []
    for a in arms:
        if a == "pooled_root":
            columns.append(f"Pooled root\nLead {lock['scaled']}")
        elif a == "pos_fixed":
            columns.append(f"Fixed\nLead {fixed}")
            names.append(f"Fixed {fixed}")
        else:
            r = lock["arms"][a]
            method = METHODS[r["kind"]]
            mode = "reuse" if r["reuse"] else "fresh"
            columns.append(f"{method}\n{mode.title()}")
            names.append(f"{method} · {mode}")
    ipc = "ipc_vs_conventional"
    delta = np.array([[float(held[a, w][ipc]) for a in arms] for w in ws])
    labels = [[f"{v:+.2f}%" for v in row] for row in delta]
    extra = [
        ("Mean change", [f"{float(summary[a][ipc]):+.2f}%" for a in arms]),
        ("Seed SD (pp)", [f"{float(summary[a][ipc + '_sd']):.2f}" for a in arms]),
        (
            "Wins",
            [f"{summary[a]['paired_wins_vs_conventional']} / {summary[a]['pairs']}" for a in arms],
        ),
    ]
    fig = sheet(
        "15   /   LIVE POSITION SELECTION",
        "Does choosing the producer element improve IPC?",
        "Every design uses the same root gate. A fresh decision scores the positions again. Reuse can take a published lead from an earlier grant.",
        "IPC ratios combine windows geometrically within each seed. Wins count faster runs against D32. Added cycles per query include waiting for MACs.",
    )
    sections(
        fig,
        (
            "Later IPC change against D32",
            "Each cell averages five seeds. The bottom rows summarize all windows.",
        ),
        ("Cost of choosing a lead", "Queue shows mean issuer occupancy. Delay is in cycles."),
    )
    matrix(fig, columns, [label(w) for w in ws], delta, labels, signed=True, extra=extra)
    legend(fig, LEFT, [(0, TEAL, "Higher IPC"), (0.127, AMBER, "Lower IPC")])
    lines = []
    for a, title in zip(arms[1:], names, strict=True):
        r = summary[a]
        fresh, reuse, fallback = [float(r[f"pos_{k}_pct"]) for k in ("fresh", "reuse", "fallback")]
        numbers = [
            title,
            f"{float(r['ipc_vs_pos_fixed']):+.2f}%",
            f"{float(r['issuer_mean']):.3f}",
            f"{float(r['pos_cycles_per_query']):.2f}",
            f"{reuse:.1f}%",
        ]
        bars = [(fresh / 100, COBALT), (reuse / 100, TEAL), (fallback / 100, AMBER)]
        lines.append((numbers, bars))
    detail(
        fig,
        ["Rule", "IPC vs fixed", "Queue", "Delay", "Reuse"],
        [0, 0.425, 0.62, 0.805, 1],
        lines,
    )
    legend(fig, RIGHT, [(0, COBALT, "Fresh"), (0.10, TEAL, "Reused"), (0.21, AMBER, "Fallback")])
    return fig


def positions(book=None):
    from route_charts import save

    save(offline(), book, "positions")
    save(live(), book, "position_ipc")


if __name__ == "__main__":
    positions()
