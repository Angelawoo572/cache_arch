"""One English briefing, built entirely from the checked-in results."""

from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, plt, sheet
from brain_charts import (
    OUT,
    ablations,
    coverage,
    full,
    labels,
    opportunity,
    relation,
    rows,
    save,
    summary,
)
from brain_diagram import architecture
from brain_fanout_plot import plot as fanout
from brain_flow import activity, complement, paired, pressure, residuals
from brain_selection import plot as select
from matplotlib.backends.backend_pdf import PdfPages


def opening():
    data = summary("full")
    j = data["joint"]
    f = sheet(
        "FULL GEM5    /    FIVE TRAINING SEEDS",
        "Where can a neural prefetcher help?",
        "Eight graph workloads across five algorithms. Each simulation warms for 5M instructions and measures the next 20M.",
        "All arms include Stride + SPP. D32 is a conventional table engine. IPC and traffic summarize geometric ratios across windows, averaged over training seeds.",
    )
    for i, (key, title, col) in enumerate(
        [
            ("ipc_vs_fast", "IPC vs. Stride + SPP", TEAL),
            ("ipc_vs_conventional", "IPC vs. D32", AMBER),
            ("traffic_vs_fast", "DRAM traffic vs. Stride + SPP", COBALT),
        ]
    ):
        x = 0.043 + 0.31 * i
        f.text(x, 0.695, title, color=DIM, weight="bold", size=12)
        f.text(x, 0.598, f"{float(j[key]):+.2f}%", weight="bold", size=33, color=col)
    names = [
        "Stride + SPP",
        "D32, one link",
        "D32, full table",
        "Joint neural",
        "B only",
        "Geometric B",
        "Held-out fit",
    ]
    keys = ["fast", "step", "conventional", "joint", "b_only", "closest", "transfer"]
    for x, t in zip(
        [0.043, 0.333, 0.507, 0.71, 0.949],
        ["Design", "IPC", "IPC vs. Fast", "DRAM vs. Fast", "IPC vs. D32"],
        strict=True,
    ):
        f.text(x, 0.505, t, size=12, color=DIM, weight="bold", ha="left" if x == 0.043 else "right")
    for i, (label, key) in enumerate(zip(names, keys, strict=True)):
        y = 0.454 - i * 0.048
        r = data[key]
        is_bold = key == "joint"
        parts = [
            label,
            f"{float(r['ipc']):.3f}",
            *[
                f"{float(r[k]):+.2f}%"
                for k in ("ipc_vs_fast", "traffic_vs_fast", "ipc_vs_conventional")
            ],
        ]
        for x, p in zip([0.043, 0.333, 0.507, 0.71, 0.949], parts, strict=True):
            f.text(
                x,
                y,
                p,
                size=12.6,
                weight="bold" if is_bold else "normal",
                ha="left" if x == 0.043 else "right",
                color=TEAL if is_bold else INK,
            )
        f.add_artist(
            plt.Line2D(
                [0.043, 0.953], [y - 0.017] * 2, transform=f.transFigure, color=GRID, lw=0.85
            )
        )
    save(f, "overview")


def hardware():
    ledger = [r for r in rows("storage") if r["selected"] == "1" and r["packing"] == "packed"]
    groups = {}
    for r in ledger:
        groups[r["group"]] = groups.get(r["group"], 0) + int(r["bits"])
    total = (sum(groups.values()) + 7) // 8
    (d32,) = [
        int(r["bits"]) / 8 for r in rows("../traversal/hardware") if r["component"] == "total"
    ]
    learned = sum(int(r["bits"]) for r in ledger if r["component"].endswith("_weights"))
    j = summary("full")["joint"]
    f = sheet(
        "FULL GEM5    /    HARDWARE BUDGET",
        "What does the neural path cost?",
        "The local history is the largest storage block. The Indicator does most of the arithmetic on the shared 32-lane array.",
        "Storage excludes Fast, native caches and TLBs. These estimates do not measure SRAM ports, comparator area, wire delays, power or timing closure.",
    )
    for i, (head, value) in enumerate(
        [
            ("Packed storage", f"{total / 1024:.2f} KiB"),
            ("Relative to D32", f"{total / d32:.2f}×"),
            ("Weight fields", f"{learned // 8} B"),
            ("Array utilization", f"{float(j['use_mac_pct']):.2f}%"),
        ]
    ):
        x = 0.043 + i * 0.23
        f.text(x, 0.722, head, color=DIM, size=12)
        f.text(x, 0.657, value, color=INK, weight="bold", size=21)
    f.text(0.043, 0.56, "Incremental storage by block", size=14, weight="bold", color=INK)
    f.text(0.55, 0.56, "Arithmetic by network", size=14, weight="bold", color=INK)
    for i, (key, bits) in enumerate(sorted(groups.items(), key=lambda r: -r[1])):
        y = 0.501 - i * 0.060
        f.text(0.043, y, key, size=11.6, va="center", color=INK)
        f.add_artist(
            plt.Line2D(
                [0.224, 0.224 + 0.173 * bits / max(groups.values())],
                [y, y],
                transform=f.transFigure,
                color=COBALT,
                lw=11,
                solid_capstyle="butt",
            )
        )
        f.text(
            0.479,
            y,
            f"{bits / 8192:.2f} KiB",
            ha="right",
            va="center",
            size=11.7,
            weight="bold",
            color=INK,
        )
    for i, (k, head, detail) in enumerate(
        [
            ("indicator", "Indicator", "Two-cycle lookup. Fresh scoring adds eight cycles."),
            (
                "b",
                "Relation attention",
                "Three to eleven issue cycles, then five for verification and result.",
            ),
            ("a", "Spatial CNN", "Nine cycles after permission, before issuer delay."),
        ]
    ):
        y = 0.494 - i * 0.127
        n = float(j["mac_" + k])
        f.text(0.55, y, head, size=12.7, weight="bold", color=TEAL)
        f.text(
            0.948,
            y,
            f"{n / 1e6:,.1f}M MACs    {n / float(j['macs']):.1%}",
            ha="right",
            size=12.3,
            weight="bold",
            color=INK,
        )
        f.text(0.55, y - 0.046, detail, size=10.9, color=DIM)
    save(f, "hardware")


def local_path():
    """Show the two extreme measured effects without specifying either workload."""
    from statistics import mean

    runs = rows("full")
    ratios = [r for r in rows("windows") if r["arm"] == "b_only" and r["phase"] == "full"]
    ratios.sort(key=lambda r: float(r["ipc_vs_joint"]))
    f = sheet(
        "FULL GEM5    /    LOCAL PREDICTION",
        "When is the local path worth keeping?",
        "The largest loss and largest gain after disabling A, measured on the same windows with the same five training seeds.",
        "B alone skips the gate on unlinked loads. Removing A changes compute contention, decisions and memory traffic together. Counts are per-window means.",
    )
    for i, r in enumerate([ratios[0], ratios[-1]]):
        w = r["window"]
        x = 0.043 + i * 0.475
        f.text(x, 0.716, labels([w])[0], color=INK, size=17, weight="bold")
        f.text(
            x,
            0.648,
            f"{float(r['ipc_vs_joint']):+.2f}% IPC",
            color=TEAL if float(r["ipc_vs_joint"]) > 0 else AMBER,
            weight="bold",
            size=19,
        )
        f.text(
            x + 0.214,
            0.648,
            f"{float(r['traffic_vs_joint']):+.2f}% DRAM",
            color=TEAL if float(r["traffic_vs_joint"]) < 0 else AMBER,
            weight="bold",
            size=19,
        )
        for dx, title in [(0.306, "Joint"), (0.42, "B only")]:
            f.text(x + dx, 0.574, title, ha="right", size=12, color=DIM, weight="bold")
        columns = [
            ("A lines issued", ["local_sent"]),
            ("Fresh gate evaluations", ["evaluated"]),
            ("Gate and lookup drops", ["indicator_drops", "decision_drops"]),
            ("Eligible B links", ["edges"]),
            ("Root plans", ["root_plans"]),
            ("Child lines issued", ["children_sent"]),
            ("Tagged child uses", ["use_child"]),
        ]
        for j, (label, keys) in enumerate(columns):
            y = 0.521 - j * 0.057
            f.text(x, y, label, size=12, color=INK)
            for a, dx in [("joint", 0.306), ("b_only", 0.42)]:
                vals = [
                    sum(float(t.get("learned_" + k) or 0) for k in keys)
                    for t in runs
                    if t["window"] == w and t["arm"] == a
                ]
                assert len(vals) == int(r["seeds"])
                f.text(
                    x + dx,
                    y,
                    f"{mean(vals):,.0f}",
                    size=12,
                    color=INK,
                    ha="right",
                    weight="bold" if j in [0, 1, 5] else "normal",
                )
            f.add_artist(
                plt.Line2D(
                    [x, x + 0.42], [y - 0.015] * 2, transform=f.transFigure, color=GRID, lw=0.9
                )
            )
    save(f, "local_path")


def book():
    with PdfPages(
        OUT / "Neural-Prefetching.pdf",
        metadata={"CreationDate": None, "Title": "Where can a neural prefetcher help?"},
    ) as pdf:
        save.book = pdf
        opening()
        architecture(pdf)
        opportunity()
        select([r for r in rows("selection") if r["phase"] == "tune"])
        full()
        coverage()
        complement()
        residuals()
        pressure()
        hardware()
        activity()
        relation()
        paired()
        local_path()
        ablations()
        fanout(pdf)
        save.book = None


if __name__ == "__main__":
    book()
