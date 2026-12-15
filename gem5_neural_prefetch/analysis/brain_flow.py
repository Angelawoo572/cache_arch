"""Activity and pressure diagrams for the full held-window measurements."""

import numpy as np
from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, plt, sheet
from brain_charts import PURPLE, frame, labels, rows, save, summary


def fmt(v):
    return f"{v / 1e6:.2f}M" if v >= 1e6 else f"{v / 1000:.1f}k" if v >= 1e3 else f"{v:,.0f}"


def activity():
    r = summary("full")["joint"]

    def val(name):
        return float(r[name])

    f = sheet(
        "FULL GEM5    /    ACCOUNTING",
        "Where do the opportunities go?",
        "Counts over the eight held windows, averaged across five seeds. Local and linked plans share a gate and an issuer.",
        "Queries and issued lines use different units. Resident roots can yield children without a new read. Tag uses are finite-directory observations, including speculative traffic.",
    )
    top = [
        ("A only", "a_only", TEAL),
        ("B only", "b_only", PURPLE),
        ("Both", "both", COBALT),
        ("Neither", "neither", DIM),
        ("Gate + lookup drops", None, AMBER),
    ]
    for i, (title, key, c) in enumerate(top):
        n = val(key) if key else val("decision_drops") + val("indicator_drops")
        x = 0.044 + i * 0.182
        f.text(x, 0.715, title, size=11, color=DIM)
        f.text(x, 0.656, fmt(n), size=21, weight="bold", color=c)
    for i, (title, color, values) in enumerate(
        [
            (
                "A    /    Local distance filter",
                TEAL,
                [
                    ("Permission", val("a_only") + val("both")),
                    ("CNN evaluated", val("a_evaluated")),
                    ("Nonempty set", val("a_evaluated") - val("abstain")),
                    ("Lines proposed", val("local_plans")),
                    ("Lines issued", val("local_sent")),
                    ("Tagged uses", val("use_local")),
                ],
            ),
            (
                "B    /    Linked address plan",
                PURPLE,
                [
                    ("Eligible edge", val("edges")),
                    ("Permission", val("b_only") + val("both")),
                    ("Root planned", val("root_plans")),
                    ("Root issued", val("roots_sent")),
                    ("Child issued", val("children_sent")),
                    ("Tagged child uses", val("use_child")),
                ],
            ),
        ]
    ):
        a = frame(f, 0.17 + i * 0.472, 0.318, [x[0] for x in values], title, "", 0.163, 0.392)
        v = np.array([x[1] for x in values])
        a.barh(np.arange(len(v)), v, color=color, height=0.54)
        a.set_xticks([])
        for j, n in enumerate(v):
            a.text(n + 0.025 * v.max(), j, fmt(n), size=11.4, weight="bold", va="center")
        a.set_xlim(0, max(v.max(), 1) * 1.33)
        a.axhline(2.5, lw=0.8, color=GRID)
    save(f, "activity")


def pressure():
    f = sheet(
        "FULL GEM5    /    PRESSURE",
        "What does each design ask of the memory system?",
        "L2 pressure is sampled at demand accesses. Translation counts include all plan attempts. Traffic is relative to Stride + SPP.",
        "Each row represents 20M measured instructions. Neural bars average five training seeds. Translation hits and misses refer to modeled prefetch checks.",
    )
    controls = rows("control")
    neural = [r for r in rows("full") if r["arm"] == "joint"]
    ws = sorted({r["window"] for r in controls})

    def value(w, arm, k):
        a = [float(r[k]) for r in controls + neural if r["window"] == w and r["arm"] == arm]
        return sum(a) / len(a)

    for j, (title, units, x) in enumerate(
        [
            ("L2 in service", "Mean occupied MSHRs", 0.161),
            ("Translation misses", "Per 1,000 instructions", 0.448),
            ("DRAM traffic", "Change (%)", 0.733),
        ]
    ):
        ax = frame(f, x, 0.22, labels(ws) if j == 0 else [""] * len(ws), title, units, 0.21, 0.43)
        for k, (arm, col, name) in enumerate(
            [("fast", DIM, "Fast"), ("joint", TEAL, "Joint"), ("conventional", PURPLE, "D32")]
        ):
            out = []
            for w in ws:
                if j == 0:
                    y = value(w, arm, "in_service_l2_sum") / max(
                        1, value(w, arm, "pressure_samples")
                    )
                if j == 1:
                    y = value(w, arm, "xlat_misses") / 20000
                if j == 2:
                    y = 100 * (
                        value(w, arm, "dram_bytes_per_ki") / value(w, "fast", "dram_bytes_per_ki")
                        - 1
                    )
                out.append(y)
            ax.barh(np.arange(len(ws)) + (k - 1) * 0.24, out, height=0.195, color=col, label=name)
        ax.axvline(0, lw=0.8, color=INK)
        ax.legend(
            loc="lower center",
            ncol=3,
            bbox_to_anchor=(0.5, 1.0),
            frameon=False,
            fontsize=10.1,
            columnspacing=1.0,
            handlelength=1,
        )
        ax.title.set_y(1.055)
    save(f, "pressure")


def complement():
    f = sheet(
        "FULL GEM5    /    COMPLEMENTARITY",
        "Which late or missed loads did the other design reach?",
        "A rescue is a timely first use on a load that remained late or missed under the alternative. Each bar uses its own residual denominator.",
        "Paired by committed load on the fixed no-prefetch L2 miss cohort. These arms ran separately. The overlap does not estimate the speedup of a combined engine.",
    )
    table = {r["scope"]: r for r in rows("overlap_summary") if r["cohort"] == "original"}
    order = sorted(w for w in table if w.startswith("gap_")) + ["all", "no_pr"]
    for i, (field, title, col) in enumerate(
        [
            ("joint_rescue_share", "Joint timely among D32 residuals", TEAL),
            ("d32_rescue_share", "D32 timely among joint residuals", PURPLE),
        ]
    ):
        names = labels(order[:-2]) + ["All eight", "Without PR"]
        ax = frame(
            f,
            0.17 + i * 0.421,
            0.35,
            names if i == 0 else [""] * len(order),
            title,
            "Share of residual loads (%)",
        )
        v = [100 * float(table[w][field]) for w in order]
        ax.barh(range(len(v)), v, height=0.57, color=col)
        ax.axhline(len(v) - 2.5, color=GRID)
        ax.set_xlim(0, 81)
        for j, n in enumerate(v):
            ax.text(n + 1, j, f"{n:.1f}", ha="left", va="center", weight="bold", size=11)
    save(f, "complement")


def residuals():
    data = rows("residual_sites")
    all_loads = sum(float(r["window_residual"]) for r in data)
    ratio = sum(float(r["residual_now"]) for r in data) / all_loads
    f = sheet(
        "FULL GEM5    /    RESIDUAL LOADS",
        "Which load still needs help?",
        f"The leading PC in each window accounts for {ratio:.1%} of all joint residuals in aggregate. All five training seeds agree on each leading PC.",
        "Residuals are late merges or repeat misses in the original no-prefetch L2 miss cohort. D32 uses the same load instances in a separate run.",
    )
    left = [
        (0.044, "Window", labels([r["window"] for r in data])),
        (0.203, "Consumer PC", [r["pc"] for r in data]),
        (0.353, "Residuals", [f"{float(r['residual_now']):,.0f}" for r in data]),
    ]
    y0, dy = 0.625, 0.059
    for x, title, values in left:
        align = "right" if title == "Residuals" else "left"
        f.text(x, 0.696, title, size=11, weight="bold", color=INK, ha=align)
        for j, v in enumerate(values):
            f.text(x, y0 - j * dy, v, color=INK, size=11.5, ha=align, va="center")
    for x, title, key, c in [
        (0.389, "Share of window", "share_of_window", COBALT),
        (0.588, "Late at this PC", "late_share", AMBER),
        (0.788, "Timely with D32", "d32_rescue_share", PURPLE),
    ]:
        f.text(x, 0.696, title, size=11, weight="bold", color=INK)
        ax = f.add_axes([x, y0 - dy * (len(data) - 0.5), 0.164, dy * len(data)])
        ax.set_axis_off()
        ax.set_ylim(len(data) - 0.5, -0.5)
        ax.set_xlim(0, 1.57)
        v = [float(r[key]) for r in data]
        ax.barh(range(len(v)), [1] * len(v), height=0.38, color=GRID)
        ax.barh(range(len(v)), v, height=0.38, color=c)
        for j, a in enumerate(v):
            s = "<0.1%" if 0 < a < 0.001 else f"{a:.1%}"
            ax.text(1.56, j, s, size=11, color=INK, ha="right", va="center")
    f.text(
        0.044,
        0.141,
        "The first fraction uses all residuals in the window. The other two use only those at the listed PC.",
        size=11.3,
        color=DIM,
    )
    save(f, "residuals")


def paired():
    """Percentage changes within each window and seed before aggregation."""
    table = {(r["window"], r["arm"]): r for r in rows("windows") if r["phase"] == "full"}
    total = summary("full")
    ws = sorted({w for w, _ in table})
    f = sheet(
        "FULL GEM5    /    MATCHED CONTROLS",
        "Do the generators improve the whole machine?",
        "Each column compares a change to the locked joint system. Teal marks higher IPC or lower DRAM bytes per thousand instructions.",
        "Rows average paired changes over five seeds. The last row averages the geometric ratios across all eight windows within each seed. Spread is one seed SD.",
    )
    names = labels(ws) + ["All eight"]
    for j, name in enumerate(names):
        f.text(
            0.043,
            0.602 - 0.0525 * j,
            name,
            color=INK,
            size=11.8,
            weight="bold" if j == len(ws) else "normal",
            va="center",
        )
    for i, (arm, title, detail) in enumerate(
        [
            ("b_only", "B only", "No A or gate on unlinked loads"),
            ("closest", "Geometric B", "Smallest absolute base, no attention"),
            ("transfer", "Held-out fit", "Exclude the evaluated algorithm"),
        ]
    ):
        x = 0.189 + i * 0.26
        f.text(x + 0.116, 0.728, title, size=14, color=INK, weight="bold", ha="center")
        f.text(x + 0.116, 0.689, detail, size=10.4, color=DIM, ha="center")
        for z, (k, label) in enumerate(
            [("ipc_vs_joint", "IPC (%)"), ("traffic_vs_joint", "DRAM (%)")]
        ):
            col = x + 0.055 + z * 0.122
            f.text(col, 0.643, label, size=11, weight="bold", color=INK, ha="center")
            for j, r in enumerate([table[w, arm] for w in ws] + [total[arm]]):
                value, sd = float(r[k]), float(r[k + "_sd"])
                c = TEAL if value * (1 - 2 * z) > 0 else AMBER
                if abs(value) < 0.005:
                    c = DIM
                f.text(
                    col,
                    0.602 - 0.0525 * j,
                    f"{value:+.2f} ± {sd:.2f}",
                    size=11.1,
                    weight="bold" if j == len(ws) else "normal",
                    va="center",
                    ha="center",
                    color=c,
                )
    f.add_artist(plt.Line2D([0.043, 0.951], [0.209, 0.209], transform=f.transFigure, color=GRID))
    save(f, "paired")


if __name__ == "__main__":
    residuals()
    paired()
    activity()
    pressure()
    complement()
