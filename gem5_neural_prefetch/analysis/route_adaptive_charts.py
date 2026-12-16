"""Compare the early wait proxy with later, closed-loop gem5 runs."""

from collections import Counter
from statistics import mean

from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, plt, sheet
from list_charts import label
from route_position_charts import END, LEFT, METHODS, RIGHT, detail, sections
from route_trials import OUT, load, read, windows


def lead_choices(fig, leads, rows):
    # A missing window has no eligible anchors. It contributes no zero-valued votes.
    early = [w.split("__")[0] + "__o0" for w in windows()]
    active = [w for w in early if any(r["window"] == w for r in rows)]
    n, m = len(leads), len(active)
    ax = fig.add_axes([0.139, 0.205, 0.420, 0.392])
    ax.set(xlim=(0, n + 1.2), ylim=(m, 0))
    ax.axis("off")
    for j, name in enumerate([*leads, "Wait Δ"]):
        x = j + (0.6 if j == n else 0.5)
        ax.text(x, -0.067 * m, name, ha="center", va="center", size=10.6, weight="bold", color=DIM)
    for i, w in enumerate(active):
        group = [r for r in rows if r["window"] == w]
        ax.text(-0.1, i + 0.5, label(w), ha="right", va="center", size=10.7)
        for j, d in enumerate(leads):
            share = mean(int(r[f"d{d}"]) / int(r["samples"]) for r in group)
            ax.add_patch(
                plt.Rectangle(
                    (j + 0.016, i + 0.027), 0.968, 0.946, fc=COBALT, alpha=0.055 + 0.945 * share
                )
            )
            ax.text(
                j + 0.5,
                i + 0.5,
                f"{share:.1%}",
                ha="center",
                va="center",
                size=10.5,
                color="white" if share > 0.66 else INK,
            )
        delta = mean(float(r["ratio"]) for r in group) - 1
        ax.text(
            n + 0.6,
            i + 0.5,
            f"{delta:+.2%}",
            ha="center",
            va="center",
            size=10.6,
            color=TEAL if delta < 0 else AMBER if delta > 0 else DIM,
            weight="bold",
        )


def proxy():
    choice = load("blocks/choice.json")
    rows = [r for r in read(OUT / "blocks/windows.csv") if int(r["samples"])]
    sensitivity = read(OUT / "blocks/sensitivity.csv")
    samples = Counter()
    for r in rows:
        samples[r["seed"]] += int(r["samples"])
    fixed = choice["fixed"]
    fig = sheet(
        "16   /   COUNTERFACTUAL OFFLINE PROXY",
        "Which producer lead does the wait-trained MLP choose?",
        f"Five fits use matched loads from six fixed-lead runs. Wait Δ compares retirement wait in the next interval with lead {fixed}.",
        "The proxy combines intervals from separate executions. Scheduling also changes across runs, so this cannot isolate the effect of one request.",
    )
    sections(
        fig,
        ("Earlier calibration windows", "Share of decisions at each lead, averaged across seeds."),
        ("Which inputs change the lead?", "Mask query inputs and keep the fitted weights fixed."),
    )
    lead_choices(fig, choice["actions"], rows)
    fig.text(
        LEFT,
        0.147,
        "Darker cells mean more selections. BFS Kron had no calibration anchors.",
        size=10.6,
        color=DIM,
    )
    lines = []
    for key, title in (
        ("all", "All inputs"),
        ("no_source", "Except B uses"),
        ("no_time", "Except timing"),
        ("producer", "Producer only"),
        ("consumer", "Consumer only"),
    ):
        group = [r for r in sensitivity if r["kept"] == key]
        changed = mean(int(r["changed"]) / samples[r["seed"]] for r in group)
        lead = mean(float(r["mean_lead"]) for r in group)
        delta = mean(float(r["ratio"]) for r in group) - 1
        numbers = [title, f"{changed:.1%}", f"{lead:.1f}", f"{delta:+.2%}"]
        lines.append((numbers, [(changed, COBALT)]))
    detail(fig, ["Inputs kept", "Changed", "Mean lead", "Wait Δ"], [0, 0.52, 0.78, 1], lines)
    fig.text(
        RIGHT, 0.147, "Bars show decisions that differ from the full model.", size=10.6, color=DIM
    )
    return fig


def arm_name(arm, row, position, fixed):
    if arm == "conventional":
        return "D32"
    if arm == "pooled_root":
        return f"Pooled root · lead {position['scaled']}"
    if arm == "pos_fixed":
        return f"Fixed · lead {fixed}"
    if arm.startswith("pos_"):
        rule = position["arms"][arm]
        mode = "reuse" if rule["reuse"] else "fresh"
        return f"Timely · {METHODS[rule['kind']]} · {mode}"
    if arm.startswith("wait_"):
        _, mode, spacing = arm.split("_")
        return f"Wait · {mode} · spacing {spacing[1:]}"
    mode = "Return" if arm.startswith("return_") else "Commit"
    return f"{mode} · fixed {row['scaled']} · s{row['spacing']}"


def row_label(ax, i, text, winner):
    if winner:
        ax.add_patch(plt.Rectangle((0, i + 0.09), 0.004, 0.82, fc=COBALT))
    ax.text(
        0.011,
        i + 0.5,
        text,
        va="center",
        size=10.9,
        weight="bold" if winner else "normal",
        color=COBALT if winner else INK,
    )


def overall(fig, names, selected, summary):
    columns = (
        (0.309, "IPC vs Fast", "ipc_vs_fast"),
        (0.418, "IPC vs D32", "ipc_vs_conventional"),
        (0.511, "SD (pp)", "ipc_vs_conventional_sd"),
        (0.617, "Accuracy", "accuracy"),
        (0.728, "Timeliness", "timeliness"),
        (0.844, "Gap coverage", "gap_coverage"),
        (0.987, "DRAM vs D32", "dram_vs_conventional"),
    )
    ax = fig.add_axes([LEFT, 0.438, END - LEFT, 0.258])
    ax.set(xlim=(0, 1), ylim=(len(names), 0))
    ax.axis("off")
    y = -0.10 * len(names)
    ax.text(0.011, y, "Later windows", va="center", weight="bold", color=DIM, size=11)
    for x, heading, _ in columns:
        ax.text(x, y, heading, ha="right", va="center", weight="bold", size=10.7, color=DIM)
    for i, (arm, title) in enumerate(names.items()):
        if i % 2:
            ax.add_patch(plt.Rectangle((0, i), 1, 1, fc=GRID, alpha=0.25))
        row_label(ax, i, title, arm == selected)
        for x, _, key in columns:
            value = float(summary[arm][key])
            color = INK
            if key.endswith("_sd"):
                text = "—" if arm == "conventional" else f"{value:.2f}"
            elif "_vs_" in key:
                text = f"{value:+.2f}%"
                if key.startswith("ipc_") and value:
                    color = TEAL if value > 0 else AMBER
            else:
                text = f"{value:.2f}%"
            ax.text(x, i + 0.5, text, ha="right", va="center", size=11, color=color)


def by_window(fig, names, selected, results):
    fig.text(LEFT, 0.386, "IPC change against D32 by workload", weight="bold", size=13)
    ws = windows()
    arms = [a for a in names if a != "conventional"]
    scale = max(1e-6, *(abs(results[a, w]) for a in arms for w in ws))
    ax = fig.add_axes([LEFT, 0.141, END - LEFT, 0.190])
    ax.set(xlim=(0, 1), ylim=(len(arms), 0))
    ax.axis("off")
    step = 0.77 / len(ws)
    for j, w in enumerate(ws):
        x = 0.23 + step * (j + 0.5)
        ax.text(
            x,
            -0.117 * len(arms),
            label(w),
            ha="center",
            va="center",
            weight="bold",
            color=DIM,
            size=10.5,
        )
    for i, a in enumerate(arms):
        row_label(ax, i, names[a], a == selected)
        for j, w in enumerate(ws):
            v = results[a, w]
            x = 0.23 + step * (j + 0.5)
            ax.add_patch(
                plt.Rectangle(
                    (x - 0.49 * step, i + 0.037),
                    0.98 * step,
                    0.926,
                    fc=TEAL if v >= 0 else AMBER,
                    alpha=0.055 + 0.34 * abs(v) / scale,
                )
            )
            ax.text(x, i + 0.5, f"{v:+.2f}%", ha="center", va="center", size=10.7)


def live():
    lock = load("adaptive.json")
    pos = load("position.json")
    fixed = load("fields/choice.json")["fixed"]
    summary = {r["arm"]: r for r in read(OUT / "adaptive_summary.csv") if r["scope"] == "all"}
    results = {
        (r["arm"], r["scope"]): float(r["ipc_vs_conventional"])
        for r in read(OUT / "adaptive_windows.csv")
    }
    arms = (
        "conventional",
        "pooled_root",
        "pos_fixed",
        pos["selected"],
        load("advance.json")["overall"],
        lock["selected"],
        lock["overall"],
    )
    names = {a: arm_name(a, summary[a], pos, fixed) for a in dict.fromkeys(arms)}
    fig = sheet(
        "17   /   LIVE GEM5 COMPARISON",
        "Do the early choices hold up in later execution?",
        "Blue marks the overall early winner. IPC and DRAM ratios use geometric means per seed. SD measures seed variation in IPC vs D32.",
        "Accuracy and timeliness cover supplemental requests. Gap coverage counts Fast gaps reached in time. DRAM uses bytes per thousand instructions.",
    )
    overall(fig, names, lock["overall"], summary)
    by_window(fig, names, lock["overall"], results)
    return fig


def adaptive(book=None):
    from route_charts import save

    save(proxy(), book, "adaptive_proxy")
    save(live(), book, "adaptive_ipc")


if __name__ == "__main__":
    adaptive()
