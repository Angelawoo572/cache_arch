"""Show all B permission and scheduling controls on the same fixed parent."""

import csv
from math import isclose
from pathlib import Path
from statistics import geometric_mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from admission_report import label, load

OUT = Path(__file__).resolve().parents[1] / "measurement/brain/schedule"
ARMS = {
    "grant": "Open B cutoff",
    "full": "Pressure MLP",
    "blind": "Masked MLP",
    "earlier": "64 strides",
    "spacing": "Launch every cycle",
    "urgency": "Shorter separation first",
    "exposure": "Longer wait first",
}


def records():
    data = {}
    for stage in ("pairs", "context", "timing"):
        rows = load(OUT / (stage + "_runs.csv"))
        audit = load(OUT / (stage + "_audit.csv"))
        for r, c in zip(rows, audit, strict=True):
            assert all(r[k] == c[k] for k in ("window", "arm", "seed")) and r["run"].endswith(
                c["manifest"][:16]
            )
            key = r["arm"], r["window"]
            assert key not in data
            data[key] = {**r, **c}
    windows = sorted({w for a, w in data})
    assert len(windows) == 8 and len(data) == len(windows) * (1 + len(ARMS))
    assert len({r["seed"] for r in data.values()}) == 1
    result = []

    def total(rows, k):
        return sum(float(r.get(k) or 0) for r in rows)

    def change(rows, controls, k):
        return 100 * (
            geometric_mean(float(a[k]) / float(b[k]) for a, b in zip(rows, controls, strict=True))
            - 1
        )

    for w in ["all", *windows]:
        subset = windows if w == "all" else [w]
        for a in ARMS:
            runs = [data[a, k] for k in subset]
            parent = [data["parent", k] for k in subset]
            base = [data["blind", k] for k in subset]
            x = {
                "window": w,
                "arm": a,
                "ipc_pct": change(runs, parent, "ipc"),
                "dram_pct": change(runs, parent, "dram_bytes_per_ki"),
                "ipc_vs_blind": change(runs, base, "ipc") if a == "full" else "",
            }
            for k in (
                "cycles",
                "rob_pending",
                "issue_full",
                "link_wait_cycles",
                "xlat_rejected",
                "net",
                "learned_roots_sent",
                "learned_children_sent",
            ):
                x[k] = total(runs, k)
                x[k + "_change"] = x[k] - total(parent, k)
            for k in (
                "pressure_open",
                "pressure_ready",
                "pressure_macs",
                "sched_relax_commit",
                "sched_relax_return",
                "sched_pair",
                "sched_reversed",
            ):
                x[k] = total(runs, "learned_" + k)
            result.append(x)
    suites = {r["arm"]: r for r in result if r["window"] == "all"}
    for stage in ("pairs", "context", "timing"):
        for r in load(OUT / (stage + "_rank.csv")):
            if r["arm"] == "parent":
                continue
            for k in ("ipc", "dram"):
                assert isclose(suites[r["arm"]][k + "_pct"], float(r[k]), abs_tol=1e-6)
    with (OUT / "diagnostics.csv").open("w") as f:
        doc = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
        doc.writeheader()
        doc.writerows(result)
    return {(r["arm"], r["window"]): r for r in result}


def plot(db):
    ink, gray = "#183350", "#48657a"
    fig, ax = plt.subplots(figsize=(13.8, 6.55))
    fig.subplots_adjust(left=0.193, right=0.96, top=0.692, bottom=0.16)
    ws = sorted({w for a, w in db if w != "all"}) + ["all"]
    ax.set_xlim(0, len(ws))
    ax.set_ylim(len(ARMS), 0)
    ax.axis("off")
    fig.text(
        0.038,
        0.912,
        "How does B respond to a change in timing or permission?",
        fontsize=19,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.038,
        0.84,
        "IPC change against the original neural cutoff in early gem5 windows    /    One change per row, fit 811",
        fontsize=12.5,
        color=gray,
    )
    for j, w in enumerate(ws):
        ax.text(
            j + 0.5,
            -0.45,
            label(w).replace(" ", "\n"),
            color=ink,
            ha="center",
            va="center",
            size=10.2,
            weight="bold",
        )
    for i, a in enumerate(ARMS):
        ax.text(-0.1, i + 0.5, ARMS[a], ha="right", va="center", color=ink, size=11)
        for j, w in enumerate(ws):
            v = db[a, w]["ipc_pct"]
            color = "#006f65" if v >= 0 else "#b14913"
            ax.add_patch(
                plt.Rectangle(
                    (j + 0.012, i + 0.025),
                    0.976,
                    0.95,
                    color=color,
                    alpha=0.055 + 0.21 * min(1, (abs(v) / 5) ** 0.5),
                    ec="none",
                )
            )
            s = f"{v:+.2f}%" if abs(v) >= 0.005 else "0.00%"
            ax.text(
                j + 0.5,
                i + 0.5,
                s,
                color=color if abs(v) >= 0.005 else gray,
                ha="center",
                va="center",
                weight="bold" if j == len(ws) - 1 else "normal",
                size=10.4,
            )
    fig.text(
        0.038,
        0.069,
        "The first three rows change root permission. The last four change scheduling. The pressure model trained on portions of these windows.",
        fontsize=10.3,
        color=gray,
    )
    fig.text(
        0.038,
        0.031,
        "The final column is the geometric mean of IPC ratios. Color intensity saturates at five percent.",
        fontsize=10.3,
        color=gray,
    )
    fig.savefig(OUT / "diagnostics.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot(records())
