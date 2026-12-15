"""Check independent timing and summarize the three early screens."""

import json
from math import isclose
from statistics import geometric_mean as geo

from address_charts import COBALT, DIM, INK, TEAL, sheet
from brain_charts import frame, save
from brain_results import ROOT, group, number, rows, write


def aggregate():
    reference = {
        r["workload"] + "__o0": r
        for r in rows("../traversal/results/windows.csv")
        if r["workload"].startswith("gap_")
        and r["offset"] == "0"
        and r["arm"] == "m9_fast_d64_h2_w4_b2"
    }
    result = []
    chosen = json.loads((ROOT / "lock.json").read_text())
    for phase, file in [("screen", "candidates"), ("steady", "warm_rank"), ("tune", "finalists")]:
        scores = rows(file + ".csv")
        data = rows(phase + ".csv")
        match = group(data, "arm")
        fast = reference if phase == "tune" else {r["window"]: r for r in match["fast",]}
        assert len(fast) == 8
        for place, s in enumerate(scores):
            batch = match[s["arm"],]
            assert len(batch) == 8 and {r["window"] for r in batch} == set(fast)
            assert all(r["seed"] == str(chosen["screen_seed"]) for r in batch)
            assert isclose(float(s["ipc"]), geo(float(r["ipc"]) for r in batch))

            def total(key, grp=batch):
                return sum(number(x, "learned_" + key) for x in grp)

            decisions = sum(total(k) for k in ("neither", "a_only", "b_only", "both"))
            result.append(
                {
                    "phase": phase,
                    "rank": place + 1,
                    "arm": s["arm"],
                    "ipc": float(s["ipc"]),
                    "ipc_vs_fast": 100
                    * (float(s["ipc"]) / geo(float(r["ipc"]) for r in fast.values()) - 1),
                    "dram_ki": s["bytes_ki"],
                    "windows_with_edges": sum(number(r, "learned_edges") > 0 for r in batch),
                    "direct": total("direct_plans"),
                    "scaled": total("scaled_plans"),
                    "bitmap": total("bitmap_plans"),
                    "queried": total("evaluated"),
                    "reused": total("reused"),
                    "a_sent": total("local_sent"),
                    "roots": total("roots_sent"),
                    "children": total("children_sent"),
                    "macs": total("macs"),
                    "dropped": total("indicator_drops") + total("decision_drops"),
                    "both": total("both"),
                    "access": total("loads"),
                    "decision_delay": total("decision_cycles") / max(decisions, 1),
                    "mac_per_load": total("macs") / max(1, total("loads")),
                }
            )
    assert next(r["arm"] for r in result if r["phase"] == "tune") == chosen["arm"]
    write(ROOT / "selection.csv", result)
    return [r for r in result if r["phase"] == "tune"]


def plot(data):
    names = {
        "d1_256": "One link, adaptive 256",
        "d2_256": "Two links, adaptive 256",
        "d2_1024": "Adaptive 1,024",
        "d2_0": "Fresh every time",
        "fixed1024": "Fixed 1,024",
        "spacing8": "Adaptive 256, space 8",
    }
    f = sheet(
        "EARLY WINDOWS    /    MODEL SELECTION",
        "How often should the gate recompute?",
        "Six configurations on the eight complete early windows. The IPC winner in teal is frozen before the held runs.",
        "Each case measures 20M instructions after 5M warm-up. IPC uses a geometric mean. Compute is pooled across committed loads. All but one use two links.",
    )
    desc = [names.get(r["arm"], r["arm"]) for r in data]
    for j, (x, w, title, k, unit) in enumerate(
        [
            (0.215, 0.213, "IPC vs. Fast", "ipc_vs_fast", "Gain (%)"),
            (0.48, 0.192, "DRAM intensity", "dram_ki", "Bytes per 1,000 instructions"),
            (0.722, 0.213, "Compute per load", "mac_per_load", "Integer MACs"),
        ]
    ):
        a = frame(f, x, w, desc if j == 0 else [""] * len(data), title, unit)
        v = [float(r[k]) for r in data]
        a.barh(range(len(v)), v, color=[TEAL] + [COBALT] * (len(v) - 1), height=0.55)
        a.axvline(0, color=DIM, lw=0.9)
        for i, y in enumerate(v):
            txt = f"{y:,.0f}" if j == 1 else f"{y:.2f}"
            a.annotate(
                txt,
                (y, i),
                xytext=(4 if y >= 0 else -4, 0),
                textcoords="offset points",
                va="center",
                ha="left" if y >= 0 else "right",
                weight="bold",
                size=11,
                color=INK,
            )
        a.margins(x=0.31)
    save(f, "selection")


if __name__ == "__main__":
    plot(aggregate())
