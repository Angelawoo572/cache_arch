"""Trace evidence for the spatial and relational hypotheses before live issue."""

import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "measurement"
OUT = ROOT / "brain"
FAST = "m9_fast_d64_h2_w4_b2"


def rows(file):
    with (ROOT / file).open() as f:
        yield from csv.DictReader(f)


def write(name, records):
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def kind(shift):
    if shift == "":
        return "unknown"
    if int(shift) < 0:
        return "bitmap"
    return {0: "base_value", 1: "scale2", 2: "scale4", 3: "scale8"}[int(shift)]


def later(r):
    return r["workload"].startswith("gap_") and r["offset"] != "0" and r["arm"] == FAST


def identity(r):
    return r["workload"] + "__o" + r["offset"]


def main():
    ref = {identity(r): r for r in rows("traversal/results/windows.csv") if later(r)}
    times = {
        r["window"]: r
        for r in rows("warnings/fast_timing.csv")
        if (r["min_step"], r["max_step"]) == ("1", "32")
    }
    taps = {
        r["window"]: r
        for r in rows("triggers/windows.csv")
        if r["profile"] == "reference" and r["tap"] == "all"
    }
    inputs = []
    for w in sorted(ref):
        t = taps[w]
        h = times[w]
        inputs.append(
            dict(
                window=w,
                ipc_fast=ref[w]["ipc"],
                **{
                    k: int(t[k])
                    for k in (
                        "gaps",
                        "a_only",
                        "both",
                        "b_only",
                        "mixed",
                        "neither",
                        "total_onset",
                        "hit_onset",
                    )
                },
                warnings=h["targets"],
                issued=h["issued"],
                short=h["short"],
                possible=h["possible"],
                median_lead=h["median_cycles"],
            )
        )
    assert len(inputs) == 8
    write("opportunities", inputs)
    sites = defaultdict(lambda: defaultdict(float))
    for r in rows("traversal/results/sites.csv"):
        if later(r):
            sites[identity(r)][kind(r["shift"])] += float(r["residual_stall"])
    parts = []
    for key, r in sorted(ref.items()):
        values = sites[key]
        total = float(r["residual_stall_cycles"])
        tail = total - sum(values.values())
        assert tail >= -0.1
        parts.append(
            dict(
                window=key,
                arm="Fast",
                stall=total,
                **{
                    k: values[k]
                    for k in ("scale2", "scale4", "scale8", "bitmap", "base_value", "unknown")
                },
                unlisted=max(0.0, tail),
            )
        )
    write("mechanisms", parts)
    summary = []
    for scope in ("all", "no_pr"):
        use = [r for r in parts if scope == "all" or not r["window"].startswith("gap_pr_")]
        totals = {k: math.fsum(r[k] for r in use) for k in list(parts[0])[2:]}
        totals["scale4_8_pct"] = 100 * (totals["scale4"] + totals["scale8"]) / totals["stall"]
        summary.append(dict(arm="Fast", scope=scope, **totals))
    write("mechanism_summary", summary)


if __name__ == "__main__":
    main()
