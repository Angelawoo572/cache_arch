#!/usr/bin/env python3
"""Derive the compact English report tables from the complete M9 export."""
import argparse
from pathlib import Path
from statistics import geometric_mean as gm

from traversal_opportunity import read, write
from traversal_rollup import arm_name, require

D32 = arm_name(d=32)
D64 = arm_name()


def summarize(root):
    data = read(root / "report/per_window.csv")
    windows = sorted({r["window"] for r in data if r["cohort"] == "gap"})
    require(len(windows) == 16, windows)
    index = {(r["window"], r["arm"]): r for r in data
             if r["arm"].startswith("m9_") or r["reference_budget"] == "0"}

    def compare(selected, reference):
        pairs = [(index[w, a], index[w, reference]) for w, a in selected.items()]
        for x, y in pairs:
            require(x["instructions"] == y["instructions"], x["window"])
        return dict(windows=len(pairs), reference=reference,
                    wins=sum(float(x["ipc"]) > float(y["ipc"]) for x, y in pairs),
                    ipc_ratio=gm(float(x["ipc"])/float(y["ipc"]) for x, y in pairs),
                    dram_ratio=gm(float(x["dram_bytes"])/float(y["dram_bytes"]) for x, y in pairs))

    out = root / "comparisons"
    fixed = dict.fromkeys(windows, D32)
    rivals = ("nopf", "stride", "fast", "bop", "ampm", arm_name("fast"),
              arm_name("step", d=32, h=1), D64)
    comparisons = [dict(policy=D32, **compare(fixed, a)) for a in rivals]
    choices = read(out / "tuning.csv")
    for policy in sorted({r["selector"] for r in choices}):
        selected = {r["window"]: r["arm"] for r in choices if r["selector"] == policy}
        require(len(selected) == (8 if policy == "first_window" else 16), policy)
        for ref in (arm_name("fast"), D32, D64):
            comparisons.append(dict(policy=policy, **compare(selected, ref)))

    detail = read(root / "persistence.csv")
    groups = []
    for d in (32, 64):
        base = [r for r in detail if r["window"] in windows and int(r["distance"]) == d
                and r["subset"] == "all"]
        for kernel in ("ALL", "bc", "bfs", "cc", "pr", "sssp"):
            rows = [r for r in base if kernel == "ALL" or r["window"].split("_")[1] == kernel]
            total = sum(float(r["residual_stall"]) for r in rows)
            item = dict(kernel=kernel, distance=d, windows=len(rows),
                        residual=sum(int(r["residual"]) for r in rows), residual_stall=total)
            for k in ("ever_timely", "always_residual", "other_no_timely", "all_eight_miss"):
                item[k] = sum(int(r[k]) for r in rows)
                item[k + "_stall_fraction"] = sum(float(r[k + "_stall"]) for r in rows)/total
            require(item["ever_timely"] + item["always_residual"] + item["other_no_timely"]
                    == item["residual"], kernel)
            groups.append(item)
    write(out / "reference_summary.csv", comparisons)
    write(out / "residual_by_kernel.csv", groups)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    summarize(cli.parse_args().report)
