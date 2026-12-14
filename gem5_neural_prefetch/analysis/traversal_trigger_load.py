#!/usr/bin/env python3
"""Counterfactual decision bandwidth from measured M9 mean event rates.

Computes an average service demand, not inference latency, scheduling or IPC.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from traversal_opportunity import read, write

ARM = "m9_all_d64_h2_w4_b2"


def deployment(rows, arm=ARM):
    names = set()
    for row in rows:
        if row["arm"] != arm or not row["workload"].startswith("gap_"):
            continue
        name = row["workload"] + "__o" + row["offset"]
        if name in names or int(row["instructions"]) != 20000000:
            raise ValueError(name)
        names.add(name)
        scale = 1000 / float(row["cycles"])
        commit = int(row["loads"]) * scale
        typed = int(row["m9.filled"]) * scale
        other = int(row["m9.untyped_fills"]) * scale
        yield dict(window=name, arm=arm, cycles=float(row["cycles"]),
                   commits_per_kc=commit, typed_per_kc=typed, untyped_per_kc=other,
                   other_hwpf_taps_per_kc=typed + other,
                   dropped_all_starts_per_kc=int(row["m9.trigger_drops"]) * scale)
    if len(names) != 16:
        raise ValueError("incomplete GAP selection")


def scenarios(rows):
    # One engine. The fill tap below includes typed and untyped responses
    # processed by M9, after any earlier drops. No memory of future streams.
    for stride in (1, 4, 16, 0):
        for fill in (False, True):
            if not (stride or fill):
                continue
            rate = [(r["commits_per_kc"] / stride if stride else 0)
                    + (r["other_hwpf_taps_per_kc"] if fill else 0) for r in rows]
            for interval in (2, 4, 8, 10, 13, 14, 16, 17, 19, 20, 26, 32, 36, 64, 128, 260):
                demand = [v * interval / 1000 for v in rate]
                failed = [r["window"] for r, u in zip(rows, demand) if u > 1]
                yield dict(commit_stride=stride, fill_taps=int(fill), interval_cycles=interval,
                           windows=len(rows), min_decisions_per_kc=min(rate),
                           median_decisions_per_kc=median(rate), max_decisions_per_kc=max(rate),
                           median_load=median(demand), max_load=max(demand),
                           over_capacity=len(failed), over_capacity_windows="|".join(failed))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--arm", choices=(ARM, "m9_all_d32_h2_w4_b2"), default=ARM)
    args = parser.parse_args()
    folder = args.folder
    events = list(deployment(read(folder / "windows.csv"), args.arm))
    write(folder / "decision_rates.csv", events)
    write(folder / "decision_capacity.csv", list(scenarios(events)))
