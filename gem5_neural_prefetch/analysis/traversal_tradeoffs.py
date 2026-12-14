#!/usr/bin/env python3
"""Matched contrasts and post-hoc tuning ceilings for a complete M9 sweep.

All choice sets are fixed here. Never supply these offline winners to gem5.
"""
import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import fmean, geometric_mean as gm

from traversal_rollup import OLD, arm_name as arm, design, require, write_csv

LEVELS = dict(distance=(8, 64), depth=(1, 3), width=(1, 8), budget=(1, 4))
ANCHOR = arm()


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def comparison(pairs):
    """Compare identical work. No subtraction of gains based on different controls."""
    require(pairs, "empty comparison")
    for x, y in pairs:
        for field in ("window", "instructions", "original_misses"):
            require(x[field] == y[field], (field, x["window"], y["window"]))
    def ratio(k):
        return gm(float(x[k])/float(y[k]) for x, y in pairs)
    def delta(k):
        return fmean(float(x[k])-float(y[k]) for x, y in pairs)
    return dict(pairs=len(pairs), wins=sum(float(x["ipc"]) > float(y["ipc"]) for x, y in pairs),
                ipc_ratio=ratio("ipc"), dram_ratio=ratio("dram_bytes"),
                reads_ratio=ratio("dram_read_bursts"), timely_share_delta=delta("timely_share"),
                late_share_delta=delta("late_share"), residual_stall_delta=delta("residual_stall_share"),
                timely_delta=sum(int(x["timely"])-int(y["timely"]) for x, y in pairs),
                l2_mshr_blocked_per_ki_delta=delta("l2_mshr_blocked_cycles_per_ki"),
                controller_read_queue_delta=delta("controller_avg_read_queue"),
                dtb_read_misses_per_ki_delta=delta("dtb_rdMisses_per_ki"))


def index(rows):
    # Historical executions repeat under five budgets. Use the uncapped comparison.
    out = {}
    for row in rows:
        a = row["arm"]
        b = design(a)[-1]
        if a in OLD and int(row["reference_budget"]):
            continue
        require(row["reference"] == arm("fast", b=b), (a, row["reference"]))
        variants = out.setdefault(row["window"], {})
        require(a not in variants, (row["window"], a))
        variants[a] = row
    return out


def contrasts(data):
    """Only predeclared pairs. 16 corners, not the full Cartesian product."""
    def sample(label, x, y):
        return dict(comparison=label, numerator=x, denominator=y,
                    **comparison([(d[x], d[y]) for d in data.values()]))
    for a in sorted(next(iter(data.values()))):
        if a not in OLD:
            yield sample("against_historical_fast", a, "fast")
        start, d, h, w, b = design(a)
        if start == "all" and w == 4:
            yield sample("same_distance_one_link", a, arm("step", d, 1, 4, b))
    for b in (1, 2, 4, 8, 0):
        for start, h in (("fast", 2), ("step", 1), ("all", 2)):
            yield sample("budget_against_B2", arm(start, h=h, b=b), arm(start, h=h))
    for start in ("step", "fill", "line", "return", "plus"):
        yield sample("against_anchor", arm(start), ANCHOR)
    yield sample("second_link_step", arm("step"), arm("step", h=1))
    for name in LEVELS:
        for condition in [None] + [k for k in LEVELS if k != name]:
            for level in LEVELS[condition] if condition else (None,):
                pairs = []
                for corner in product(*LEVELS.values()):
                    x = dict(zip(LEVELS, corner))
                    if x[name] != LEVELS[name][1] or (condition and x[condition] != level):
                        continue
                    y = {**x, name: LEVELS[name][0]}
                    high, low = arm("all", *x.values()), arm("all", *y.values())
                    pairs.extend((d[high], d[low]) for d in data.values())
                yield dict(comparison="corners_" + name,
                           numerator=LEVELS[name][1], denominator=LEVELS[name][0],
                           condition=condition, level=level, **comparison(pairs))


def tuning(data):
    """Estimate room for window-level configuration choice, without any ML."""
    pool = sorted(a for a in next(iter(data.values()))
                  if a.startswith("m9_") and design(a)[-1] == 2)
    def select(group):
        return max(pool, key=lambda a: gm(float(data[w][a]["ipc"]) for w in group))
    best_fixed = select(data)
    for w, d in sorted(data.items()):
        name = d[ANCHOR]["workload"]
        kernel = name.split("_")[1]
        outside = [other for other in data if other.split("_")[1] != kernel]
        choices = dict(fixed_in_sample=best_fixed, exclude_kernel=select(outside),
                       window_oracle=select([w]))
        if int(d[ANCHOR]["offset"]) > 0:
            choices["first_window"] = select([name + "__o0"])
        for policy, winner in choices.items():
            yield dict(window=w, selector=policy, choices=len(pool), arm=winner,
                       **comparison([(d[winner], d[ANCHOR])]))


def run(root):
    rows = read(root / "report/per_window.csv")
    ledger = read(root / "validation.csv")
    require(len(ledger) == len({r["group"] for r in ledger}) == 140, "incomplete ledger")
    checks = [sum(int(r[k]) for r in ledger)
              for k in ("V1", "V2", "V4", "V5", "V4 and V5 S7 and S10")]
    require(checks == [140, 40, 1160, 1160, 1160], checks)
    results, drift = [], []
    for suite, n in (("gap", 16), ("micro", 4)):
        part = [r for r in rows if r["cohort"] == suite]
        data = index(part)
        require(len(data) == n, suite)
        prior = set(OLD if suite == "gap" else OLD[:3])
        arms = set(next(iter(data.values())))
        require(prior <= arms and len(arms - prior) == 56, arms)
        require(len(part) == n * (56 + 5 * len(prior)), "missing or repeated controls")
        for w, d in sorted(data.items()):
            require(set(d) == arms, w)
            x, y = d[arm("fast", b=0)], d["fast"]
            deltas = {k + "_delta": float(x[k]) - float(y[k])
                      for k in ("cycles", "late", "miss", "dram_bytes", "dram_read_bursts")}
            drift.append(dict(cohort=suite, window=w, **deltas, **comparison([(x, y)])))
        results.extend(dict(cohort=suite, **r) for r in contrasts(data))
        if suite == "gap":
            choices = list(tuning(data))
    out = root / "comparisons"
    out.mkdir(exist_ok=False)
    write_csv(out / "contrasts.csv", results)
    write_csv(out / "uncapped.csv", drift)
    write_csv(out / "tuning.csv", choices)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("folder", type=Path)
    run(arg.parse_args().folder)
