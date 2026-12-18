"""Measure the effect of removing the local gate and spatial CNN from full ML.

Pair Fast+B with the full system at the same window and fit. Positive IPC
means removing A helped. Positive DRAM means more bytes per instruction.
"""

import csv
from math import isclose
from pathlib import Path
from statistics import geometric_mean, mean, stdev

ROOT = Path(__file__).resolve().parents[1] / "measurement/brain"
ARMS = ("root_broad", "b_only")
MACS = ("mac_indicator", "mac_a", "mac_b")


def summarize(db, seeds, suite, window, windows):
    out = dict(suite=suite, window=window, windows=len(windows), seeds=len(seeds))
    pairs = [
        [(db["b_only", s, w], db["root_broad", s, w]) for w in windows]
        for s in seeds
    ]
    out["removal_wins"] = sum(b["ipc"] > full["ipc"] for fit in pairs for b, full in fit)
    out["removal_ties"] = sum(b["ipc"] == full["ipc"] for fit in pairs for b, full in fit)
    for metric, field in (("ipc", "ipc"), ("dram", "dram_bytes_per_ki")):
        # Equal weight per window within a fit, then sample variation across fits.
        effects = [
            100 * (geometric_mean(b[field] / full[field] for b, full in fit) - 1)
            for fit in pairs
        ]
        out[f"removal_{metric}_pct"] = mean(effects)
        out[f"removal_{metric}_sd_pp"] = stdev(effects)

    for arm in ARMS:
        rows = [db[arm, s, w] for s in seeds for w in windows]

        def total(k):
            return sum(r[k] for r in rows)

        # Pool counters across all windows and fits. mac_wait counts cycles.
        loads, cycles = total("load_commits"), total("cycles")
        macs = sum(total(k) for k in MACS)
        out[f"{arm}_macs_per_load"] = macs / loads
        out[f"{arm}_macs_per_cycle"] = macs / cycles
        for k in MACS:
            out[f"{arm}_{k}_per_load"] = total(k) / loads
        out[f"{arm}_mac_drops_per_fit"] = total("mac_drops") / len(seeds)
    return out


def main():
    db, suites, seeds = {}, {}, set()
    with (ROOT / "transfer/windows_by_seed.csv").open() as f:
        for r in csv.DictReader(f):
            arm, s, w = r["arm"], r["seed"], r["window"]
            if arm not in ARMS:
                continue
            assert (arm, s, w) not in db
            seeds.add(s)
            suites[w] = r["suite"]
            fields = (*MACS, "mac_drops", "load_commits", "cycles", "ipc", "dram_bytes_per_ki")
            row = db[arm, s, w] = {k: float(r[k]) for k in fields}
            assert isclose(sum(row[k] for k in MACS) / row["load_commits"], float(r["macs_per_load"]))
    seeds = sorted(seeds, key=int)
    for w in suites:
        assert len({db[a, s, w]["load_commits"] for a in ARMS for s in seeds}) == 1

    groups = {
        "graph": [w for w in suites if suites[w] == "graph"],
        "non_graph": [w for w in suites if suites[w] != "graph"],
        "all": list(suites),
    }
    rows = [summarize(db, seeds, name, "all", ws) for name, ws in groups.items()]
    rows += [summarize(db, seeds, suite, w, [w]) for w, suite in suites.items()]
    dest = ROOT / "temporal/removing_spatial.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
