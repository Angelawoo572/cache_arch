"""Compare the frozen controller with one policy change at a time."""

import argparse
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ARMS = {
    "fast": "Stride + SPP",
    "conventional": "D32",
    "fixed": "Neural Indicator + A + B",
    "open_local": "Open A gate",
    "open_root": "Open B gate",
    "open": "Open both gates",
    "counts": "A by bin mass",
    "rank_swap": "B by geometry, learned veto",
    "geometric": "B by geometry, no veto",
    "rules": "All rule outputs, charged",
    "root_broad": "Broader B cutoff",
    "attention2": "A with two temporal heads",
    "b_only": "Remove A and local MLP",
}
CONTRASTS = [
    ("fixed", k)
    for k in (
        "rules",
        "counts",
        "rank_swap",
        "geometric",
        "open",
        "open_local",
        "open_root",
        "b_only",
    )
] + [
    ("open", "rules"),
    ("root_broad", "rules"),
    ("attention2", "counts"),
    ("attention2", "fixed"),
    ("root_broad", "fixed"),
]
METRICS = {
    "ipc_vs_d32": "ipc_pct",
    "dram_vs_d32": "dram_pct",
    "acc": "accuracy_pp",
    "coverage": "coverage_pp",
    "timeliness": "timeliness_pp",
    "net": "net_loads",
    "elapsed": "cpu_cycles",
    "pending": "pending_cycles",
}


def compare(a, b):
    d = {}
    for k, field in METRICS.items():
        x, y = float(a[k]), float(b[k])
        d[field] = 100 * (x - y) / (100 + y) if k.endswith("_vs_d32") else x - y
    return d


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, records):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def tables(root, suffix):
    summary = load(root / ("comparison" + suffix + ".csv"))
    detail = load(root / ("comparison_by_seed" + suffix + ".csv"))
    idx = {(r["arm"], r["scope"], r["seed"]): r for r in detail}
    assert len(idx) == len(detail)
    seeds = sorted({s for a, w, s in idx if a == "fixed"}, key=int)
    windows = sorted({w for a, w, s in idx if a == "fixed" and w != "all"})
    assert len(windows) == 8 and len(seeds) == 5
    outputs = []
    rows = []
    per_fit = []
    keep = [
        "ipc_vs_d32",
        "ipc_vs_fast",
        "dram_vs_d32",
        "acc",
        "coverage",
        "timeliness",
        "slow_acc",
        "slow_timeliness",
        "gained",
        "lost",
        "net",
        "elapsed",
        "pending",
        "issues",
        "slow_issues",
        "macs_per_load",
        "issue_full",
        "translation_misses",
        "translation_rejects",
        "l2_mshr_blocked_per_ki",
        "read_queue",
    ]
    for arm, name in ARMS.items():
        for scope in ["all", *windows]:
            (r,) = [v for v in summary if v["arm"] == arm and v["scope"] == scope]
            values = [
                idx[arm, scope, seed]
                for seed in (["0"] if arm in ("fast", "conventional") else seeds)
            ]
            result = dict(
                arm=arm, description=name, scope=scope, runs=int(r["runs"]), bytes=int(r["bytes"])
            )
            for metric in keep:
                sample = [float(v[metric]) for v in values if v[metric]]
                if not sample:
                    assert not r[metric]
                    result[metric] = result[metric + "_sd"] = ""
                    continue
                assert isclose(mean(sample), float(r[metric]), abs_tol=1e-8)
                result[metric] = mean(sample)
                result[metric + "_sd"] = stdev(sample) if len(sample) > 1 else ""
            if arm == "rules":
                assert len({v["elapsed"] for v in values}) == 1
            outputs.append(result)
    for first, second in CONTRASTS:
        for scope in ["all", *windows]:
            totals = defaultdict(list)
            for s in seeds:
                v = compare(idx[first, scope, s], idx[second, scope, s])
                per_fit.append(dict(first=first, second=second, scope=scope, seed=s, **v))
                for k, value in v.items():
                    totals[k].append(value)
            z = dict(
                first=first,
                second=second,
                scope=scope,
                ipc_wins=sum(x > 0 for x in totals["ipc_pct"]),
            )
            for k, values in totals.items():
                z[k] = mean(values)
                z[k + "_sd"] = stdev(values)
            rows.append(z)
    return outputs, rows, per_fit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("measurement/brain/producer"))
    cli.add_argument("--suffix", default="")
    cli.add_argument("--output", type=Path, default=Path("measurement/brain/groups"))
    args = cli.parse_args()
    scores, paired, detail = tables(args.source, args.suffix)
    write(args.output / "fixed_system.csv", scores)
    write(args.output / "neural_vs_rules.csv", paired)
    write(args.output / "neural_vs_rules_by_seed.csv", detail)
    print(len(scores), len(paired), len(detail))


if __name__ == "__main__":
    main()
