"""Audit jump depths on the recorded Fast executions.

The reference directory runs its original eight-cycle retention update.
Compact writes publish at the bank's normal time. A singleton lookup
takes three cycles, and a multi-match reserves the exported integer
network for its modeled latency plus a four-cycle lookup. The "timely"
column uses the optimistic 16-hop label model in compact_examples.cc with
that launch latency. No shared-resource contention or changed CPU schedule
is inferred here. Use matched gem5 executions for performance conclusions.

Build on the study host with
    g++ -O3 -std=c++17 -Wall -Wextra analysis/compact_depth.cc -o raw/brain/compact/depth
    python -B analysis/compact_depth.py --jobs 4
"""
import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from statistics import mean, stdev

from compact_live import (METHODS, OUT, PRIOR, RAW, ROOT, SEEDS, TREES, online,
                          selected, variants)

KEYS = ("kind", "bits", "banks", "precision")
STAT = ("depth_sum", "ge21", "hits", "timely")


def read_output(args, request=""):
    out = subprocess.check_output(args, input=request, text=True)
    return [{k: (v if k == "kind" else int(v)) for k, v in r.items()}
            for r in csv.DictReader(out.splitlines())]


def plan():
    shapes = {(b, k, p) for m, b, k, p in variants().values() if m in METHODS}
    chosen = selected() if (OUT / "screen.csv").exists() else None
    if chosen:
        b, k, _ = chosen[1]
        shapes.update((a, k, p) for a in (b-1,b) for p in range(5))
    items = []
    for s in SEEDS:
        items.append(f"legacy {s} {PRIOR / 'models' / str(s) / 'b1024.txt'}")
        for kind in METHODS:
            items.append(f"{kind} {s} {OUT / 'models' / str(s) / (kind + '.txt')}")
    items.append("shapes")
    items.extend(f"{b} {k} {p}" for b, k, p in sorted(shapes))
    return shapes, chosen, "\n".join(items) + "\n"


def geometry(r):
    return r["bits"], r["banks"], r["precision"]


def metrics(r):
    def rate(a, b):
        return r[a] / r[b] if r[b] else ""

    return dict(misses=r["queries"] - r["hits"],
                hit_fraction=rate("hits", "queries"),
                on_path_fraction=rate("valid", "hits"),
                mean_depth=rate("depth_sum", "hits"),
                skipped_per_query=rate("depth_sum", "queries"),
                deep_fraction=rate("ge21", "queries"),
                deepest_per_hit=rate("deepest_sum", "hits"),
                multi_fraction=rate("multi", "hits"),
                different_history_fraction=rate("different_history", "multi"),
                deepest_fraction=rate("multi_deepest", "multi"),
                latest_fraction=rate("multi_latest", "multi"),
                wrapped_fraction=rate("wrapped_candidates", "candidates"),
                misordered_fraction=rate("first_not_latest", "multi"),
                rank_cycles_per_multi=rate("rank_cycles", "multi"),
                launch_cycles_per_hit=rate("launch_cycles", "hits"))


def case(name, shapes, chosen, request):
    rows = read_output([RAW / "depth", ROOT / f"raw/brain/compare/{name}.bin",
                        ROOT / f"raw/brain/temporal/{name}/trace.bin"], request)
    expected = {(m, s, g) for m, s, g in product(METHODS, SEEDS, shapes)}
    expected.update(("legacy", s, (0, 0, 0)) for s in SEEDS)
    assert len(rows) == len(expected)
    assert {(r["kind"], r["seed"], geometry(r)) for r in rows} == expected
    assert len({r["queries"] for r in rows}) == 1
    output = []
    for r in rows:
        g = geometry(r)
        b, k, p = g
        assert r["hits"] == r["aligned"] <= r["eligible"] <= r["queries"]
        assert r["valid"] == sum(r[f"depth_{i}"] for i in range(32))
        assert r["ge21"] == sum(r[f"depth_{i}"] for i in range(21, 32))
        assert r["verified"] <= r["candidates"]
        assert r["different_from_mlp"] == sum(r[f+"_credit"] for f in ("equal","better","worse"))
        assert r["different_from_mlp"] <= r["multi"]
        if r["kind"]=="mlp":
            assert not r["different_from_mlp"]
        row = dict(group=name, **r,
                   layout=int(bool(chosen) and chosen[1] == g),
                   chosen=int(chosen == (r["kind"], g)),
                   table_bytes=8 * ((1 << k) - 1) * (1 << b) if k else 32768,
                   **metrics(r))
        output.append(row)
    for g in shapes:
        for key in ("hits", "multi", "different_history", "writes", "wrapped_candidates",
                    "verified", "candidates", "first_not_latest", "deepest_sum"):
            assert len({r[key] for r in rows if geometry(r) == g}) == 1
    print(name, len(rows), "replays checked", flush=True)
    return output


def aggregate(data):
    # Pool counts across the named inputs, then average per seed. The
    # denominator of skipped_per_query includes misses and cold queries.
    start, stop = list(data[0]).index("queries"), list(data[0]).index("depth_31")
    counts = list(data[0])[start:stop+1]
    kinds = sorted({tuple(r[k] for k in KEYS) for r in data})
    for name, names in [*((n, [n]) for n in TREES), ("held_out", TREES[1:]), ("all", TREES)]:
        for kind in kinds:
            group = [r for r in data if r["group"] in names and tuple(r[k] for k in KEYS) == kind]
            assert len(group) == len(SEEDS) * len(names)
            row = dict(group=name, **dict(zip(KEYS, kind)))
            for field in ("layout", "chosen", "table_bytes"):
                row[field] = group[0][field]
            totals = {key: [sum(r[key] for r in group if r["seed"] == s) for s in SEEDS]
                      for key in counts}
            for key in counts:
                row[key] = max(r[key] for r in group) if key == "max_depth" else mean(totals[key])
            row.update(metrics(row))
            for key in STAT:
                row[key + "_sd"] = stdev(totals[key])
            row["skipped_per_query_sd"] = stdev(t / n for t, n in zip(totals["depth_sum"],
                                                                       totals["queries"]))
            if name == "held_out" and (row["layout"] or kind[0] == "legacy"):
                print(name, kind, row["mean_depth"], row["skipped_per_query"], row["ge21"])
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    tests = read_output([RAW / "depth", "check"])
    assert len(tests) == 75 and all(t["violations"] == 0 for t in tests)
    online.write(OUT / "boundary.csv", tests)
    shapes, chosen, request = plan()
    with ThreadPoolExecutor(args.jobs) as pool:
        data = [r for batch in pool.map(lambda n: case(n, shapes, chosen, request), TREES)
                for r in batch]
    online.write(OUT / "depth_live.csv", data)
    online.write(OUT / "depth.csv", list(aggregate(data)))
