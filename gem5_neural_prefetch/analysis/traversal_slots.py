#!/usr/bin/env python3
"""How many distinct targets can K ideal outputs per fill name in time?"""
import argparse
from collections import defaultdict, deque
import csv
import json
from pathlib import Path

import numpy as np

from traversal_frontier import DEFAULT, STUDY, dataset, direct, plans
from traversal_lifecycle import PHYSICAL, blocks
from traversal_score import write_csv
from np_streams import Capture, F_HWPF, F_INST, EV_FILL

SLOTS = (1, 2, 4, 8, 16)


def match(adjacency, k):
    """Maximum-cardinality matching. Demand capacity 1, trigger capacity k.

    Search for an augmenting path from each new target, reassigning earlier
    targets if necessary. Each step preserves maximum cardinality on the prefix.
    """
    if k < 1:
        raise ValueError("slot capacity must be positive")
    owners = defaultdict(list)
    size = 0
    for t, choices in adjacency.items():
        free = next((j for j in choices if len(owners[j]) < k), None)
        if free is not None:
            owners[free].append(t)
            size += 1
            continue
        if not choices:
            continue
        queue, previous, via = deque([t]), {}, {}
        while queue and free is None:
            u = queue.popleft()
            for j in adjacency[u]:
                if j in previous:
                    continue
                previous[j] = u
                if len(owners[j]) < k:
                    free = j
                    break
                for v in owners[j]:
                    via[v] = j
                    queue.append(v)
        if free is not None:
            size += 1
            while True:
                u = previous[free]
                owners[free].append(u)
                if u == t:
                    break
                free = via[u]
                owners[free].remove(u)
    return size


def sources(run, data):
    """Align S6/S8 exactly. Identify the BTU requestor via S7 physical fills."""
    cache = Capture(run / "capture").stream("cache").read()
    selected = (cache[:, 1] & (255 | F_INST)) == (2 | (EV_FILL << 4))
    fills = cache[selected, :3]
    del cache
    if not np.array_equal(fills[:, [0, 2]], data[:, :2]):
        raise ValueError("S6/S8 tick and physical line differ")
    hw = (fills[:, 1] & F_HWPF) != 0
    req = fills[:, 1] >> 16
    folder = run / "m5out"
    stats = json.loads((folder / "m9.json").read_text())
    btu = np.zeros(len(fills), dtype=bool)
    for block in blocks(folder, stats["s7_rows"]):
        rows = block[block[:, 1] == (16 | (5 << 8))]
        if not len(rows):
            continue
        tick, line = rows[:, 0], rows[:, 4] & ~PHYSICAL
        start = np.searchsorted(fills[:, 0], tick)
        stop = np.searchsorted(fills[:, 0], tick, side="right")
        if np.any(stop == start):
            raise ValueError("missing S7 fill in S6")
        for i in np.flatnonzero(stop - start > 1):
            hits = np.flatnonzero(fills[start[i]:stop[i], 2] == line[i])
            if len(hits) != 1:
                raise ValueError("ambiguous S7 fill in S6")
            start[i] += hits[0]
        if not np.array_equal(fills[start, 2], line) or not hw[start].all():
            raise ValueError("S7 BTU fill does not match S6")
        btu[start] = True
    if btu.sum() != stats["filled_btu"]:
        raise ValueError("S7 count differs from m9.json")
    if btu.any():
        unique = np.unique(req[btu])
        if len(unique) != 1:
            raise ValueError("multiple BTU requestors")
        btu = req == unique[0]
    return hw, btu


def capacity(fills, bank, target, earliest, when, split, period, ordinary, weight, hw, btu):
    # "ordinary" marks the targets already expressible through direct output.
    pairs = []

    def save(trigger, goal, slack):
        eligible = slack >= (128 + 16 + 12) * period
        if np.any(eligible):
            pairs.append(np.column_stack((trigger[eligible], goal[eligible])))

    lead = plans(fills, bank, target, earliest, when, split, on_match=save)
    unique = np.unique(np.concatenate(pairs), axis=0) if pairs else np.empty((0, 2), int)
    for name, mask in (("all", np.ones(len(fills), dtype=bool)),
                       ("other_hwpf", hw & ~btu), ("non_hwpf", ~hw), ("btu", btu)):
        edges = unique[mask[unique[:, 0]]]
        adj = defaultdict(list)
        for trigger, goal in edges.tolist():
            adj[goal].append(trigger)
        reached = np.zeros(len(when), dtype=bool)
        reached[edges[:, 1]] = True
        if name == "all" and not np.array_equal(reached, lead >= 156 * period):
            raise ValueError("edge list and ideal field reach differ")
        extra = reached & ~ordinary
        extra_graph = {u: v for u, v in adj.items() if not ordinary[u]}
        degree = np.unique(edges[:, 0], return_counts=True)[1]
        row = dict(source=name, fills=int(mask.sum()), useful_fills=len(degree),
                   multi_fills=int((degree > 1).sum()), edges=len(edges), targets=len(when),
                   direct=int(ordinary.sum()), field=int(reached.sum()), field_only=int(extra.sum()),
                   neither=int((~(ordinary | reached)).sum()), stall=float(weight.sum()),
                   field_only_stall=float(weight[extra].sum()))
        for k in SLOTS:
            row[f"k{k}"] = match(adj, k)
            row[f"extra_k{k}"] = match(extra_graph, k)
        for prefix, total in (("k", len(adj)), ("extra_k", len(extra_graph))):
            counts = [row[prefix + str(k)] for k in SLOTS] + [total]
            if counts != sorted(counts):
                raise ValueError("nonmonotone maximum matching")
        yield row


def analyze(runs, window):
    (lines, commit, target, earliest, when, weight, period, split,
     arrivals, begin, end, banks) = dataset(runs, window, DEFAULT, (4, 2))
    delta, page = direct(lines, commit, target, earliest, when, 1)
    ordinary = np.maximum(delta, page) >= 144 * period
    del commit, lines, delta, page
    hw, btu = sources(runs / f"{window}__{DEFAULT}", arrivals)
    rows = []
    for cut, bank in banks.items():
        meta = dict(window=window, arm=DEFAULT, prefix_fraction=1/cut, relations=len(bank),
                    service_cycles=128, extra_cycles=16, field_cycles=12)
        for row in capacity(arrivals[begin:end], bank, target, earliest, when, split, period,
                            ordinary, weight, hw[begin:end], btu[begin:end]):
            rows.append({**meta, **row})
    return rows


def check_frontier(rows, path):
    with path.open() as f:
        orig, = [r for r in csv.DictReader(f)
                 if (r["service_cycles"], r["extra_cycles"], r["commit_stride"]) == ("128", "16", "1")]
    first = rows[0]
    for key in ("window", "arm", "relations", "fills", "targets", "direct", "field",
                "field_only", "neither"):
        if str(first[key]) != orig[key]:
            raise ValueError((key, first[key], orig[key]))


def merge(directory, destination):
    from traversal_opportunity import read, write
    from statistics import fmean
    from itertools import product

    expected = {r["window"] for r in read(destination / "validation.csv")}
    if len(expected) != 20:
        raise ValueError("requires all 20 paired windows")
    groups = defaultdict(list)
    data = []
    for win in sorted(expected):
        rows = read(directory / (win + ".csv"))
        todo = set(product(("0.25", "0.5"), ("all", "other_hwpf", "non_hwpf", "btu")))
        for row in rows:
            if row["window"] != win or row["arm"] != DEFAULT:
                raise ValueError(win)
            p, source = row["prefix_fraction"], row["source"]
            todo.remove((p, source))
            suite = "gap" if win.startswith("gap_") else "micro"
            groups[suite, p, source].append(row)
            data.append(row)
        if todo:
            raise ValueError(todo)
        for p in ("0.25", "0.5"):
            by = {r["source"]: r for r in rows if r["prefix_fraction"] == p}
            for key in ("fills", "edges", "useful_fills", "multi_fills"):
                if sum(int(by[k][key]) for k in by if k != "all") != int(by["all"][key]):
                    raise ValueError((win, p, key))

    summary = []
    for (suite, p, source), group in sorted(groups.items()):
        fields = list(data[0])[list(data[0]).index("fills"):]
        row = dict(suite=suite, prefix_fraction=p, source=source, windows=len(group))
        for key in fields:
            cast = float if key.endswith("stall") else int
            row[key] = sum(cast(r[key]) for r in group)
        row["neither_pool"] = row["neither"] / row["targets"] if row["targets"] else None
        row["neither_mean"] = (fmean(int(r["neither"]) / int(r["targets"]) for r in group)
                               if all(int(r["targets"]) for r in group) else None)
        summary.append(row)
    write(destination / "slots.csv", data)
    write(destination / "slots_summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=STUDY / "raw/m9/pcid_v1/runs")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--window")
    mode.add_argument("--merge", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.merge:
        merge(args.merge, args.out)
        raise SystemExit()
    if args.out.exists() or Path(args.window).name != args.window:
        p.error("requires one window ID and a new output")
    results = analyze(args.runs, args.window)
    check_frontier(results, args.runs.parent / "frontier" / (args.window + ".csv"))
    write_csv(args.out, results)
