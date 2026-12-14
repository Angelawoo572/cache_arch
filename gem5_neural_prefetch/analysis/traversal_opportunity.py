#!/usr/bin/env python3
"""Summaries for the paired anchor only. Input from traversal_campaign.py export."""
import argparse
import csv
from pathlib import Path
from statistics import fmean
from collections import defaultdict
from itertools import product


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, field):
    return sum(int(r[field]) for r in rows)


def rate(a, b):
    return a / b if b else None


def context_tables(data):
    out = []
    for matched in (False, True):
        groups = defaultdict(list)
        for r in data:
            if r["window"].startswith("gap_") and (not matched or r["same_load_values"] == "True"):
                if not matched and "value" in r["context"]:
                    continue
                groups[r["context"]].append(r)
        for name, group in groups.items():
            windows = {r["window"] for r in group}
            if len(group) != len(windows) or windows != {r["window"] for r in groups["pc"]}:
                raise ValueError(name)
            counts = {k: aggregate(group, k) for k in (
                "test_events", "supported_test_events", "no_prediction", "test_short_lead",
                "targets", "reachable", "predicted", "hits", "distinct_load_hits",
                "test_residual_loads")}
            c = counts
            out.append(dict(set="value_hash_match" if matched else "all", context=name,
                            windows=len(windows), **counts,
                            address_ceiling=rate(c["reachable"], c["targets"]),
                            precision=rate(c["hits"], c["predicted"]),
                            recall=rate(c["hits"], c["targets"]),
                            reachable_recall=rate(c["hits"], c["reachable"]),
                            unique_recall=rate(c["distinct_load_hits"], c["test_residual_loads"]),
                            weighted_bits=sum(float(r["bits_per_event"])*int(r["test_events"])
                                              for r in group)/c["test_events"]))
    return out


def frontier_tables(data):
    points = defaultdict(list)
    unique = set()
    for r in data:
        point = tuple(int(r[k]) for k in ("commit_stride", "service_cycles", "extra_cycles"))
        key = (r["window"], point)
        if key in unique:
            raise ValueError("duplicate point")
        unique.add(key)
        parts = ("direct_only", "field_only", "both", "neither")
        if sum(int(r[k]) for k in parts) != int(r["targets"]):
            raise ValueError(key)
        if abs(sum(float(r[k+"_stall"]) for k in parts) - float(r["stall"])) > .001:
            raise ValueError(key)
        points["gap" if r["window"].startswith("gap_") else "micro", *point].append(r)
    out = []
    for (suite, stride, service, delay), rows in sorted(points.items()):
        n = aggregate(rows, "targets")
        item = dict(suite=suite, commit_stride=stride, service_cycles=service, extra_cycles=delay,
                    windows=len(rows), targets=n, commits=aggregate(rows, "commits"),
                    fills=aggregate(rows, "fills"), empty_relation_windows=sum(int(r["relations"]) == 0
                                                                              for r in rows))
        for col in ("relative", "directory", "direct", "field", *parts):
            item[col + "_total"] = aggregate(rows, col)
            item[col + "_pool"] = rate(item[col+"_total"], n)
            for k, total in ((col, "targets"), (col+"_stall", "stall")):
                valid = [float(r[k])/float(r[total]) for r in rows if float(r[total]) > 0]
                item[k+"_mean"] = fmean(valid) if len(valid) == len(rows) else None
        out.append(item)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paired", type=Path)
    p.add_argument("--frontier", type=Path, required=True)
    args = p.parse_args()
    dest = args.paired
    contexts = read(dest / "context.csv")
    wins = {r["window"] for r in contexts}
    if len(wins) != 20 or sum(k.startswith("gap_") for k in wins) != 16:
        raise ValueError("require all 20 windows")
    data = []
    for win in sorted(wins):
        rows = read(args.frontier / (win+".csv"))
        expected = set(product((1, 4, 16), (32, 128, 256), (0, 4, 16, 32, 64, 128, 256)))
        previous = {}
        for r in rows:
            a, b, c = (int(r[k]) for k in ("commit_stride", "service_cycles", "extra_cycles"))
            expected.remove((a, b, c))
            if r["window"] != win or r["arm"] != "m9_all_d64_h2_w4_b2":
                raise ValueError(win)
            for k in ("relative", "directory", "direct", "field"):
                if int(r[k]) > previous.get((a, b, k), int(r["targets"])):
                    raise ValueError("non-monotone reach")
                previous[a, b, k] = int(r[k])
        if expected:
            raise ValueError("incomplete axes")
        data.extend(rows)
    summary = frontier_tables(data)
    write(dest / "context_summary.csv", context_tables(contexts))
    write(dest / "frontier.csv", data)
    write(dest / "frontier_summary.csv", summary)


if __name__ == "__main__":
    main()
