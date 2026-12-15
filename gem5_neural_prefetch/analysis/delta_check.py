"""Pair online transforms at identical admissions and change only one factor at a time."""

import csv
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, stdev

from delta_check_streams import DEST, dump
from plan_io import FROZEN, LATER, OUT, RAW, ROOT, SEEDS, WINDOWS, compile_source, read

KEY = "window seed fit "
MEASURES = [
    "events",
    "exact",
    "gap",
    "line",
    "root",
    "transforms",
    "lines_changed",
    "roots_read",
    "roots_changed",
    "delay",
]
COST = ["mac_cycles", "macs", "query_drops", "key_drops", "updates_dropped"]
COLUMNS = {
    "pair": (KEY + "producer consumer shared variant").split() + MEASURES,
    "root_pair": (KEY + "producer consumer shared mask count").split(),
    "mask": (KEY + "target shared mask count").split(),
    "cost": (KEY + "schedule").split() + COST,
}
NAMES = ["attention", "free_delta", "delayed_vote", "delta"]
COMPARISONS = [(0, 3), (0, 1), (2, 3), (0, 2), (1, 3)]


def run(w):
    cfg = WINDOWS[w]
    settings = json.loads((OUT / "b/policy.json").read_text())
    command = json.loads((ROOT / "sim/workloads.json").read_text())[w.split("__")[0]][
        "args"
    ].split()
    graph = ROOT.parent / command[command.index("-f") + 1]
    distance = next(int(r["distance"]) for r in read("logging") if r["window"] == w)
    period = int(cfg["period"])
    args = [
        RAW / "delta_check",
        w,
        period,
        int(cfg["enable_tick"]) // period // 16 * 16,
        FROZEN["horizon"],
        FROZEN["state"]["delay"],
        graph,
        distance,
        settings["support"],
        settings["beta_code"],
        FROZEN["gate"]["query_ii"],
    ]
    jobs = []
    for seed in SEEDS:
        for fit, model, q, d in (
            ("full", "full", "query", "joint"),
            ("omit", "omit_" + w.split("_")[1], "qomit", "blind"),
        ):
            file = OUT / f"b/{model}_{seed}.txt"
            jobs.append(f"{seed} {fit} {file} {q}_{seed} {d}_{seed}\n")
    output = subprocess.check_output(list(map(str, args)), input="".join(jobs), text=True)
    rows = defaultdict(list)
    for line in output.splitlines():
        tag, *values = line.split(",")
        rows[tag].append(dict(zip(COLUMNS[tag], values, strict=True)))
    print(w, flush=True)
    return rows


def load(name):
    with (DEST / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def check():
    reference = {(r["window"], r["tag"]): r for r in read("share") + load("qomit")}

    def key(r, s):
        tag = (("query", "joint") if r["fit"] == "full" else ("qomit", "blind"))[s]
        return r["window"], tag + "_" + r["seed"]

    costs = load("cost")
    assert len(costs) == len(LATER) * len(SEEDS) * 4
    for r in costs:
        old = reference[key(r, int(r["schedule"]))]
        assert all(int(r[k]) == int(old[k]) for k in COST)
    totals = defaultdict(lambda: defaultdict(int))
    for r in load("pair"):
        if r["variant"] not in ("0", "3"):
            continue
        cell = totals[key(r, int(r["variant"] == "3"))]
        for k in ("events", "exact", "gap"):
            cell[k] += int(r[k])
    for k, t in totals.items():
        old = reference[k]
        assert t["events"] == int(old["forecasts"])
        assert t["exact"] == int(old["exact"]) and t["gap"] == int(old["gaps"])


def differences(values):
    for first, second in COMPARISONS:
        a, b = 1 << first, 1 << second
        base = sum(n for mask, n in values.items() if mask & a)
        after = sum(n for mask, n in values.items() if mask & b)
        both = sum(n for mask, n in values.items() if mask & a and mask & b)
        yield {
            "start": NAMES[first],
            "end": NAMES[second],
            "before": base,
            "after": after,
            "gained": after - both,
            "lost": base - both,
            "net": after - base,
        }


def effects(values):
    """Average the two orders in which timing and transform can be changed."""
    a, b, c, d = (sum(n for mask, n in values.items() if mask & (1 << i)) for i in range(4))
    return {
        "attention": a,
        "free_delta": b,
        "delayed_vote": c,
        "delta": d,
        "transform": (b - a + d - c) / 2,
        "schedule": (c - a + d - b) / 2,
        "net": d - a,
    }


def attribution():
    cases = defaultdict(lambda: defaultdict(int))
    for name in ("mask", "root_pair"):
        for r in load(name):
            key = (
                r["fit"],
                r.get("target", "root"),
                "matched" if int(r["shared"]) else "all",
                r["window"].split("_")[1] if name == "root_pair" else "all",
                r.get("producer", "all"),
                r.get("consumer", "all"),
            )
            cases[key, int(r["seed"])][int(r["mask"])] += int(r["count"])
    rows = []
    for key in sorted({k for k, _ in cases}):
        sample = [effects(cases[key, s]) for s in SEEDS]
        r = dict(
            zip(("fit", "target", "scope", "program", "producer", "consumer"), key, strict=True)
        )
        for col in sample[0]:
            r[col] = mean(s[col] for s in sample)
            r[col + "_sd"] = stdev(s[col] for s in sample)
        rows.append(r)
    dump("effects", rows)


def summarize():
    attribution()
    bins = defaultdict(lambda: defaultdict(int))
    for r in load("mask"):
        k = (r["fit"], r["target"], r["shared"], r["seed"])
        bins[k][int(r["mask"])] += int(r["count"])
    results = []
    for (fit, target, shared, seed), values in bins.items():
        for d in differences(values):
            results.append(
                dict(
                    fit=fit,
                    target=target,
                    scope="matched" if int(shared) else "all",
                    seed=seed,
                    **d,
                )
            )
    dump("seeds", results)
    totals = defaultdict(list)
    for r in results:
        totals[tuple(r[k] for k in ("fit", "target", "scope", "start", "end"))].append(r)
    stats = []
    for key, part in totals.items():
        assert len(part) == len(SEEDS)
        out = dict(zip(("fit", "target", "scope", "start", "end"), key, strict=True))
        for k in ("before", "after", "gained", "lost", "net"):
            out[k] = mean(r[k] for r in part)
            out[k + "_sd"] = stdev(r[k] for r in part)
        stats.append(out)
    dump("summary", stats)

    records = defaultdict(lambda: defaultdict(int))
    for r in load("pair"):
        for family in (r["window"].split("_")[1], "all"):
            a, b = (r["producer"], r["consumer"]) if family != "all" else ("all", "all")
            for scope in ("matched" if int(r["shared"]) else "exclusive", "all"):
                key = r["fit"], family, a, b, scope, NAMES[int(r["variant"])]
                for k in MEASURES:
                    records[key][k] += int(r[k])
    dump(
        "breakdown",
        [
            dict(
                fit=fit,
                program=f,
                producer=a,
                consumer=b,
                scope=scope,
                mode=mode,
                **{k: v / len(SEEDS) for k, v in counts.items()},
            )
            for (fit, f, a, b, scope, mode), counts in records.items()
        ],
    )


def main():
    compile_source("delta_check")
    with ThreadPoolExecutor(5) as pool:
        tables = list(pool.map(run, LATER))
    for key in COLUMNS:
        dump(key, [r for t in tables for r in t[key]])
    check()
    summarize()
    print("PASS")


if __name__ == "__main__":
    main()
