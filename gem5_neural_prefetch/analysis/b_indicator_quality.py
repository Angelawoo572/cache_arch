"""Diagnostic ranking under the fixed, early-selected distance from plan_targets."""

import argparse
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, stdev

import numpy as np
from b_indicator_run import EARLY, LATER, PARAMS, ROOT, STUDY, tags, write
from plan_io import compile_source, read
from rebook import args


def histogram(w):
    cfg = json.loads((STUDY / "sim/workloads.json").read_text())[w.split("__")[0]]
    a = cfg["args"].split()
    graph = STUDY.parent / a[a.index("-f") + 1]
    _, p, tick, last, *_, lo, hi, _ = args(w, w in EARLY)
    hi = min(hi, last - PARAMS["horizon"])
    distance = int(read("logging")[0]["distance"])
    cmd = [
        ROOT / "b_indicator_quality",
        w,
        p,
        tick,
        PARAMS["horizon"],
        graph,
        PARAMS["state"]["delay"],
        lo,
        hi,
        distance,
        *tags(w),
    ]
    out = subprocess.run(list(map(str, cmd)), check=True, text=True, capture_output=True)
    h = {tag: {} for tag in tags(w)}
    for line in out.stdout.splitlines():
        tag, key, n, r, u = line.split()
        h[tag][int(key)] = (int(n), int(r), int(u))
    print(w, "evaluated", flush=True)
    return w, h


def average_precision(s, y, n):
    hit = np.bincount(s, weights=y, minlength=256)[::-1]
    total = np.bincount(s, weights=n, minlength=256)[::-1]
    return (
        float(hit @ (np.cumsum(hit) / np.maximum(1, np.cumsum(total)))) / y.sum() if y.sum() else ""
    )


def metrics(h):
    keys = np.asarray(list(h), dtype=int)
    utility = keys >> 8
    risk = keys & 255
    n, r, u = np.asarray(list(h.values()), dtype=np.int64).reshape(-1, 3).T
    gate = PARAMS["gate"]
    ok = (utility >= gate["utility"]) & (risk >= gate["risk"])

    def pct(a, b):
        return float(a / b) if b else ""

    return {
        "rows": int(n.sum()),
        "gap": int(r.sum()),
        "useful": int(u.sum()),
        "passed": int(n[ok].sum()),
        "kept": int(u[ok].sum()),
        "risk_base": pct(r.sum(), n.sum()),
        "risk_ap": average_precision(risk, r, n),
        "utility_base": pct(u.sum(), n.sum()),
        "utility_ap": average_precision(utility, u, n),
        "admission": pct(n[ok].sum(), n.sum()),
        "recall": pct(u[ok].sum(), u.sum()),
        "utility_zero": pct(n[utility == 0].sum(), n.sum()),
        "utility_levels": len(np.unique(utility)),
        "risk_levels": len(np.unique(risk)),
    }


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        tag = r["tag"].split("_")[0]
        groups[r["split"], r["scope"], tag].append(r)
    for (split, scope, model), group in groups.items():
        row = {"split": split, "scope": scope, "model": model, "replicas": len(group)}
        for k in group[0]:
            if k in ("split", "scope", "tag"):
                continue
            values = [r[k] for r in group if r[k] != ""]
            row[k] = mean(values) if values else ""
            row[k + "_sd"] = stdev(values) if len(values) > 1 else ""
        yield row


def main(jobs):
    compile_source("b_indicator_quality")
    rows = []
    merged = defaultdict(dict)
    with ThreadPoolExecutor(jobs) as pool:
        for w, hists in pool.map(histogram, EARLY + LATER):
            split = "development" if w in EARLY else "later"
            for tag, h in hists.items():
                rows.append(dict(split=split, scope=w, tag=tag, **metrics(h)))
                for scope in ["all", "no_pr"]:
                    if scope == "no_pr" and w.startswith("gap_pr_"):
                        continue
                    total = merged[split, scope, tag]
                    for k, v in h.items():
                        a, b, c = total.get(k, (0, 0, 0))
                        total[k] = (a + v[0], b + v[1], c + v[2])
    for (split, scope, tag), h in merged.items():
        rows.append(dict(split=split, scope=scope, tag=tag, **metrics(h)))
    write("ranking", rows)
    write("ranking_summary", list(summarize(rows)))
    print("PASS", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    main(p.parse_args().jobs)
