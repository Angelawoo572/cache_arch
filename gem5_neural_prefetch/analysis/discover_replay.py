"""Tune memory updates on early windows, then publish frozen link forecasts."""

import csv
import io
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from address_data import EARLY, LATER, SEEDS, WINDOWS, boundary
from discover_data import OUT, WORK, build, dump


def run(w, jobs, dev=False):
    p = WINDOWS[w]
    cfg = "".join(" ".join(map(str, j)) + "\n" for j in jobs)
    a = subprocess.run(
        [
            WORK / "discover_replay",
            w,
            str(p["period"]),
            str(p["enable_tick"]),
            str(boundary(w) if dev else 0),
        ],
        input=cfg,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    rows = list(csv.DictReader(io.StringIO(a.stdout)))
    assert len(rows) == len(jobs)
    print(w, len(rows), flush=True)
    return [dict(window=w, **r) for r in rows]


def sweep(w):
    return run(
        w,
        [
            (f"c{b}_{n}_{seed}", OUT / f"full_{seed}.txt", 0, b, n, 32, 0)
            for b, n, seed in product((1, 2, 4), (2, 4), SEEDS)
        ],
        True,
    )


def choose(rows):
    summary = []
    for b, n in product((1, 2, 4), (2, 4)):
        part = [r for r in rows if int(r["beta_code"]) == b and int(r["support"]) == n]
        assert len(part) == len(SEEDS) * len(EARLY)
        totals = {
            k: sum(int(r[k]) for r in part) / len(SEEDS)
            for k in ("forecasts", "exact", "gaps", "macs")
        }
        summary.append(dict(beta_code=b, beta=b / 4, support=n, **totals))
    # Demand gaps carry primary weight. Resolve ties by exact relationships,
    # fewer forecasts, and lower traffic on the update engine.
    best = max(summary, key=lambda r: (r["gaps"], r["exact"], -r["forecasts"], -r["macs"]))
    for r in summary:
        r["selected"] = int(r is best)
    print(best, flush=True)
    dump("memory_choice", summary)
    (OUT / "policy.json").write_text(json.dumps(best, indent=2) + "\n")


def infer(w, group):
    p = json.loads((OUT / "policy.json").read_text())
    b = p["beta_code"]
    n = p["support"]
    h = json.loads((OUT / "encoder.json").read_text())["history"]
    cases = []
    if group == "main":
        for s in SEEDS:
            cases.append((s, OUT / f"full_{s}.txt", h, b, n, 32, 1))
    if group == "ablate":
        cases.extend(
            [
                ("counter", "-", 16, 0, 2, 32, 2),
                ("delta", "-", h, b, n, 32, 1),
                ("matched", "-", h, 0, n, 32, 1),
            ]
        )
        for s in SEEDS:
            cases.append((f"attention_{s}", OUT / f"full_{s}.txt", h, 0, n, 32, 1))
            cases.append((f"omit_{s}", OUT / f"omit_{w.split('_')[1]}_{s}.txt", h, b, n, 32, 1))
    if group == "resource":
        for s in SEEDS:
            cases.append((f"orderless_{s}", OUT / f"orderless_{s}.txt", h, b, n, 32, 0))
            for l in (8, 16):
                cases.append((f"lanes{l}_{s}", OUT / f"full_{s}.txt", h, b, n, l, 0))
    return run(w, cases)


def main():
    build("replay")
    with ThreadPoolExecutor(max_workers=7) as pool:
        if "--resume" not in sys.argv:
            rows = [r for part in pool.map(sweep, EARLY) for r in part]
            dump("memory_dev", rows)
            choose(rows)
        for group in ("main", "ablate", "resource"):
            print(group, flush=True)
            wins = list(WINDOWS) if group != "resource" else LATER
            rows = [r for part in pool.map(lambda w, g=group: infer(w, g), wins) for r in part]
            dump(group, rows)
            print("DONE", group, flush=True)
    print("PASS")


if __name__ == "__main__":
    main()
