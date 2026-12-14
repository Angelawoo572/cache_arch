"""Pick a neural predictor and independent constant / table controls on early windows."""

import argparse
import json
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from address_data import DELTA, EARLY, FROZEN, OUT, SEEDS, write
from address_replay import Window
from address_runtime import build
from address_search import FITS
from indicator_data import read

SCENES = {}


def shortlist():
    # Keep family winners as well as the best models that fit under the gate.
    t = read(OUT / "screen.csv")
    picks = {}

    def add(batch):
        if not batch:
            return
        r = max(batch, key=lambda r: (float(r["utility"]), float(r["top1"]), -int(r["macs"])))
        picks[r["key"]] = r

    for key in ["inputs", "output", "label", "width", "hidden", "bits"]:
        for v in sorted({r[key] for r in t}):
            batch = [r for r in t if r[key] == v]
            add(batch)
            add(
                [
                    r
                    for r in batch
                    if int(r["latency"]) <= FROZEN["gate"]["decision"]
                    and int(r["ii"]) <= FROZEN["gate"]["query_ii"]
                ]
            )
    for key in ("frequent", "bins"):
        for x in ("stream", "small", "core"):
            for width in ("4", "8", "16", "32"):
                add(
                    [
                        r
                        for r in t
                        if r["inputs"] == x and r["width"] == width and r["output"] == key
                    ]
                )
    return picks


def score(task):
    family, key, seed, ii, lat = task
    rows = []
    if family == "network":
        m = json.loads((FITS / f"{key}_{seed}.json").read_text())
    for w, t in SCENES.items():
        if family == "network":
            a = t.predict(m, sparse=True)[:, 0]
        elif family == "constant":
            a = np.full(t.count, int(key), "i1")
        else:
            a = t.tables[int(key)]
        for mode in ["parallel", "matched"] if family == "network" else ["parallel"]:
            choices = np.where(t.ready(ii, lat, mode), a, 0)
            for r in t.result(choices):
                rows.append(dict(family=family, key=key, seed=seed, mode=mode, window=w, **r))
    return rows


def select(jobs):
    build()
    picks = shortlist()
    for w in EARLY:
        SCENES[w] = Window(w)
    tasks = [
        ("network", k, seed, int(row["ii"]), int(row["latency"]))
        for k, row in picks.items()
        for seed in SEEDS
    ]
    tasks.extend(("constant", str(i), 0, 1, 0) for i in DELTA)
    tasks.extend(("table", str(i), 0, 1, 0) for i in [4, 16, 32])
    print(len(picks), "neural finalists", len(tasks), "jobs", flush=True)
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork")) as pool:
        allrows = [r for batch in pool.map(score, tasks) for r in batch]
    write("dev_windows", allrows)
    grouped = defaultdict(list)
    for r in allrows:
        grouped[r["family"], r["key"], r["mode"]].append(r)
    scores = []
    for (family, key, mode), g in grouped.items():
        n = len({r["seed"] for r in g}) * len({r["service"] for r in g})

        def total(k, pr=True, g=g, n=n):
            return sum(r[k] for r in g if pr or "_pr_" not in r["window"]) / n

        scores.append(
            {
                "family": family,
                "key": key,
                "mode": mode,
                "net": total("net"),
                "net_ticks": total("net_ticks"),
                "nonpr_net": total("net", False),
                "nonpr_ticks": total("net_ticks", False),
                "selected": 0,
            }
        )
    chosen = {}
    for fam in ("network", "constant", "table"):
        group = [r for r in scores if (r["family"], r["mode"]) == (fam, "parallel")]
        top = max(
            group,
            key=lambda r: (r["net_ticks"], r["net"], -int(picks.get(r["key"], {}).get("bytes", 0))),
        )
        top["selected"] = 1
        chosen[fam] = top["key"]
        print(top, flush=True)
    matched = max((r for r in scores if r["mode"] == "matched"), key=lambda r: r["net_ticks"])
    chosen["matched"] = matched["key"]
    write("selection", scores)
    write("finalists", picks.values())
    (OUT / "chosen.json").write_text(json.dumps(chosen, indent=2) + "\n")
    print(picks[chosen["network"]], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=10)
    select(p.parse_args().jobs)
