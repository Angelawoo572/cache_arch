"""Matched controls, algorithm exclusions and later-window replay after locking the winner."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from itertools import product

from address_data import EARLY, SEEDS
from lead_a_data import WORK, read, save
from lead_a_fit import OBJECTIVES, fit
from lead_a_select import publish, replay
from stream_a_controls import rebuild
from stream_a_data import read as previous
from stream_a_fit import model


def refits(jobs):
    ref = json.loads((WORK / "winner.json").read_text())[0]
    a = model(ref)
    target = ref["target"]
    method = read("selected")[0]["method"]
    scalar = replace(a, steps=0, channels=0, hidden=4)
    controls = [
        ("scalar", scalar, target),
        ("linear", replace(scalar, hidden=0), target),
        ("shuffle", replace(a, shuffled=True), target),
        ("shared", a, "shared"),
    ]
    controls.extend((obj, a, obj) for obj in OBJECTIVES if obj != target)
    # Hold the chosen shape and target fixed. Refit weights and cutoff without that algorithm.
    folds = sorted({w.split("_")[1] for w in EARLY})
    sets = [("omit", a, target, fold) for fold in folds]
    sets.extend(("scalar_omit", scalar, target, fold) for fold in folds)
    sets.extend((name, arch, obj, None) for name, arch, obj in controls)
    tasks = []
    names = []
    for (name, arch, obj, held), seed in product(sets, SEEDS):
        tasks.append((arch, obj, seed, ref["lr"], [ref["epoch"]], held))
        names.append(name)
    rows = fit(tasks, jobs, "controls_dev")
    groups = defaultdict(list)
    for name, r in zip(names, rows, strict=True):
        groups[name].append(r)
    configs = {}
    for name, g in groups.items():
        configs[name] = publish(g, name, method)
    configs["shuffle_full"] = [rebuild(a, r) for r in configs["shuffle"]]
    save("shuffle_full", configs["shuffle_full"])
    configs["selected"] = read("selected")
    configs["counts"] = [
        {**configs["selected"][0], "file": "-", "cut": 0, "latency": 2, "ii": 0, "seed": 0}
    ]
    configs["prior_tcn"] = previous("selected")
    configs["prior_mlp"] = previous("scalar")
    configs["prior_compact"] = previous("compact")
    configs["prior_counts"] = [
        {**configs["prior_tcn"][0], "file": "-", "cut": 0, "latency": 2, "ii": 0, "seed": 0}
    ]
    print("configs", list(configs), flush=True)
    return configs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    cfg = p.parse_args()
    specs = refits(cfg.jobs)
    trials = [
        (r, {"model": name, "latency": r["latency"], "ii": r["ii"]})
        for name, rows in specs.items()
        for r in rows
    ]
    replay(trials, "later", cfg.jobs, False)
