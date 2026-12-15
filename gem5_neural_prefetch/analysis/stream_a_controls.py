"""Matched readout, order, input and held-program controls for the locked temporal A."""

import argparse
import json
import math
from collections import defaultdict
from dataclasses import replace
from itertools import product
from statistics import mean, stdev

from address_data import EARLY, FROZEN, SEEDS
from stream_a_data import OUT, WORK, read, save
from stream_a_fit import model, run
from stream_a_select import command, config, export, replay


def arms(a, residual):
    if residual:
        yield "residual", a, None
        return
    # Preserve activation and final readout structure for the no-history comparison.
    scalar = replace(a, steps=0, channels=0)
    yield "scalar", scalar, None
    if not scalar.hidden:
        yield "scalar4", replace(scalar, hidden=4), None
    yield "shuffle", replace(a, shuffled=True), None
    for name in ("fast", "mass", "reward", "step"):
        yield "no_" + name, replace(a, features=a.features + "_no_" + name), None
    for features in ("base", "interval", "service", "full"):
        if features != a.features:
            yield features, replace(a, features=features), None
    for held in sorted({w.split("_")[1] for w in EARLY}):
        yield "omit", a, held


def rebuild(a, r):
    # A random order at each step needs all raw taps and a full update.
    # Keep multiple dots in flight when they have independent inputs.
    layers = a.steps.bit_length() - 1
    lanes = FROZEN["lanes"] // 8
    dims = list(a.shape())[:layers]
    work = sum(
        math.ceil(d / 8) * (math.ceil(n * (a.steps >> (i + 1)) / lanes) - math.ceil(n / lanes))
        for i, (d, n) in enumerate(dims)
    )
    return {
        **r,
        "ii": r["ii"] + work,
        "latency": r["latency"] + work,
        "history_bytes": (a.steps * len(a.idx(True)) + a.channels) * FROZEN["state"]["slots"],
        "update_mac": a.cost()["full_mac"] - r["read_mac"],
    }


def fit_controls(jobs, residual=False):
    ref = json.loads((WORK / "direct.json").read_text())[0]
    a = model(ref)
    method = read("selected")[0]["method"]
    tasks = []
    labels = []
    for (name, arch, omit), seed in product(arms(a, residual), SEEDS):
        tasks.append(
            (arch, seed, ref["lr"], [ref["epoch"]], omit, "residual" if residual else "direct")
        )
        labels.append(name)
    rows = run(tasks, jobs, "residual" if residual else "controls")
    configs = defaultdict(list)
    for name, r in zip(labels, rows, strict=True):
        path = OUT / "models" / f"{name}_{r['omitted']}_{r['seed']}.txt"
        export(r, path)
        configs[name].append(config(r, path, method))
    if not residual:
        configs["shuffle_full"] = [rebuild(a, r) for r in configs["shuffle"]]
    for name, configs_for_arm in configs.items():
        save(name, configs_for_arm)
    return configs


def trials(configs, include_controls):
    if include_controls:
        configs["selected"] = read("selected")
        configs["hold"] = configs["selected"]
        configs["counts"] = [
            {**configs["selected"][0], "seed": 0, "file": "-", "ii": 0, "latency": 2, "cut": 0}
        ]

    def work(w):
        cmds = []
        for name, rows in configs.items():
            for r in rows:
                if r["omitted"] not in ("none", w.split("_")[1]):
                    continue
                hold = name == "hold"
                cmd = command(f"t{len(cmds)}", r, hold)
                desc = {
                    "model": name,
                    "seed": int(r["seed"]),
                    "cut": int(r["cut"]),
                    "ii": int(r["ii"]),
                    "latency": int(r["latency"]),
                    "omitted": r["omitted"],
                }
                cmds.append((cmd, desc))
        return cmds

    return work


def summarize(rows, tag):
    results = []
    for split in ("all", "no_pr"):
        groups = defaultdict(list)
        for r in rows:
            if split == "all" or r["window"].split("_")[1] != "pr":
                groups[r["model"], int(r["seed"])].append(r)
        for (name, seed), g in groups.items():
            metrics = {
                k: sum(int(r[k]) for r in g)
                for k in (
                    "net",
                    "gained",
                    "lost",
                    "net_ticks",
                    "onset_net",
                    "d32_net",
                    "proposals",
                    "issued",
                    "c_matches",
                    "pf_gain",
                    "pf_loss",
                    "candidates",
                    "compute_wait",
                    "compute_drops",
                    "work_cycles",
                    "queue_drops",
                    "ii_drops",
                    "updates",
                    "update_drops",
                    "elapsed",
                    "late",
                )
            }
            metrics.update(peak_writes=max(int(r["peak_writes"]) for r in g))
            results.append(dict(split=split, model=name, seed=seed, **metrics))
    save(tag + "_seeds", results)
    summary = []
    for split, name in sorted({(r["split"], r["model"]) for r in results}):
        g = [r for r in results if (r["split"], r["model"]) == (split, name)]
        means = {k: mean(r[k] for r in g) for k in metrics}
        summary.append(
            dict(
                split=split,
                model=name,
                n=len(g),
                **means,
                net_sd=round(stdev(r["net"] for r in g), 2) if len(g) > 1 else "",
                cycles_to_issue=round(means["elapsed"] / max(means["issued"], 1), 3),
            )
        )
    save(tag + "_summary", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--residual", action="store_true")
    args = p.parse_args()
    configs = fit_controls(args.jobs, args.residual)
    tag = "residual_later" if args.residual else "dense_later"
    out = replay(trials(configs, include_controls=not args.residual), tag, args.jobs, False)
    summarize(out, tag)
