"""Run the flat comparison on the same port, scheduler and demand calendar as the MLP."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from statistics import mean

from indicator_data import read, windows
from indicator_train import later
from neural_data import CFG, OUT, WORK, write
from neural_dense import replay as infer
from neural_issuer import (
    BASE_DELAY,
    SERVICES,
    aggregate,
    calibrate,
    choose,
    controls,
    grid,
    replay,
    verify_controls,
)
from neural_select import cadence

DATA = OUT / "flat"
SCORES = WORK / "flat"
SEEDS = CFG["replicas"]


def save(key, rows):
    write(f"flat/{key}.csv", rows)


def calibrate_all(models, early, pool):
    configs = {seed: list(calibrate(models, grid(models, seed, SCORES), seed)) for seed in SEEDS}
    tasks = [
        (seed, pool.submit(replay, w, configs[seed], False, SCORES))
        for w in sorted(early, key=lambda r: int(r["loads"]), reverse=True)
        for seed in SEEDS
    ]
    scores = defaultdict(list)
    for seed, task in tasks:
        scores[seed].extend(task.result())
    cuts = []
    curves = []
    for seed, rows in scores.items():
        combined = aggregate(rows)
        cuts.extend(dict(r, seed=seed) for r in choose(combined, models))
        curves.extend(dict(r, seed=seed) for r in combined if r["choice"] == "packed")
    save("calibration", curves)
    save("thresholds", cuts)
    baseline = {
        (r["seed"], r["policy"]): r for r in read(OUT / "issuer_cutoffs.csv") if r["gate"] == "mlp"
    }
    for r in cuts:
        if r["gate"] != "mlp":
            continue
        old = baseline[str(r["seed"]), r["policy"]]
        assert all(str(v) == old[k] for k, v in r.items())


def profiles(models, cutoffs, costs, holdout):
    for service in SERVICES:
        if holdout:
            yield from controls("matched", BASE_DELAY, service, 1)
            for model in models:
                for seed in SEEDS:
                    yield (
                        "and",
                        "matched",
                        model,
                        seed,
                        *cutoffs[model, seed],
                        BASE_DELAY,
                        service,
                        1,
                    )
        hardware = defaultdict(list)
        for model in models:
            row = costs[model]
            hardware[int(row["cycles_32"]), int(row["ii_32"])].append(model)
        for (delay, ii), batch in hardware.items():
            yield from controls("hardware", delay, service, ii)
            for model in batch:
                for seed in SEEDS:
                    yield "and", "hardware", model, seed, *cutoffs[model, seed], delay, service, ii


def rank_early(models, rows, costs):
    # Retain the original throughput ceiling, but measure trigger bursts before
    # choosing between feasible designs. Both service screens have equal weight.
    spacing = cadence()
    scores = []
    for name in models:
        cost = costs[name]
        chosen = [r for r in aggregate(rows) if r["choice"] == "packed" and r["gate"] == name]
        assert len(chosen) == len(SEEDS) * len(SERVICES)
        scores.append(
            {
                "name": name,
                "mean_spacing": spacing,
                "feasible": int(int(cost["ii_32"]) <= spacing),
                "stall_share": mean(r["hit_ticks"] / r["stall_ticks"] for r in chosen),
                "reservations": mean(r["reserved"] for r in chosen),
                "indicator_bits": int(cost["indicator_bits_32"]),
            }
        )
    winner = max(
        (r for r in scores if r["feasible"]),
        key=lambda r: (r["stall_share"], -r["reservations"], -r["indicator_bits"]),
    )
    save("selection", [dict(r, selected=int(r is winner)) for r in scores])
    print("early selection", winner, flush=True)


def parity(rows):
    # Tree cross-tabs were collected only in the older study. All other fields
    # for the pure model must match, including paired lost and gained loads.
    previous = {
        (r["window"], r["timing"], r["seed"], r["choice"], r["service"]): r
        for r in read(OUT / "issuer_windows.csv")
        if r["gate"] == "mlp" and r["policy"] == "and"
    }
    checked = 0
    for r in rows:
        if r["gate"] != "mlp":
            continue
        old = previous[r["window"], r["timing"], str(r["seed"]), r["choice"], str(r["service"])]
        for k, v in r.items():
            if not k.startswith("vs_tree_"):
                assert str(v) == old[k], (k, v, old[k])
        checked += 1
    assert (
        checked
        == sum(1 for w in windows() if later(w["window"])) * len(SEEDS) * len(SERVICES) * 2 * 2
    )
    print(checked, "pure MLP window/profile rows match the original", flush=True)


def main(args):
    models = json.loads((DATA / "settings.json").read_text())
    costs = {r["name"]: r for r in read(DATA / "cost.csv") if int(r["seed"]) == CFG["seed"]}
    early, late = ([w for w in windows() if later(w["window"]) == stage] for stage in (False, True))
    with ThreadPoolExecutor(args.jobs) as pool:
        if args.phase in ("all", "infer"):
            fn = partial(
                infer,
                config=models,
                work=SCORES,
                modeldir=DATA / "models",
                binary=WORK / "flat_infer",
            )
            audit = [pool.submit(fn, w) for w in early + late]
            save("early_audit", [f.result() for f in audit[: len(early)]])
            if args.phase == "all":
                with ThreadPoolExecutor(args.jobs) as cal:
                    calibrate_all(models, early, cal)
            save("later_audit", [f.result() for f in audit[len(early) :]])
            if args.phase == "infer":
                return
        if args.phase == "calibrate":
            calibrate_all(models, early, pool)
            return
        cuts = {
            (r["gate"], int(r["seed"])): (int(r["utility_cutoff"]), int(r["risk_cutoff"]))
            for r in read(DATA / "thresholds.csv")
            if r["policy"] == "and"
        }
        for holdout, group in ((False, early), (True, late)):
            tasks = list(profiles(models, cuts, costs, holdout))
            results = [
                r
                for batch in pool.map(
                    partial(replay, configs=tasks, later=holdout, score_dir=SCORES), group
                )
                for r in batch
            ]
            if not holdout:
                save("early", results)
                rank_early(models, results, costs)
            else:
                verify_controls(results)
                parity(results)
                save("windows", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--phase", choices=["all", "infer", "calibrate", "replay"], default="all")
    main(parser.parse_args())
