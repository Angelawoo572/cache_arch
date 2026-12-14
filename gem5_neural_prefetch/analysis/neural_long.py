"""Diagnostic replay at other history lengths. Leave the earlier architecture choice frozen."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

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
from neural_train import prepare, run, selected


def settings(span):
    config = selected()
    assert span != config["tcn"]["history"]
    depth = next(d for d in CFG["tcn_layers"] if config["tcn"]["kernel"] ** d == span)
    tag = next(p[0] for p in CFG["updates"] if p[3] == depth + 1)
    for r in config.values():
        r["tag"] = tag
        if r["arch"] == "tcn":
            r.update(history=span, depth=depth)
    return config


def train(config, work, span, jobs):
    for row in windows():
        (work / row["window"]).mkdir(parents=True, exist_ok=True)
    (work / "models").mkdir(exist_ok=True)
    prepare(config["tcn"]["tag"], span)
    tests = [
        (k, config[k], s, None) for s in CFG["replicas"] for k in ["shuffled", "tcn", "tree", "mlp"]
    ]
    ref = {
        (w["family"], int(w["seed"]), w["window"]): w
        for w in read(OUT / "order.csv")
        if int(w["span"]) == span and w["group"] == "all"
    }
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork")) as pool:
        for _, rows in pool.map(partial(run, work=work, modeldir=work / "models"), tests):
            for w in rows:
                if w["group"] != "all":
                    continue
                check = ref[w["family"], w["seed"], w["window"]]
                for k in ("observed_ap", "fixed_ap", "gap_ap"):
                    assert abs(w[k] - float(check[k])) < 1e-10


def calibrate_all(config, work, early, jobs):
    curves = []
    cuts = []
    with ThreadPoolExecutor(jobs) as pool:
        tasks = []
        for k in CFG["replicas"]:
            configs = list(calibrate(config, grid(config, k, work), k))
            tasks.append((k, [pool.submit(replay, row, configs, False, work) for row in early]))
        for k, results in tasks:
            rows = aggregate([r for future in results for r in future.result()])
            curves.extend(dict(r, seed=k) for r in rows)
            cuts.extend(dict(r, seed=k) for r in choose(rows, config))
    write(work.name + "_calibration.csv", curves)
    write(work.name + "_cutoffs.csv", cuts)
    return {
        (r["gate"], r["seed"]): (r["utility_cutoff"], r["risk_cutoff"])
        for r in cuts
        if r["policy"] == "and"
    }


def main(span, jobs):
    config = settings(span)
    work = WORK / f"h{span}"
    train(config, work, span, jobs)
    early, late = ([r for r in windows() if later(r["window"]) == stage] for stage in [False, True])
    with ThreadPoolExecutor(jobs) as pool:
        f = partial(infer, config=config, work=work, modeldir=work / "models")
        tasks = [pool.submit(f, r) for r in early + late]
        audit = [t.result() for t in tasks[: len(early)]]
        cuts = calibrate_all(config, work, early, min(6, jobs))
        audit.extend(t.result() for t in tasks[len(early) :])
        write(work.name + "_audit.csv", audit)
        profiles = []
        for service in SERVICES:
            profiles.extend(controls("matched", BASE_DELAY, service, 1))
            profiles.extend(
                ("and", "matched", k, s, *cuts[k, s], BASE_DELAY, service, 1)
                for k in config
                for s in CFG["replicas"]
            )
        rows = [
            r
            for batch in pool.map(
                partial(replay, configs=profiles, later=True, score_dir=work), late
            )
            for r in batch
        ]
        verify_controls(rows)
        write(work.name + "_windows.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("span", type=int)
    args = p.parse_args()
    main(args.span, args.jobs)
