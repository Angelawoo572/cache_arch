"""Five-seed refits to isolate feature groups, targets and publication delay."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product

from indicator_train import kernel
from neural_data import (
    CFG,
    CORE,
    FEATURES,
    MASKS,
    collect,
    features,
    load_window,
    names,
    write,
)
from neural_search import config, fit
from neural_select import coded, evaluate, infer
from neural_train import selected

REMOVE = {"no_current": [8], "no_age": [15], "no_gap_age": [31], "no_stride": [13], "no_spp": [14]}
INPUTS = [
    "core",
    "pc",
    "value",
    "tiny",
    "no_relation",
    "no_service",
    "no_time",
    "no_feedback",
    "no_address",
    *REMOVE,
]
BLOCKS = {}


def score(job):
    family, variant, target, tag, seed, omit = job
    row = selected()[family]
    s = replace(config(row), inputs=variant, label=target + "+gap", tag=tag)
    train = [BLOCKS[tag, w] for w in names(omit=omit)]
    x, h, y = collect(s, train)
    n = row["epoch"]
    model, seconds = fit(s, x, h, y, seed, n, [n])[n]
    qmodel = coded(s, model, row["bits"])
    rows = []
    for w in names(True):
        if omit and kernel(w) != omit:
            continue
        x, h, t = BLOCKS[tag, w]
        a, b = features(s, x, h)
        q = infer(s, qmodel, row["bits"], a, b)
        rows.append(
            dict(
                family=family,
                inputs=variant,
                label=target,
                tag=tag,
                seed=seed,
                split="unseen" if omit else "later",
                window=w,
                seconds=seconds,
                **evaluate(t, q),
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--phase", choices=["inputs", "transfer"], default="inputs")
    args = p.parse_args()
    tag = selected()["tcn"]["tag"]
    for key, fields in REMOVE.items():
        FEATURES[key] = [k for k in CORE if k not in fields]
    MASKS.update(no_stride=[3], no_spp=[4])
    # The prefix screen keeps a common training size across label and feature refits.
    # Repeat the compact MLP with native and longer update delays.
    jobs = []
    for fam in ["tcn", "mlp"]:
        if args.phase == "inputs":
            opts = [(k, "credit", tag) for k in INPUTS] + [
                ("core", k, tag) for k in ["blend", "observed", "fixed"]
            ]
            if fam == "mlp":
                opts.extend(
                    ("core", "credit", v)
                    for v in [*CFG["tags"], *(p[0] for p in CFG["updates"])]
                    if v != tag
                )
            jobs.extend((fam, *opt, seed, None) for opt, seed in product(opts, CFG["replicas"]))
        else:
            opts = [("core", "credit"), ("pc", "credit"), ("core", "blend")]
            jobs.extend(
                (fam, *opt, tag, seed, omit)
                for opt, seed, omit in product(
                    opts, CFG["replicas"], sorted({kernel(w) for w in names()})
                )
            )
    for state in sorted({job[3] for job in jobs}):
        for w in names():
            BLOCKS[state, w] = load_window(w, state, "fit")
        for w in names(True):
            BLOCKS[state, w] = load_window(w, state, "full")
    with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("fork")) as pool:
        rows = []
        for i, r in enumerate(pool.map(score, jobs)):
            rows.extend(r)
            if i % 10 == 0:
                print(args.phase, i, len(jobs), flush=True)
        write("ablate_" + args.phase + ".csv", rows)


if __name__ == "__main__":
    main()
