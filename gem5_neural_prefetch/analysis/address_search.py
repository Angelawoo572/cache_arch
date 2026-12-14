"""Screen on the early suffix only. Save each integer fit for dense replay."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from statistics import mean

import numpy as np
from address_data import CFG, DATA, LABELS, SEEDS, samples, write
from address_model import (
    GROUPS,
    Spec,
    columns,
    cost,
    integer,
    logits,
    pack,
    save,
    train,
    training,
)

FITS = DATA / "models"
DEV = {}


def cases():
    # Vary the supervision, feature families, and output encoding independently.
    base = Spec(inputs="small")
    specs = [replace(base, label=k) for k in LABELS]
    inputs = (
        ["stream", "core", "all", "address"]
        + ["no_" + k for k in GROUPS]
        + ["add_" + k for k in ("cross", "value", "relation")]
    )
    for arch in ["frequent", "dense"]:
        s = replace(base, output=arch, width=128 if arch == "dense" else base.width)
        specs.extend([replace(s, inputs=k) for k in inputs])
        specs.extend([replace(s, label=k) for k in LABELS])
    specs.extend(replace(base, output=k, width=128) for k in ["bitmap", "factor"])
    for features, output, width, h, lr in product(
        ["stream", "small", "core"], ["frequent", "bins"], [4, 8, 16, 32], [2, 4, 8], CFG["lr"]
    ):
        specs.append(Spec(inputs=features, output=output, width=width, hidden=h, lr=lr))
    return list(dict.fromkeys(replace(s, epochs=max(CFG["stream_epochs"])) for s in specs))


def measure(y, score, vocab):
    top = np.argmax(score, 1)
    ids = np.arange(len(y))
    v = y[:, vocab]
    best = v[ids, top]
    rank = np.argsort(-score, axis=1, kind="stable")[:, :4]
    hit4 = np.take_along_axis(v, rank, axis=1)
    return {
        "top1": float(np.mean(best > 0)),
        "top4": float(np.mean(np.max(hit4, axis=1) > 0)),
        "utility": float(best.sum() / np.max(y, axis=1).sum()),
        "mass": float(v.sum() / y.sum()),
    }


def job(task):
    name, s, seed = task
    x = np.ascontiguousarray(DEV["x"][:, columns(s)])
    result = []
    for ep, p, vocab in train(s, seed, checkpoints=CFG["stream_epochs"]):
        for bits in [4, 8]:
            k = replace(s, bits=bits, epochs=ep)
            fitted = pack(k, p, vocab)
            z = logits(integer(x, fitted), s.output)
            key = f"{name}e{ep}q{bits}"
            save(FITS / f"{key}_{seed}.json", fitted)
            result.append(
                dict(key=key, seed=seed, **asdict(k), **cost(k), **measure(DEV["y"], z, vocab))
            )
    return result


def main(jobs):
    FITS.mkdir(exist_ok=True)
    DEV.update(samples("dev"))
    for k in LABELS:
        training(k, None)
    candidates = cases()
    tasks = [(i, s, j) for i, s in enumerate(candidates) for j in SEEDS]
    print(len(tasks), "training runs", flush=True)
    results = []
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork")) as pool:
        for n, r in enumerate(pool.map(job, tasks)):
            results.extend(r)
            if n % 100 == 0:
                print(n, len(tasks), flush=True)
    write("screen_seeds", results)
    grouped = {}
    for r in results:
        grouped.setdefault(r["key"], []).append(r)
    summary = []
    for group in grouped.values():
        row = dict(group[0])
        del row["seed"]
        for k in ("top1", "top4", "utility", "mass"):
            row[k] = mean(r[k] for r in group)
        summary.append(row)
    write("screen", summary)
    print("best", max(summary, key=lambda r: r["utility"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=12)
    main(p.parse_args().jobs)
