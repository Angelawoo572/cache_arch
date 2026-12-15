"""Screen on early suffixes. Export each frozen fit before opening later logs."""

import argparse
import csv
import itertools
import json
import multiprocessing as mp

import numpy as np
from address_data import EARLY, SEEDS
from brain_c_data import OUT
from brain_c_fit import (
    build,
    export,
    fit,
    hardware,
    output,
    read,
    reuse,
    scores,
    trainset,
)

PROGS = sorted({w.split("_")[1] for w in EARLY})
TTLS = [0, 16, 64, 256, 1024]
DEFAULT = ("lean", 4, "shared", 50, 0.01, 12)
KNOBS = ["features", "hidden", "label", "quantile", "lr", "epochs"]
PREFIX = {}
DEV = {}


def csvwrite(name, records):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / (name + ".csv")).open("w") as f:
        out = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        out.writeheader()
        out.writerows(records)


def pr(y, s):
    if not y.any():
        return 0.0
    v = s - s.min()
    n = np.bincount(v)[::-1].cumsum()
    tp = np.bincount(v, weights=y)[::-1]
    return (tp * tp.cumsum() / np.maximum(n, 1)).sum() / tp.sum()


def init(omit):
    # These arrays are immutable across the per-seed workers.
    windows = [w for w in EARLY if w.split("_")[1] != omit]
    DEV.clear()
    PREFIX.clear()
    rows = np.concatenate([read(w, k, True) for k, w in enumerate(windows)])
    DEV["rows"] = rows
    DEV["A"] = np.ones(len(rows), bool)
    DEV["B"] = rows["x"][:, 0] > 0
    for key in ("A", "B"):
        ids = rows[key.lower()]
        pos = np.flatnonzero(ids)
        _, inv = np.unique(ids[pos], return_inverse=True)
        DEV[key + "pos"] = (pos, inv, inv.max() + 1)
    for seed in SEEDS:
        PREFIX[seed] = trainset(windows, seed)


def bestcut(s, key, base=None, keep=None):
    # Evaluate every distinct signed integer logit. Score distinct targets,
    # penalizing the same fraction of active path requests as a blind gate.
    active = DEV[key]
    pos, inv, total = DEV[key + "pos"]
    val = s - s.min() + 1
    m = val.max()
    if base is not None:
        m += 1
        val = np.where(keep, m, np.where(base, val, 0))
    best = np.zeros(total, dtype=np.int32)
    np.maximum.at(best, inv, val[pos])
    n = np.bincount(val[active], minlength=m + 2)[::-1].cumsum()[::-1]
    hit = np.bincount(best, minlength=m + 2)[::-1].cumsum()[::-1]
    allowed = DEV["rows"]["old" + key].sum()
    obj = hit / total - n / active.sum()
    obj[n > allowed] = -np.inf
    # With a joint cut the protected A-only group cannot be removed.
    top = m if base is not None else m + 1
    idx = 1 + obj[1 : top + 1].argmax()
    return int(idx + s.min() - 1)


def calibrate(z):
    rows = DEV["rows"]
    ca = bestcut(z[:, 0], "A")
    cb = bestcut(z[:, 1], "B")
    a, b, _ = output(rows, z, (ca, cb, z[:, 2].min()))
    cj = bestcut(z[:, 2], "A", a & b, a & ~b)
    return ca, cb, cj


def metrics(rows, a, b):
    da, db = rows["a"], rows["b"]

    def count(ids, m):
        return len(np.unique(ids[(ids > 0) & m]))

    ta, tb = count(da, True), count(db, True)
    ha, hb = count(da, a), count(db, b)
    va, vb = a.sum(), b.sum()
    eligible = int((rows["x"][:, 0] > 0).sum())
    ea = ha / max(1, ta) - va / len(a)
    eb = hb / max(1, tb) - vb / max(1, eligible)
    joint = (da > 0) & (db > 0) & (da != db)
    return {
        "n": len(rows),
        "eligibleB": eligible,
        "targetA": ta,
        "targetB": tb,
        "admitA": va,
        "admitB": vb,
        "both": (a & b).sum(),
        "jointEvents": joint.sum(),
        "jointKept": (a & b & joint).sum(),
        "reachA": ha,
        "reachB": hb,
        "excessA": ea,
        "excessB": eb,
        "value": (ea + eb) / 2,
    }


def evaluate(rows, z, near):
    e = rows["x"][:, 0] > 0
    g = rows["gap"]
    return {
        "apA": pr(rows["a"] > 0, z[:, 0]),
        "apB": pr(rows["b"][e] > 0, z[e, 1]),
        "apBoth": pr(
            (rows["a"][e] > 0) & (rows["b"][e] > 0) & (rows["a"][e] != rows["b"][e]), z[e, 2]
        ),
        "apGap": pr(g > 0, z[:, 4:].max(1) - z[:, 3]),
        "apNear": pr((g > 0) & (g <= near), z[:, 4] - np.maximum(z[:, 3], z[:, 5])),
    }


def gate(rows, z, cut, ttl, latency, constant=False):
    a, b, t = output(rows, z, cut)
    if constant:
        t *= 0
    origins = reuse(rows, t, ttl, latency)
    valid = origins < len(rows)
    work = (origins == np.arange(len(rows))).sum()
    origins[~valid] = 0
    return a[origins] & valid, b[origins] & valid, {"queries": work, "pending": (~valid).sum()}


def run(arg):
    choice, seed = arg
    features, hidden = choice[:2]
    q, near = fit(PREFIX[seed], seed, *choice)
    rows = DEV["rows"]
    z = scores(rows, features, q)
    cut = calibrate(z)
    a, b, _ = output(rows, z, cut)
    return (
        dict(zip(KNOBS, choice)),
        seed,
        q,
        near,
        cut,
        dict(
            **hardware(features, hidden),
            cutA=cut[0],
            cutB=cut[1],
            cutJoint=cut[2],
            **evaluate(rows, z, near),
            **metrics(rows, a, b),
        ),
    )


def detail(result):
    cfg, seed, _q, near, _cut, info = result
    return dict(seed=seed, **cfg, near=near, **info)


def screen(jobs):
    choices = list(
        itertools.product(["tiny", "lean", "all"], [2, 4, 8], ["shared"], [50], [0.01], [12])
    )
    for j, values in [
        (0, ["no_edge", "no_consumer", "no_coverage", "no_clock"]),
        (2, ["binary"]),
        (3, [25, 75]),
        (4, [0.003]),
        (5, [6]),
    ]:
        for v in values:
            c = list(DEFAULT)
            c[j] = v
            choices.append(tuple(c))
    with mp.get_context("fork").Pool(jobs) as pool:
        results = []
        for res in pool.imap_unordered(run, itertools.product(choices, SEEDS)):
            results.append(res)
            if len(results) % 10 == 0:
                print("development fits", len(results), flush=True)
    results.sort(key=lambda r: (tuple(r[0].values()), r[1]))
    csvwrite("sweep", list(map(detail, results)))

    def group(c):
        return [r for r in results if tuple(r[0].values()) == c]

    def avg(c):
        return np.mean([r[-1]["value"] for r in group(c)])

    winner = max(choices, key=avg)
    floor = avg(winner) - np.std([r[-1]["value"] for r in group(winner)], ddof=1)
    close = [c for c in choices if avg(c) >= floor]
    selected = min(close, key=lambda c: (hardware(*c[:2])["macs"], -avg(c)))
    print("one-seed-SD choice", selected, avg(selected), "best", winner, avg(winner), flush=True)
    return selected, group(selected)


def freeze(omit, group):
    rows = DEV["rows"]
    ttl_rows = []
    zs = {}
    for cfg, seed, q, near, cut, info in group:
        z = scores(rows, cfg["features"], q)
        zs[seed] = z
        for constant in (False, True):
            for ttl in TTLS:
                a, b, stat = gate(rows, z, cut, ttl, info["latency"], constant)
                rec = metrics(rows, a, b)
                ttl_rows.append(
                    dict(fold=omit, seed=seed, ttl=ttl, constant=int(constant), **stat, **rec)
                )

    def vals(t):
        return [r["value"] for r in ttl_rows if r["ttl"] == t and not r["constant"]]

    best = max(TTLS, key=lambda t: np.mean(vals(t)))
    floor = np.mean(vals(best)) - np.std(vals(best), ddof=1)
    selected = max(t for t in TTLS if np.mean(vals(t)) >= floor)
    models = []
    for cfg, seed, q, near, cut, info in group:
        tag = "full" if omit == "full" else "omit_" + omit
        path = OUT / "models" / f"{tag}_{seed}.txt"
        parity = export(path, cfg["features"], q, selected, cut, rows, zs[seed])
        models.append(
            dict(fold=omit, seed=seed, **cfg, near=near, ttl=selected, parity=parity, **info)
        )
    print(omit, "ttl", selected, "C++ parity", sum(r["parity"] for r in models), flush=True)
    return ttl_rows, models


def main(jobs):
    build()
    init("full")
    chosen, group = screen(jobs)
    ttl, models = freeze("full", group)
    csvwrite("reuse", ttl)
    csvwrite("models", models)
    for name in PROGS:
        init(name)
        with mp.get_context("fork").Pool(min(jobs, len(SEEDS))) as pool:
            group = pool.map(run, itertools.product([chosen], SEEDS))
        a, b = freeze(name, group)
        ttl += a
        models += b
    csvwrite("reuse", ttl)
    csvwrite("models", models)
    (OUT / "selected.json").write_text(json.dumps(dict(zip(KNOBS, chosen)), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    main(parser.parse_args().jobs)
