"""Choose when to launch pointer traversals using the early queries only.

The launch context is common to all leads. The label is either timely residual
gain or timely gain per read. Calibration evaluates the realized gain and read
count of exactly one action or skip per decision. These are trace opportunities.
Overlapping launches can target the same demand. Use paired gem5 for coverage.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from itertools import product
from math import ceil
from pathlib import Path
from statistics import mean, stdev
import subprocess

import numpy as np

from online_runs import write
from temporal_fit import WIDTHS, SEEDS, cuts, fit, pack, score

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/brain/query"
OUT = ROOT / "measurement/brain/query"
LEADS = np.array([0, 1, 2, 4, 8, 16])
CONTEXT = 11
LABELS = ("gain", "gain_per_read")


def dataset(split):
    p = RAW / f"gate_{split}.csv"
    # Group and ordinal are metadata. A network sees just 11 published
    # features and the proposed lead, never the action's gain or cost.
    with p.open() as f:
        header = f.readline().split(",")[0].strip() == "group"
    a = np.loadtxt(p, delimiter=",", skiprows=int(header), ndmin=2)
    assert a.shape[1] == 5 + CONTEXT + 1 and len(a) and np.isfinite(a).all()
    order = np.lexsort((a[:, 2], a[:, 1], a[:, 0]))
    a = a[order].reshape(-1, len(LEADS), a.shape[1])
    assert np.all(a[:, :, :2] == a[:, :1, :2]) and np.all(a[:, :, 2] == LEADS)
    assert np.all(np.any(np.diff(a[:, 0, :2], axis=0) != 0, axis=1))
    assert np.all(a[:, :, 3:5] >= 0)
    f = a[:, :, 5:-1]
    assert np.all(f == f[:, :1]) and np.all((f >= 0) & (f <= 15) & (np.rint(f) == f))
    _, group, count = np.unique(a[:, 0, 0], return_inverse=True, return_counts=True)
    # Equal total weight for each training input, irrespective of query rate.
    w = 1.0 / count[group.reshape(-1)]
    return f[:, 0].astype(np.int8), a[:, :, 3].copy(), a[:, :, 4].copy(), w


def expand(context):
    x = np.empty((len(context), len(LEADS), CONTEXT + 1), dtype=np.int8)
    x[:, :, :-1] = context[:, None]
    x[:, :, -1] = np.minimum(LEADS, 15)
    return x.reshape(-1, CONTEXT + 1)


def training(data):
    f, gain, cost, w = data
    # Full-batch BCE is linear in the target. Combining identical contexts
    # exactly preserves gradients, including each group's normalization.
    unique, inv = np.unique(f, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    mass = np.bincount(inv, weights=w)
    targets = {}
    for label in LABELS:
        y = gain if label == "gain" else gain / np.maximum(cost, 1)
        y = y / max(1., y.max())
        merged = np.column_stack([np.bincount(inv, weights=w * col) / mass for col in y.T])
        targets[label] = merged.ravel()
    return expand(unique), np.repeat(mass, len(LEADS)), targets


def resources(h):
    t = len(LEADS) * h
    # Signed 8-bit weights and outputs, 16-bit hidden biases, 18-bit cutoff.
    # Charge a width byte, packed input, 32-bit shared partial sums, 8-bit
    # activations and six byte-aligned 18-bit scores.
    return dict(parameters=(CONTEXT + 3) * h + 1,
                image_bytes=(CONTEXT + 4) * h + 4,
                scratch_bytes=ceil(CONTEXT / 2) + 4 * h + t + 3 * len(LEADS),
                macs=CONTEXT * h + 2 * t,
                cycles=ceil(CONTEXT * h / 32) + 2 * ceil(t / 32) + ceil(t / 8) + 3)


def calibrate(logits, validation):
    _, gain, cost, w = validation
    best = logits.argmax(axis=1)
    index = np.arange(len(best)), best
    peak, g, c = logits[index], gain[index], cost[index]
    opportunity = gain.max(axis=1) @ w
    # Each group contributes its per-query averages before combining them.
    # An unhelpful group still pays for issuing reads. Also try skip-all.
    winner = (-1.,)
    for threshold in np.append(cuts(peak), peak.max() + 1):
        use = peak >= threshold
        saved, reads = (g * use) @ w, (c * use) @ w
        value = 2 * saved / (opportunity + reads) if opportunity + reads > 0 else 0.
        key = (value, -reads, -int(use.sum()))
        if key > winner:
            winner = key
            hist = np.bincount(best[use], minlength=len(LEADS))
            row = dict(score=value, cut=int(threshold), queries=len(peak),
                       skip=int((~use).sum()), gain=g[use].sum(), reads=c[use].sum(),
                       **{f"lead_{k}": int(n) for k, n in zip(LEADS, hist)})
    return row


def trial(hp, train, validation):
    width, steps, rate, label, seed = hp
    x, weight, target = train
    net = fit(x, target[label], weight, width, np.random.default_rng(seed), steps, rate)
    logits = score(net, expand(validation[0])).reshape(-1, len(LEADS))
    row = dict(width=width, steps=steps, lr=rate, label=label, seed=seed,
               **calibrate(logits, validation), **resources(width))
    return row, net


def verify(checker, image, row, net, validation):
    # Every distinct validation context, numerical boundaries and random
    # contexts. The last input to choose() must be ignored by the hardware.
    rng = np.random.default_rng(row["seed"])
    context = np.vstack((np.unique(validation[0], axis=0),
                         np.zeros((1, CONTEXT)), np.full((1, CONTEXT), 15),
                         rng.integers(16, size=(1024, CONTEXT)))).astype(np.int8)
    logits = score(net, expand(context)).reshape(-1, len(LEADS))
    chosen = np.where(logits.max(axis=1) >= row["cut"], LEADS[logits.argmax(axis=1)], -1)
    inp = StringIO()
    print(row["macs"], row["cycles"], len(context), file=inp)
    np.savetxt(inp, np.c_[context, rng.integers(16, size=len(context)), logits, chosen], fmt="%d")
    subprocess.run([checker, image], input=inp.getvalue(), text=True, check=True)
    return len(context)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    train = training(dataset("train"))
    validation = dataset("validation")
    print("Gate context rows after merging", len(train[0]) // len(LEADS),
          "validation decisions", len(validation[0]), flush=True)
    checker = RAW / "qgate_check"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra",
                    ROOT / "analysis/qgate_check.cc", "-o", checker], check=True)
    settings = list(product(WIDTHS, (48, 128), (.01, .04), LABELS, SEEDS))
    models = {}
    with ThreadPoolExecutor(args.jobs) as pool:
        for hp, result in zip(settings, pool.map(lambda hp: trial(hp, train, validation), settings)):
            models.setdefault(hp[:-1], []).append(result)
    def key(hp):
        rows = [r for r, _ in models[hp]]
        return mean(r["score"] for r in rows), -rows[0]["cycles"], -rows[0]["macs"]
    winner = max(models, key=key)
    summary = []
    for hp, results in models.items():
        dev = stdev(r["score"] for r, _ in results)
        for r, net in results:
            r.update(chosen=int(hp == winner), mean_score=key(hp)[0], sd_score=dev, parity_cases=0)
            if hp == winner:
                image = OUT / "models" / str(r["seed"]) / "gate.txt"
                image.parent.mkdir(exist_ok=True, parents=True)
                image.write_text(pack(net, r["cut"]))
                r["parity_cases"] = verify(checker, image, r, net, validation)
                print("Gate export", r, flush=True)
            summary.append(r)
    write(OUT / "qgate.csv", summary)


if __name__ == "__main__":
    main()
