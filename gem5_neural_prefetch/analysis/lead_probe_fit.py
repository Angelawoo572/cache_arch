"""Calibrate an eight-action query gate on the two earlier training layouts.

This uses the geometric mean across early training inputs for any timing
scale. No workload identifier enters a model. All validation targets lie
inside the last quarter of a training trace. New layouts do not enter here.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from math import ceil
from statistics import mean, stdev
import subprocess

import numpy as np

import qgate as q
from lead_probe import OUT, RAW, LEADS, SEEDS, TRAIN, ROOT, online, read

ACTIONS = np.array(LEADS)
CODES = 2 * np.arange(len(ACTIONS))


def expand(f):
    x = np.empty((len(f), len(ACTIONS), 12), dtype=np.int8)
    x[:, :, :-1] = f[:, None]
    x[:, :, -1] = CODES
    return x.reshape(-1, 12)


def resources(h):
    t = len(ACTIONS) * h
    return dict(macs=11*h + 2*t,
                cycles=ceil(11*h/32) + 2*ceil(t/32) + ceil(t/8) + 3,
                image_bytes=15*h + 4, scratch_bytes=6 + 4*h + t + 3*len(ACTIONS))


def events(name):
    path = RAW / (name + ".txt")
    subprocess.run([RAW / "observe", ROOT / "raw/brain/temporal" / name / "trace.bin", path],
                   check=True)
    samples = []
    hops = []
    with path.open() as f:
        for line in f:
            tag, *values = line.split()
            if tag == "key":
                samples.append([int(v) for v in values])
                hops.append([])
            else:
                assert tag == "hop"
                hops[-1].append([int(v) for v in values])
    return np.array(samples, dtype=np.uint64), hops


def training_scale():
    sweep = read(OUT / "screen.csv")
    rel = np.array([next(1 + float(r["ipc_vs_neural_pct"])/100 for r in sweep
                         if int(r["lead"]) == k) for k in ACTIONS])
    return rel[0], rel / rel.max()


def table(events_by_name, compressed, validation):
    parts = []
    stream_stride = max(len(x) for x, _ in events_by_name)
    for group, (x, links) in enumerate(events_by_name):
        timing = x[:, 0].astype(np.int64)
        service = x[:, 1].astype(np.int64)
        ids = np.flatnonzero((x[:, 5] != 0) & (x[:, 6] == int(validation))
                            & np.array([bool(rows) for rows in links]))
        ids = ids[ids + max(LEADS) + 1 < len(timing)]
        ids = ids[x[ids + max(LEADS) + 1, 6] == int(validation)]
        # Every candidate must originate and finish within the same split.
        dest = ids[:, None] + ACTIONS
        valid = (x[dest, 3] == x[ids, 3, None]) & (
            x[dest, 2] == x[ids, 2, None] + x[ids, 4, None] * ACTIONS.astype(np.uint64))
        shape = (len(x), max(map(len, links)), 3)
        steps = np.zeros(shape, dtype=np.int64)
        for i, path in enumerate(links):
            if path:
                steps[i, :len(path)] = path
        when, delay, residual = steps.transpose(2, 0, 1)
        cost = np.array([len(path) for path in links])[dest] + (ACTIONS != 0)
        estimated = 12 + np.where(ACTIONS, 5 + service[dest], 0)
        ready = estimated[:, :, None] + np.cumsum(delay + 23, axis=1)[dest]
        good = (residual[dest] > 0) & valid[:, :, None] & (when[dest] > 0)
        def label(scale):
            time = (when[dest] - timing[ids, None, None]) * scale
            return sum((good & (ready + offset <= time)).sum(axis=2) for offset in (0, 30)) / 2.
        parts.append((x[ids, 7:].astype(np.int8), label(1.), label(compressed),
                      cost, np.full(len(ids), 1. / len(ids)), dest + group * stream_stride))
    return tuple(np.concatenate(x) for x in zip(*parts))


def training(data, prior):
    f, fast, adjusted, cost, mass, _ = data
    unique, inverse = np.unique(f, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    m = np.bincount(inverse, weights=mass)
    labels = {}
    # A lower absolute loss on distant triggers can leave increasing logits.
    # Test a second target measuring only the margin above the incumbent.
    best = max(float(r["ipc_vs_neural_pct"]) for r in read(OUT/"screen.csv"))
    surplus = np.maximum(prior*(1+best/100.) - 1., 0.)
    relative = surplus / surplus.max() if np.any(surplus) else prior
    for name, benefit in (("fast", fast), ("compressed", adjusted),
                          ("throughput", adjusted * prior), ("margin", adjusted * relative)):
        val = benefit / np.maximum(cost, 1)
        val /= max(1., val.max())
        labels[name] = np.column_stack(
            [np.bincount(inverse, weights=v*mass)/m for v in val.T]).ravel()
    return expand(unique), np.repeat(m, len(ACTIONS)), labels


def trial(hp, train, val, prior):
    width, steps, lr, label, seed = hp
    x, mass, labels = train
    net = q.fit(x, labels[label], mass, width, np.random.default_rng(seed), steps, lr)
    f, fast, gain, costs, weights, dest = val
    logits = q.score(net, expand(f)).reshape(gain.shape)
    take = np.arange(len(f)), logits.argmax(axis=1)
    peak = logits[take]
    benefits = gain * prior
    total = np.zeros(int(dest.max()) + 1)
    np.maximum.at(total, dest.ravel(), (benefits * weights[:, None]).ravel())
    available = total.sum()
    best = (-1.,)
    for cut in np.append(q.cuts(peak), peak.max() + 1):
        use = peak >= cut
        total.fill(0.)
        target = dest[take][use]
        np.maximum.at(total, target, benefits[take][use] * weights[use])
        reads = costs[take][use] @ weights[use]
        score = 2*total.sum() / (available + reads)
        if (score, -reads) > best:
            best = score, -reads
            choice = ACTIONS[take[1][use]]
            result = dict(width=width, steps=steps, lr=lr, label=label, seed=seed,
                          cut=int(cut), score=score, queries=len(f), skips=int((~use).sum()),
                          duplicates=len(target)-len(np.unique(target)), **resources(width))
            for k in ACTIONS:
                result["lead_"+str(k)] = int((choice == k).sum())
    return result, net


def main(jobs):
    RAW.mkdir(exist_ok=True, parents=True)
    subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-Wextra",
                    ROOT / "analysis/lead_probe_data.cc", "-o", RAW/"observe"], check=True)
    scale, prior = training_scale()
    records = [events(n) for n in TRAIN]
    early = table(records, scale, False)
    train = training(early, prior)
    val = table(records, scale, True)
    effects = []
    for i, phase in enumerate(("train", "validation")):
        f, gain, compressed, cost, weights, dest = (early, val)[i]
        for j, k in enumerate(ACTIONS):
            effects.append(dict(phase=phase, lead=k, code=int(CODES[j]), queries=len(f),
                                scale=scale, throughput=prior[j], gain=gain[:, j].sum(),
                                compressed=compressed[:, j].sum(), reads=cost[:, j].sum()))
    online.write(OUT/"targets.csv", effects)
    settings = list(product(q.WIDTHS, (48, 128), (.01, .04), train[2], SEEDS))
    settings.extend(product(q.WIDTHS, (384,), (.04,), ("throughput", "margin"), SEEDS))
    by_shape = {}
    with ThreadPoolExecutor(jobs) as pool:
        for hp, result in zip(settings, pool.map(lambda spec: trial(spec, train, val, prior),
                                                 settings)):
            by_shape.setdefault(hp[:-1], []).append(result)

    def criterion(shape):
        scores = [r["score"] for r, net in by_shape[shape]]
        return mean(scores), -stdev(scores), -shape[1]

    # The early fits sometimes switch distance midstream and drop targets.
    # Try sharing a decision across periods of stable structure. Zero the
    # corresponding weights in the export. The live datapath cost stays fixed.
    by_shape = {("all", *k): v for k,v in by_shape.items()}
    for context, columns in (("layout", (5, 6, 10)), ("history", (1, 4, 5, 6, 10))):
        mask = np.zeros(11, dtype=np.int8)
        mask[list(columns)] = 1
        small = training((early[0]*mask, *early[1:]), prior)
        settings = list(product(q.WIDTHS, (128, 384), (.04,), ("throughput",), SEEDS))
        for hp in settings:
            row, net = trial(hp, small, (val[0]*mask, *val[1:]), prior)
            net[0][:-1] *= mask[:, None]
            by_shape.setdefault((context, *hp[:-1]), []).append((row, net))
    winner = max(by_shape, key=criterion)
    winners = [max((s for s in by_shape if s[1] == h), key=criterion) for h in q.WIDTHS]
    all_fits = []
    selected = []
    for key, vals in by_shape.items():
        for r, net in vals:
            r.update(context=key[0], chosen=int(key in winners), global_chosen=int(key == winner),
                     mean_score=criterion(key)[0], sd_score=-criterion(key)[1])
            all_fits.append(r)
            if key in winners:
                path = OUT / "models" / str(r["seed"]) / f"w{r['width']}.txt"
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text(q.pack(net, r["cut"]))
                selected.append(r)
    online.write(OUT/"fits.csv", all_fits)
    online.write(OUT/"chosen.csv", selected)
    print("Estimated time scale", scale, "recommended", winner, criterion(winner))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=3)
    main(parser.parse_args().jobs)
