"""Choose one verified shortcut per query using six retirement-time features.

Fit only on the first 60% of the original tree's queries. For each split the
bucket table starts empty. The target is the next query in the same bucket
and detector epoch within that split. Missing next queries are censored.
The "direct" label credits its own residual load. Both labels are also
tested with inverse class-frequency weights after an initial unbalanced sweep. "path" also credits the
first reachable residual up to three children farther, at 1/(1+hops).
That training signal assumes the correct next fields and charges observed
pivot service and a five-cycle handoff at each step (3 to issue the pointer read,
2 to start its child, ideal same-line read). Selection for both labels
counts unique directly timely residual loads on the next queries.

Run on the prepared host after bst_measure.py with
    python -B analysis/bst_fit.py --jobs 4
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from statistics import mean, stdev

import numpy as np

from bst_capture import OUT, SEEDS, online
from bst_measure import load
from temporal_fit import fit, pack, score

SIZES = (32, 128, 512, 1024)
LABELS = ("direct", "path", "direct_balanced", "path_balanced")
WIDTHS = (2, 4, 8)
READ = 3   # snapshot, table access, interval comparison
FORM = 2   # feature formation before the integer scoring path
POWERS = np.uint64(1) << np.arange(64, dtype=np.uint64)


def bits(x):
    # uint64 integer comparisons preserve the high bits even near powers of two.
    return np.searchsorted(POWERS, x.astype(np.uint64), side="right")


def features(a, index):
    delta = a["compare"][index].astype("i8") - a["compare"][a["first"][index]].astype("i8")
    assert np.all(delta >= 0)
    return np.minimum(np.column_stack((
        a["depth"][index] // 2, a["scale"][index],
        64 - bits(a["lo"][index] ^ a["hi"][index]),
        bits(delta), a["memory"][index], bits(a["service"][index]))), 15).astype(np.uint8)


def latency(width):
    # Matches successor::Mlp::latency(1) with 32 MAC lanes.
    return (6 * width + 31) // 32 + (width + 31) // 32 + 3


def examples(a, start, stop, rows):
    """Pair each committed path with its next use. Never join across splits."""
    roots = a["root"][start:stop]
    begin = int(roots[0])
    end = int(a["root"][stop]) if stop < len(a["root"]) else len(a["qid"])
    ids = np.arange(begin, end)
    q = a["qid"][ids].astype(int) - 1 - start
    assert np.all((q >= 0) & (q < len(roots)))
    epoch = a["epoch"][roots]
    key_bits = a["key"][roots] ^ a["flip"][roots]
    bucket = key_bits >> (64 - (rows.bit_length() - 1))
    # The stable sort preserves time within each stream generation and bucket.
    order = np.lexsort((bucket, epoch))
    prev, later = order[:-1], order[1:]
    pair = (bucket[prev] == bucket[later]) & (epoch[prev] == epoch[later])
    next_query = np.full(len(roots), -1)
    next_query[prev[pair]] = later[pair]
    stable = np.r_[False, epoch[1:] == epoch[:-1]]
    valid = ((a["depth"][ids] > 0) & (a["support"][ids] > 0)
             & stable[q] & (next_query[q] >= 0) & (a["epoch"][ids] == epoch[q]))
    src = ids[valid]
    source = q[valid]
    future = next_query[source]
    first = roots[future]
    assert np.all((source < future) & (first < end))
    assert np.all(src < first)
    # Search all actual visits in the next query, without requiring a fixed
    # depth or any knowledge of the tree's links or node offsets.
    line = a["addr"][ids] >> 6
    visits = {(int(i), int(v)): int(j) for i, v, j in zip(q, line, ids)}
    dest = np.fromiter((visits.get((int(i), int(v)), -1)
                        for i, v in zip(future, line[valid])), dtype=int, count=len(src))
    key = a["key"][first] ^ a["flip"][src]
    hit = ((a["lo"][src] <= key) & (key <= a["hi"][src]) & (dest >= 0)
           & (a["support"][first] > 0))
    launch = a["compare"][first].astype("i8")
    arrival = launch + READ
    credit = np.zeros(len(src))
    # A later hop cannot carry credit across a query or split boundary.
    live = hit.copy()
    for hop in range(4):
        pos = np.clip(dest + hop, begin, end - 1)
        live &= (dest + hop < end) & (a["qid"][pos] == a["qid"][first])
        service = a["service"][pos]
        live &= service > 0
        timely = live & a["residual"][pos] & (arrival <= a["deadline"][pos])
        credit[timely & (credit == 0)] = 1 / (1 + hop)
        arrival += service + 3 + 2
    # Identical tokens share a logit. The query ID and role of the next key
    # are supervision and never enter the feature array.
    x, inv = np.unique(features(a, src), axis=0, return_inverse=True)
    group, offsets = np.unique(source, return_index=True)
    assert len(np.unique(next_query[group])) == len(group)
    return dict(x=x, inv=inv.reshape(-1), dest=dest, hit=hit, credit=credit,
                slack=launch - a["compare"][src].astype("i8"),
                offsets=offsets, size=np.diff(np.r_[offsets, len(src)]),
                depth=a["depth"][src], queries=len(roots), candidates=len(src))


def labels(data, width):
    # A write must have been published strictly before this lookup.
    return data["credit"] * (data["slack"] > FORM + latency(width))


def evaluate(net, data):
    # A streaming argmax replaces a tie. The highest index is the last edge.
    width = len(net[1])
    ready = data["slack"] > FORM + latency(width)
    scores = score(net, data["x"])[data["inv"]]
    scores[~ready] = np.iinfo(scores.dtype).min
    offsets = data["offsets"]
    best = np.maximum.reduceat(scores, offsets)
    take = scores == np.repeat(best, data["size"])
    pick = np.maximum.reduceat(np.where(take, np.arange(len(take)), -1), offsets)
    assert np.all(pick >= 0) and np.array_equal(scores[pick], best)
    pick = pick[ready[pick]]
    credit = data["credit"][pick]
    direct = data["dest"][pick][credit == 1]
    assert np.all(direct >= 0) and len(np.unique(direct)) == len(direct)
    return dict(queries=data["queries"], decisions=len(offsets), published=len(pick),
                matches=int(data["hit"][pick].sum()), useful=len(direct),
                path_useful=int((credit > 0).sum()), mean_depth=float(data["depth"][pick].mean()))


def settings(row):
    return row["label"], row["width"], row["steps"], row["lr"]


def select_size(rows):
    a, _ = load("tree")
    n = len(a["root"])
    c1, c2 = n * 3 // 5, n * 4 // 5
    train = examples(a, 0, c1, rows)
    val = examples(a, c1, c2, rows)
    inv = train["inv"]
    counts = np.bincount(inv).astype(float)
    records, groups, models = [], [], {}
    for label, width in product(LABELS, WIDTHS):
        y = labels(train, width)
        if label.startswith("direct"):
            y = (y == 1).astype(float)
        # Full-batch BCE with the empirical mean and multiplicity is exactly
        # the same objective as scoring each occurrence independently.
        rate = np.bincount(inv, weights=y) / counts
        mass = counts
        if label.endswith("_balanced") and y.sum():
            # Weight positive and negative BCE terms to equal total mass.
            weight = (len(y)-y.sum())/y.sum()
            norm = 1-rate+rate*weight
            mass = counts*norm
            rate = rate*weight/norm
        for steps, lr in product((48, 128), (.01, .04)):
            group = []
            for seed in SEEDS:
                net = fit(train["x"], rate, mass, width, np.random.default_rng(seed), steps, lr)
                r = dict(rows=rows, label=label, width=width, steps=steps, lr=lr, seed=seed,
                         macs=7*width, cycles=latency(width), write_cycles=FORM + latency(width),
                         train_queries=c1, train_cases=len(inv), distinct=len(counts),
                         train_positive=int(np.count_nonzero(y)))
                r.update(("val_" + k, v) for k, v in evaluate(net, val).items())
                group.append(r)
                models[settings(r), seed] = net
            useful = [r["val_useful"] for r in group]
            for r in group:
                r.update(mean_useful=mean(useful), sd_useful=stdev(useful))
            groups.append(group)
            records.extend(group)
    winners = max(groups, key=lambda g: preference(g[0]))
    for r in records:
        r["chosen"] = int(settings(r) == settings(winners[0]))
    return records, [models[settings(r), r["seed"]] for r in winners]


def preference(r):
    # Raw validation hits on the same future queries, then cost on ties.
    return r["mean_useful"], -r["rows"], -r["width"], -r["steps"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as workers:
        results = list(workers.map(select_size, SIZES))
    fits = [r for records, _ in results for r in records]
    best = max((r for r in fits if r["chosen"]), key=preference)
    for r in fits:
        r["global_chosen"] = int(r["chosen"] and r["rows"] == best["rows"])
    online.write(OUT / "fit.csv", fits)

    # The internal diagnostic split is never used by the selection code.
    a, _ = load("tree")
    n = len(a["root"])
    selected = []
    for rows, (records, nets) in zip(SIZES, results):
        test = examples(a, n * 4 // 5, n, rows)
        chosen = [r for r in records if r["chosen"]]
        assert len(chosen) == len(nets) == len(SEEDS)
        for r, net in zip(chosen, nets):
            image = OUT / "models" / str(r["seed"]) / f"b{rows}.txt"
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_text(pack(net, 0))
            result = r.copy()
            result.update(("test_" + k, v) for k, v in evaluate(net, test).items())
            selected.append(result)
        print(rows, settings(chosen[0]), "validation", chosen[0]["mean_useful"],
              "diagnostic", mean(r["test_useful"] for r in selected[-len(chosen):]), flush=True)
    online.write(OUT / "selected.csv", selected)


if __name__ == "__main__":
    main()
