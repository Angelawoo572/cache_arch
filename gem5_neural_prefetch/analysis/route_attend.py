"""Test A's address ranking under delayed handoff, shared labels and identical candidates."""

import argparse
import itertools
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache, partial
from statistics import mean, stdev

import numpy as np
from address_data import CFG, EARLY, LATER, SEEDS
from bitmap_a_fit import DEGREES, rewards
from brain_results import group, means
from local_data import BASE, BINS, LOG, prepare
from local_design import evaluate_scores, raw, sample
from route_attention import Shape, cost, export, score, train
from route_trials import OUT, WORK, freeze, write

REPORT = OUT / "attention"
TEMP = WORK / "attention"
KEYS = ("kind", "heads", "steps", "label", "lr", "epoch", "degree")
TERMS = (
    "decisions",
    "proposals",
    "useful",
    "targets",
    "reachable",
    "top_one",
    "original_miss_targets",
    "equal_delay",
    "equal_count",
    "reverse_count",
    "no_history",
    "permuted",
    "macs",
    "latency",
    "bytes",
)


def shapes():
    yield Shape("cnn", 0, 0)
    for t in (2, 4, 8):
        yield Shape("mean", 1, t)
        # Two fixed mixtures plus a linear readout are one static kernel.
        yield Shape("relative", 1, t)
        for h in (1, 2):
            yield Shape("attention", h, t)


def family(shape):
    return shape.kind + str(shape.heads) if shape.kind == "attention" else shape.kind


@lru_cache(maxsize=16)
def slack(w):
    return np.load(TEMP / (w + ".npy"))


@lru_cache(maxsize=16)
def history(w):
    z = raw(w)
    x = np.fromfile(LOG / w / (BASE["shape"] + "_hist.x"), "i1").reshape(len(z["x"]), -1, BINS + 3)
    assert x.shape[1] == 9 and np.array_equal(x[:, 0], z["x"][:, : BINS + 3])
    return x


def set_for(split, seed, label, shape, windows=None, delay=None):
    clocks = cost(shape)["latency"] if delay is None else delay
    assert clocks >= int(BASE["latency"])
    data = sample(split, seed, label, windows, lambda w: slack(w) >= clocks)
    pieces = []
    for w in LATER if split == 2 else EARLY:
        if windows is not None and w not in windows:
            continue
        values = history(w)[raw(w)["part"] == split]
        pieces.append(np.concatenate([values[:, :1], values[:, 9 - shape.steps :]], axis=1))
    x = np.concatenate(pieces)
    assert np.array_equal(x[:, 0], data[0][:, : BINS + 3])
    return x, data


def screen(job):
    shape, seed, label = job
    x, a = set_for(0, seed, label, shape)
    y = rewards(a[1], BASE["label"]).astype("f")
    u, b = set_for(1, seed, label, shape)
    records = []
    for lr in [float(BASE["lr"]) / 2, float(BASE["lr"])]:
        for ep, model in train(x, y, shape, seed, lr, CFG["stream_epochs"]):
            scores = score(u, model)
            assert scores.dtype == np.int32 and scores.shape == (len(u), BINS)
            for degree in DEGREES:
                m = evaluate_scores(b, scores, degree)
                records.append(
                    dict(
                        family=family(shape),
                        **asdict(shape),
                        seed=seed,
                        label=label,
                        lr=lr,
                        epoch=ep,
                        degree=degree,
                        **cost(shape),
                        **m,
                    )
                )
    print(family(shape), shape.steps, seed, label, len(records), flush=True)
    return records


def select(rows):
    ranking = []
    for values, items in group(rows, *KEYS).items():
        assert sorted(x["seed"] for x in items) == sorted(SEEDS)
        out = {"family": items[0]["family"], **dict(zip(KEYS, values, strict=True))}
        for name in (
            "targets",
            "proposals",
            "reachable",
            "top_one",
            "macs",
            "ii",
            "latency",
            "bytes",
        ):
            v = [int(x[name]) for x in items]
            out[name] = mean(v)
            out[name + "_sd"] = stdev(v)
        ranking.append(out)
    ranking.sort(key=lambda r: (-r["targets"], r["proposals"], r["macs"], r["bytes"], r["epoch"]))
    write(REPORT / "ranking.csv", ranking)
    best = {}
    for r in ranking:
        best.setdefault(r["family"], {k: r[k] for k in KEYS})
    freeze(
        REPORT / "choice.json",
        {
            "families": best,
            "attention": next(r["family"] for r in ranking if r["kind"] == "attention"),
            "winner": ranking[0]["family"],
        },
    )
    return [r for r in rows if all(r[k] == v for k, v in best[r["family"]].items())]


def fixed(dataset, scores, degree, limit, reverse=False):
    valid = dataset[-1]
    order = np.argsort(-scores, axis=1, kind="stable")[:, :degree]
    allowed = np.zeros_like(valid)
    np.put_along_axis(allowed, order, True, axis=1)
    flat = np.flatnonzero(allowed & valid)
    assert len(flat) >= limit
    row = flat // BINS
    indices = np.lexsort((-row if reverse else row, -scores.ravel()[flat]))
    selected = np.zeros_like(valid)
    selected.ravel()[flat[indices[:limit]]] = True
    q, k, t, _ = dataset[2].T
    return len(np.unique(t[selected[q, k]]))


def check(model, shape, path, u):
    export(path, model)
    assert u.shape[1:] == (1 + shape.steps, 11)
    out = subprocess.check_output([TEMP / "attention_check", path], input=u.tobytes())
    assert np.array_equal(np.frombuffer(out, "<i4").reshape(-1, BINS), score(u, model))


def test_seed(job):
    selected, seed = job
    rows = [r for r in selected if r["seed"] == seed]
    result = []
    delay = max(r["latency"] for r in rows)
    for r in rows:
        shape = Shape(r["kind"], r["heads"], r["steps"])
        x, a = set_for(0, seed, r["label"], shape)
        y = rewards(a[1], BASE["label"]).astype("f")
        ((_, model),) = train(x, y, shape, seed, r["lr"], [r["epoch"]])
        u, dev = set_for(1, seed, r["label"], shape)
        assert evaluate_scores(dev, score(u, model), r["degree"])["cut"] == r["cut"]
        img = REPORT / "models" / f"{r['family']}_{seed}.txt"
        check(model, shape, img, u)
        for w in LATER:
            h, d = set_for(2, seed, r["label"], shape, [w])
            _, common = set_for(2, seed, r["label"], shape, [w], delay)
            pred = score(h, model)
            assert np.array_equal(
                pred,
                np.frombuffer(
                    subprocess.check_output([TEMP / "attention_check", img], input=h.tobytes()),
                    "<i4",
                ).reshape(-1, BINS),
            )

            def targets(seq):
                return evaluate_scores(d, score(seq, model), r["degree"], r["cut"])["targets"]

            zero = h.copy()
            zero[:, 1:] = 0
            mix = h.copy()
            # Shuffle whole histories between events. The current event stays fixed.
            mix[:, 1:] = np.random.default_rng(seed).permutation(mix[:, 1:], axis=0)
            record = {k: r[k] for k in (*KEYS, "family", "seed", "macs", "ii", "latency", "bytes")}
            record.update(
                window=w,
                **evaluate_scores(d, pred, r["degree"], r["cut"]),
                equal_delay=evaluate_scores(common, pred, r["degree"], r["cut"])["targets"],
                no_history=targets(zero),
                permuted=targets(mix),
            )
            result.append((record, d, pred))
    for w in LATER:
        # Oracle allocation diagnostic only. Every candidate may use the same
        # maximum degree and the CNN's per-window count, including zero.
        group0 = [t for t in result if t[0]["window"] == w]
        (budget,) = [r["proposals"] for r, _, _ in group0 if r["family"] == "cnn"]
        for r, d, p in group0:
            r["budget"] = budget
            r["equal_count"] = fixed(d, p, max(DEGREES), budget)
            r["reverse_count"] = fixed(d, p, max(DEGREES), budget, True)
    return [r for r, _, _ in result]


def report(rows):
    write(REPORT / "windows_by_seed.csv", rows)
    summary = []
    for (family0, s), by_seed in group(rows, "family", "seed").items():
        for group0, subset in [
            ("all", by_seed),
            ("no_pr", [r for r in by_seed if "_pr_" not in r["window"]]),
            ("no_bfs", [r for r in by_seed if "_bfs_" not in r["window"]]),
        ]:
            records = {k: sum(r[k] for r in subset) for k in TERMS}
            for k in ("macs", "latency", "bytes"):
                records[k] = subset[0][k]
            summary.append(dict(family=family0, seed=s, window=group0, **records))
    write(REPORT / "seeds.csv", summary)
    write(REPORT / "summary.csv", list(means(summary + rows, ["family", "window"], list(TERMS))))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--prepare", action="store_true")
    opt = cli.parse_args()
    TEMP.mkdir(parents=True, exist_ok=True)
    (REPORT / "models").mkdir(parents=True, exist_ok=True)
    if opt.prepare:
        with ProcessPoolExecutor(opt.jobs) as pool:
            list(pool.map(partial(prepare, deadlines=TEMP), EARLY + LATER))
        return
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O3",
            "analysis/route_attention_check.cc",
            "-o",
            TEMP / "attention_check",
        ],
        check=True,
    )
    tasks = list(itertools.product(shapes(), SEEDS, ("fast", "residual")))
    with ProcessPoolExecutor(opt.jobs) as pool:
        screen_rows = [r for job in pool.map(screen, tasks) for r in job]
        write(REPORT / "screen.csv", screen_rows)
        selected = select(screen_rows)
        write(REPORT / "selected.csv", selected)
    with ProcessPoolExecutor(opt.jobs) as pool:
        rows = [r for batch in pool.map(test_seed, [(selected, s) for s in SEEDS]) for r in batch]
    report(rows)


if __name__ == "__main__":
    main()
