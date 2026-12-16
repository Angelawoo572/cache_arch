"""Train one local and one shared per-edge MLP. Sweep on early suffixes only."""

import argparse
import itertools
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, stdev

import numpy as np
from address_data import EARLY, SEEDS
from brain_c_fit import credit, encode
from brain_c_train import pr
from brain_results import group
from list_gate import cutoffs
from list_trials import freeze
from route_data import ROWS
from route_trials import OUT, PAIR, ROOT, WORK, write

BASE = json.loads((ROOT / "c/selected.json").read_text())
MODELS = OUT / "models"
# Shadow trials suppress local packets, so the local success fraction (13)
# is unobserved. It cannot be fitted and is omitted from every input group.
LOCAL = [i for i in range(16) if i != 13]
CHILD = list(range(16))
INPUTS = {
    "local": {
        "current": [0, 1, 2, 3, 4, 5, 6, 7, 8, 15],
        "spatial": [2, 3, 9, 10, 11, 12, 14, 15],
        "no_source": [i for i in LOCAL if i != 9],
        "no_time": [i for i in LOCAL if i not in (2, 3, 4)],
        "all": LOCAL,
    },
    "child": {
        "producer": list(range(7)),
        "consumer": [7, 8, 9, 10, 11, 12, 13, 14, 15],
        "no_source": [i for i in CHILD if i != 7],
        "no_time": [i for i in CHILD if i not in (1, 2, 8, 9, 14, 15)],
        "all": CHILD,
    },
}
# Prices use the previous calibration family around the live winner.
PRICES = dict(zip(("low", "middle", "high"), [float(PAIR["price"]) * k for k in (1, 2, 4)]))
HIDDEN = (2, 4, 8)
EPOCHS = (BASE["epochs"] // 2, BASE["epochs"])
LEARNING = (BASE["lr"] / 2, BASE["lr"])
KEYS = ("head", "features", "label", "hidden", "lr", "epochs")
LANES = 32


def sample():
    # The complete state and label construction precede statistical sampling.
    # Use one common calibration sample and a source of training positions per program.
    rng = np.random.default_rng(SEEDS[0])
    out = []
    for n, w in enumerate(EARLY):
        rows = np.memmap(WORK / (w + ".targets"), ROWS, "r")
        for head in INPUTS:
            valid = rows["lane"] > 0 if head == "child" else rows["lane"] == 0
            for split in (0, 1):
                candidates = np.flatnonzero(valid & (rows["split"] == split))
                if not len(candidates):
                    continue
                # Use listed consumers for validation and allow singles for training.
                if split and head == "child":
                    candidates = candidates[rows["multi"][candidates] != 0]
                base = rng.choice(candidates, min(len(candidates), 16384), replace=False)
                indices = [base]
                if not split:
                    for k in ("target", "possible"):
                        pos = candidates[rows[k][candidates] > 0]
                        indices.append(rng.choice(pos, min(len(pos), 4096), replace=False))
                    if head == "child":
                        multi = candidates[rows["multi"][candidates] != 0]
                        indices.append(rng.choice(multi, min(len(multi), 8192), replace=False))
                take = np.unique(np.concatenate(indices))
                part = rows[take].copy()
                for k in ("target", "possible"):
                    assert part[k].max(initial=0) < 1 << 28
                    part[k][part[k] > 0] += n << 28
                np.save(WORK / f"{head}_{n}_{split}.npy", part)
                out.append(
                    {
                        "head": head,
                        "window": w,
                        "split": split,
                        "available": len(candidates),
                        "rows": len(take),
                        "target": int((part["target"] > 0).sum()),
                        "possible": int((part["possible"] > 0).sum()),
                    }
                )
    write(OUT / "sample.csv", out)


def data(head, split, omit=""):
    return np.concatenate(
        [
            np.load(WORK / f"{head}_{n}_{split}.npy")
            for n, w in enumerate(EARLY)
            if w.split("_")[1] != omit and (WORK / f"{head}_{n}_{split}.npy").is_file()
        ]
    )


def resources(n, h):
    interval = (n * h + LANES - 1) // LANES + (h + LANES - 1) // LANES
    macs = (n + 1) * h
    size = macs + 4 * (h + 1) + (4 * n + 7) // 8 + 1 + 4
    return {"macs": macs, "ii": interval, "latency": interval + 3, "model_bytes": size}


def train(rows, seed, indices, label, h, lr, epochs):
    rng = np.random.default_rng(seed)
    z = rows[label]
    positive = z > 0
    assert positive.any() and not positive.all()
    weights = np.where(positive, credit(z), 1.0).astype("f")
    for mask in (positive, ~positive):
        weights[mask] *= len(rows) / (2 * weights[mask].sum())
    x = rows["x"][:, indices].astype("f").copy(order="C") / 32
    y = positive.astype("f")
    w = (rng.normal(0, np.sqrt(2 / len(indices)), (len(indices), h))).astype("f")
    b = np.full(h, 0.1, "f")
    v = rng.normal(0, np.sqrt(2 / h), h).astype("f")
    d = np.zeros(1, "f")
    params = (w, b, v, d)
    m = [np.zeros_like(p) for p in params]
    u = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(1, max(epochs) + 1):
        order = rng.permutation(len(rows))
        for i in range(0, len(rows), 1024):
            ix = order[i : i + 1024]
            a = x[ix]
            hidden = np.clip(a @ w + b, 0, 127 / 32)
            pred = 1 / (1 + np.exp(-np.clip(hidden @ v + d, -30, 30)))
            dz = (pred - y[ix]) * weights[ix] / len(ix)
            dh = (dz[:, None] * v) * ((hidden > 0) & (hidden < 127 / 32))
            t += 1
            alpha = lr * np.sqrt(1 - 0.999**t) / (1 - 0.9**t)
            for p, grad, mt, vt in zip(
                params, (a.T @ dh, dh.sum(0), hidden.T @ dz, dz.sum()), m, u
            ):
                mt *= 0.9
                mt += 0.1 * grad
                vt *= 0.999
                vt += 0.001 * grad * grad
                p -= alpha * mt / (np.sqrt(vt) + 1e-8)
        if epoch in epochs:
            yield epoch, encode(w, b, v, d)


def score(rows, indices, q):
    w, b, v, d, shift = q
    x = rows["x"][:, indices].astype("i4")
    y = np.clip((x @ w + b + (1 << (shift - 1))) >> shift, 0, 127)
    return y @ v + d


def export(name, indices, q, cut, test, logits):
    w, b, v, d, shift = q
    cost = resources(len(indices), len(b))
    with name.open("w") as f:
        print("route1", len(indices), len(b), shift, cost["ii"], cost["latency"], cut, file=f)
        print(*indices, file=f)
        np.savetxt(f, np.c_[b, w.T], fmt="%d")
        print(int(d[0]), *v, file=f)
    check = subprocess.check_output([WORK / "check", name], input=test["x"].tobytes())
    assert np.array_equal(np.frombuffer(check, "<i4"), logits)


def metrics(rows, s):
    ids = rows["target"]
    permit = np.ones(len(s), bool)
    cuts = cutoffs(s, permit, ids, permit)
    total = len(np.unique(ids[ids > 0]))
    out = {"ap": float(pr(ids > 0, s)), "targets": total, "eligible": len(s)}
    for name, price in PRICES.items():
        take = s >= cuts[price]
        got = len(np.unique(ids[take & (ids > 0)]))
        out[name + "_cut"] = cuts[price]
        out[name + "_reach"] = got
        out[name + "_admit"] = int(take.sum())
        out[name + "_gain"] = got / total - price * take.mean()
    return out


def sweep(job):
    head, seed, features = job
    tr, dev = data(head, 0), data(head, 1)
    indices = INPUTS[head][features]
    records = []
    for target, h, lr in itertools.product(("target", "possible"), HIDDEN, LEARNING):
        for ep, model in train(tr, seed, indices, target, h, lr, EPOCHS):
            logits = score(dev, indices, model)
            records.append(
                dict(
                    head=head,
                    features=features,
                    label=target,
                    hidden=h,
                    lr=lr,
                    epochs=ep,
                    seed=seed,
                    **resources(len(indices), h),
                    **metrics(dev, logits),
                )
            )
    print(head, seed, features, len(records), flush=True)
    return records


def emit(job):
    head, seed, conf = job
    tr, dev = data(head, 0), data(head, 1)
    ix = INPUTS[head][conf["features"]]
    (result,) = train(tr, seed, ix, conf["label"], conf["hidden"], conf["lr"], [conf["epochs"]])
    scores = score(dev, ix, result[1])
    measured = metrics(dev, scores)
    export(MODELS / f"{head}_{seed}.txt", ix, result[1], measured["middle_cut"], dev, scores)
    return head, str(seed), {p: measured[p + "_cut"] for p in PRICES}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=5)
    opt = cli.parse_args()
    MODELS.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Werror",
            "analysis/route_check.cc",
            "-o",
            WORK / "check",
        ],
        check=True,
    )
    sample()
    ranks = []
    jobs = [
        (head, seed, feats) for head, opts in INPUTS.items() for feats in opts for seed in SEEDS
    ]
    with ProcessPoolExecutor(opt.jobs) as pool:
        results = [r for batch in pool.map(sweep, jobs) for r in batch]
        write(OUT / "sweep.csv", results)
        for key, runs in group(results, *KEYS).items():
            metrics0 = dict(zip(KEYS, key))
            for m in [
                "ap",
                "macs",
                "model_bytes",
                "latency",
                "middle_gain",
                "middle_reach",
                "middle_admit",
            ]:
                values = [float(r[m]) for r in runs]
                metrics0[m] = mean(values)
                metrics0[m + "_sd"] = stdev(values)
            ranks.append(metrics0)
        ranks.sort(key=lambda r: (-r["middle_gain"], -r["ap"], r["macs"], r["epochs"]))
        write(OUT / "ranking.csv", ranks)
        config = {
            head: {k: next(r[k] for r in ranks if r["head"] == head) for k in KEYS}
            for head in INPUTS
        }
        freeze(OUT / "architecture.json", config)
        cuts = {head: {} for head in (*INPUTS, "rule")}
        rule = data("child", 1)
        rule_score = metrics(rule, rule["x"][:, 10].astype("i4"))
        for key, s, thresholds in pool.map(
            emit, [(a, s, config[a]) for a in INPUTS for s in SEEDS]
        ):
            cuts[key][s] = thresholds
            cuts["rule"][s] = {p: rule_score[p + "_cut"] for p in PRICES}
            assert all(
                only[p + "_cut"] == thresholds[p]
                for only in results
                if str(only["seed"]) == s and all(only[k] == v for k, v in config[key].items())
                for p in PRICES
            )
        freeze(OUT / "cuts.json", cuts)
        write(OUT / "rule.csv", [rule_score])


if __name__ == "__main__":
    main()
