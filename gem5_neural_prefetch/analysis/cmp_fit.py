"""Rank compact subtree entries from one tree's chronological splits.

Input columns are the decision ID, count, four utility labels and a 4 x 14
snapshot of published nibbles. Only the nibbles enter the network. Train on
the first 60% of searches, select on the next 20%, and open the last fifth
only after choosing each family's settings.

Each model sees the same candidates and target definition. Ties in the
integer logits pick the first candidate by eight-bit modular age. Utility counts timely
pivots under the label's replay assumptions. Only gem5 measures IPC.
"""
import argparse
import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np

import qfield
import retain_export
import retain_nets
from path_encoders import _pass as mlp_pass

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/brain/compact"
OUT = ROOT / "measurement/brain/compact"
KINDS = ("mlp", "cross", "cross2")
LABELS = ("balanced", "contrast")


def read(split):
    rows = np.loadtxt(RAW / (split + ".csv"), delimiter=",", dtype=np.int64, ndmin=2)
    assert rows.shape[1] == 62 and len(rows)
    assert len(np.unique(rows[:, 0])) == len(rows)
    count = rows[:, 1]
    utility = rows[:, 2:6]
    x = rows[:, 6:].reshape(-1, 4, 14)
    valid = np.arange(4) < count[:, None]
    assert np.all((count >= 2) & (count <= 4))
    assert np.all(utility >= 0) and np.all(utility[~valid] == 0)
    assert np.all((x >= 0) & (x <= 15))
    assert np.array_equal(valid, np.any(x != 0, axis=2))
    assert np.all((x[:, :, :6] == x[:, :1, :6]) | ~valid[:, :, None])
    best = utility.max(axis=1)
    worst = np.where(valid, utility, best[:, None]).min(axis=1)
    return dict(x=x.astype(np.uint8), n=count, valid=valid, utility=utility,
                best=best, worst=worst, disc=best > worst)


def supervision(data, label):
    # Equal mass per decision within each stratum, then divide by fanout.
    y = data["utility"].astype(np.float32)
    disc = data["disc"]
    assert np.any(disc), "No training query offers two different utilities"
    if label == "contrast":
        # Drop decisions without a preference. Scale utility above the
        # worst choice on this query. Any optimal choice gets full credit.
        y -= data["worst"][:, None]
        p = disc.astype(float)
    else:
        # Keep equally good alternatives and all-zero rows. Assign half
        # the probability to queries for which ranking changes utility.
        strata = disc.astype(int)
        p = 1.0 / np.bincount(strata)[strata]
    y[~data["valid"]] = 0
    y /= np.maximum(1, y.max(axis=1, keepdims=True))
    return y, p / p.sum()


def fit(kind, label, h, steps, rate, seed):
    x = TRAIN["x"]
    y, p = TARGETS[label]
    # Reuse initialization, gradients and export from the field study.
    net = retain_nets.train(kind, h, x[:1], y[:1], TRAIN["valid"][:1], seed, 0, rate)
    backward = mlp_pass if kind == "mlp" else retain_nets._pass
    params = net.params
    m, v = [{k: np.zeros_like(a) for k, a in params.items()} for _ in range(2)]
    rng = np.random.default_rng(seed)
    draws = rng.choice(len(x), size=(steps, qfield.BATCH), p=p)
    for i, ids in enumerate(draws, 1):
        valid = TRAIN["valid"][ids]
        mass = (valid / (TRAIN["n"][ids, None] * len(ids))).astype(np.float32)
        inputs = x[ids].astype(np.float32) / 15
        grads = backward(kind, params, inputs, valid, labels=y[ids], weight=mass)
        for k, w in params.items():
            m[k] = .9 * m[k] + .1 * grads[k]
            v[k] = .999 * v[k] + .001 * grads[k]**2
            w -= rate * (m[k] / (1 - .9**i)) / (np.sqrt(v[k] / (1 - .999**i)) + 1.e-8)
    return net


def metrics(data, logits):
    utility, best = data["utility"], data["best"]
    disc = data["disc"]
    ids = np.arange(len(best))
    pick = logits.argmax(axis=1)
    assert np.all(pick < data["n"])
    got = utility[ids, pick]
    first = utility[:, 0]
    ties = (logits == logits.max(axis=1, keepdims=True)).sum(axis=1) > 1
    # Nibble six stores half-depth. Twice the stored value gives the
    # lower end of the depth bin, capped at 30.
    depth = data["x"][ids, pick, 6] * 2

    def avg(x):
        return float(x.mean()) if x.size else ""

    def fraction(mask):
        return avg(got[mask] / best[mask])

    return dict(rows=len(ids), positive=int((best > 0).sum()), discriminating=int(disc.sum()),
                ties=int(ties.sum()), useful=int((got > 0).sum()),
                utility=int(got.sum()), oracle=int(best.sum()), newest=int(first.sum()),
                top1=avg(got == best), mean_fraction=fraction(best > 0), mean_depth=avg(depth),
                disc_top1=avg(got[disc] == best[disc]), disc_mean_fraction=fraction(disc),
                disc_utility=int(got[disc].sum()), disc_oracle=int(best[disc].sum()),
                disc_newest=int(first[disc].sum()), disc_ties=int(ties[disc].sum()),
                disc_changed=int((pick[disc] != 0).sum()), disc_mean_depth=avg(depth[disc]),
                improved=int((got > first).sum()), worsened=int((got < first).sum()))


def trial(job):
    kind, label, h, steps, rate, seed = job
    net = fit(*job)
    row = dict(kind=kind, label=label, hidden=h, steps=steps, lr=rate, seed=seed,
               train_rows=len(TRAIN["n"]), train_discriminating=int(TRAIN["disc"].sum()),
               batch=qfield.BATCH)
    row.update(metrics(VALID, qfield.score(net, VALID["x"])))
    for n in range(1, 5):
        cost = retain_export.cost(kind, h, n)
        row[f"macs_{n}"] = cost["macs"]
        row[f"cycles_{n}"] = cost["cycles"]
    row.update({k: cost[k] for k in ("image_bytes", "state_bytes", "parameters")})
    assert row["parameters"] == sum(w.size for w in net.params.values())
    return row, net


def write(filename, rows):
    with (OUT / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def preference(row):
    # A selector can win many cheap decisions yet lose more useful pivots.
    return (row["fit_mean"], -row["cycles_4"], -row["macs_4"],
            -row["image_bytes"], -row["steps"])


def main(jobs, exe):
    global TRAIN, VALID, TARGETS
    TRAIN, VALID = read("train"), read("valid")
    TARGETS = {label: supervision(TRAIN, label) for label in LABELS}
    OUT.mkdir(parents=True, exist_ok=True)
    grid = product(LABELS, qfield.WIDTHS, qfield.STEPS, qfield.RATES, qfield.SEEDS)
    tasks = [(kind, *params) for params in grid for kind in KINDS]
    print("Training", len(TRAIN["x"]), "validation", len(VALID["x"]), flush=True)
    groups = {}
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork")) as workers:
        for i, pair in enumerate(workers.map(trial, tasks), 1):
            groups.setdefault(tasks[i-1][:-1], []).append(pair)
            if i % 60 == 0:
                print(i, "/", len(tasks), "fits", flush=True)
    for group in groups.values():
        totals = [row["utility"] for row, _ in group]
        assert len(totals) == len(qfield.SEEDS)
        for row, _ in group:
            row.update(fit_mean=mean(totals), fit_sd=stdev(totals))
    winners = {}
    for kind in KINDS:
        keys = [key for key in groups if key[0] == kind]
        choice = max(keys, key=lambda k: preference(groups[k][0][0]))
        winners[kind] = choice
        print("Selected", choice, "mean validation utility",
              groups[choice][0][0]["fit_mean"], flush=True)
    detail = []
    for key, group in groups.items():
        for row, _ in group:
            row["chosen"] = int(key == winners[row["kind"]])
            detail.append(row)
    write("rank_fit.csv", detail)

    # Verify every exported integer logit with the C++ kernel. Only now
    # open the final fifth of the original tree for a diagnostic reading.
    test = read("test")
    check = np.concatenate((VALID["x"], test["x"]))
    selected, diagnostics = [], []
    for choice in winners.values():
        for row, net in groups[choice]:
            dest = OUT / "models" / str(row["seed"])
            dest.mkdir(parents=True, exist_ok=True)
            logits = qfield.parity(exe, dest / (row["kind"] + ".txt"), net, check)
            n = len(VALID["x"])
            assert metrics(VALID, logits[:n])["utility"] == row["utility"]
            selected.append(dict(**row, checked=n * 4))
            result = dict(row)
            result.update(metrics(test, logits[n:]), checked=(len(check) - n) * 4)
            diagnostics.append(result)
    write("rank_selected.csv", selected)
    write("rank_test.csv", diagnostics)
    print(sum(r["checked"] for r in selected + diagnostics),
          "validation and diagnostic logits matched", flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--jobs", type=int, default=6)
    args.add_argument("--exe", type=Path, default=RAW / "check")
    opts = args.parse_args()
    main(opts.jobs, opts.exe.resolve())
