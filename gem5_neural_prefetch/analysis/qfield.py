"""Fit and export Query A's pointer-field predictors.

Each observation contains only the candidates published when the query was
made. Columns are group, target index, count and four 14-nibble tokens.
Groups balance the offline objective. They never enter the learned function.
A field's label is whether the actual next pointer came from that word.

The six designs share the integer kernels of the previous path study.
Trained field images are independent of the hop, admission and B images.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean, stdev
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import path_encoders as enc
import retain_export
import retain_graph
import retain_nets
import retain_sequence

STUDY = Path(__file__).resolve().parents[1]
RAW = STUDY/"raw/brain/query"
OUT = STUDY/"measurement/brain/query"
FAMILIES = ("cross", "cross2", "attention1", "attention2", "encdec", "mlp")
SEEDS = (811, 1627, 3203, 6419, 12829)
# Same width, optimization steps and rate grid as the previous ranker.
WIDTHS = (2, 4, 8)
STEPS = (48, 128)
RATES = (.01, .04)
MODULE = {k: m for m in (retain_export, retain_sequence, retain_graph) for k in m.KINDS}
# A minibatch limits training memory. Every fit sees the same sequence of
# balanced example draws for a given seed, independently of network shape.
BATCH = 512
# Mask selector chunks and fixed-bit counts along with every per-field
# comparison involving the current value. Leave layout and history intact.
QUERY = (2, 3, 4, 9, 10, 11, 13)


def read_data(path):
    with path.open() as f:
        first = f.readline().split(",")[0].strip()
    skip = int(not first.lstrip("-").isdigit())
    rows = np.loadtxt(path, delimiter=",", skiprows=skip, ndmin=2, dtype=np.int32)
    assert rows.shape[1] == 3+4*14 and len(rows)
    g, target, n = rows[:, :3].T
    x = rows[:, 3:].reshape(-1, 4, 14)
    valid = np.arange(4) < n[:, None]
    assert np.all((n >= 2) & (n <= 4) & (target >= 0) & (target < n))
    assert np.all((x >= 0) & (x <= 15))
    assert np.array_equal(valid, np.any(x != 0, axis=-1))
    assert np.all((x[:, :, :6] == x[:, :1, :6]) | ~valid[:, :, None])
    return g.copy(), target.copy(), n.copy(), x.astype(np.uint8)


def examples(data, steps, seed):
    g, t, n, x = data
    groups, labels, counts = np.unique(g, return_inverse=True, return_counts=True)
    prob = 1./(len(groups)*counts[labels])
    rng = np.random.default_rng(seed)
    return rng.choice(len(t), size=(steps, BATCH), p=prob)


def fit(data, kind, h, steps, rate, seed):
    _, target, n, x = data
    # Initialize through the previous implementations, then reuse their
    # exact binary cross-entropy derivatives on valid positions.
    net = retain_nets.train(kind, h, x[:1], np.zeros((1, 4)), np.ones((1, 4)),
                            seed, 0, rate)
    backward = enc._pass if kind in enc.KINDS else retain_nets._pass
    params = net.params
    m, v = [{k: np.zeros_like(a) for k, a in params.items()} for _ in range(2)]
    for step, ids in enumerate(examples(data, steps, seed), 1):
        size = n[ids, None]
        valid = np.arange(4) < size
        y = (np.arange(4) == target[ids, None]).astype(np.float32)
        wt = (valid/(BATCH*size)).astype(np.float32)
        inp = x[ids].astype(np.float32)/15
        grads = backward(kind, params, inp, valid, labels=y, weight=wt)
        for k, p in params.items():
            m[k] = .9*m[k]+.1*grads[k]
            v[k] = .999*v[k]+.001*grads[k]**2
            p -= rate*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1.e-8)
    return net


def score(net, x):
    # Limit intermediate memory for integer all-pairs attention on long traces.
    fn = MODULE[net.kind].scores
    return np.concatenate([fn(net, x[i:i+4096]) for i in range(0, len(x), 4096)])


def metrics(data, logits):
    group, target, n, _ = data
    correct = logits.argmax(1) == target
    ties = (logits == logits.max(1)[:, None]).sum(1) > 1
    unique, ids, count = np.unique(group, return_inverse=True, return_counts=True)
    per_group = np.bincount(ids, weights=correct)/count
    return dict(cases=len(group), correct=int(correct.sum()), ties=int(ties.sum()),
                groups=len(unique), mean_top1=float(per_group.mean()),
                min_top1=float(per_group.min()), pooled_top1=float(correct.mean()),
                **{f"top1_n{k}": float(correct[n==k].mean()) if np.any(n==k) else ""
                   for k in (2, 3, 4)})


def without_key(data):
    group, target, n, tokens = data
    x = tokens.copy()
    x[:, :, QUERY] = 0
    assert np.array_equal(np.any(x != 0, axis=-1), np.arange(4) < n[:, None])
    return group, target, n, x


def compact(data):
    # Many stabilized fields repeat the same nibble vector. Evaluate them
    # once and reconstruct every observation before computing any metric.
    x = np.ascontiguousarray(data[3]).reshape(-1, 56).view("V56").ravel()
    _, first, restore = np.unique(x, return_index=True, return_inverse=True)
    return data[3][first], restore


def trial(job):
    kind, h, steps, rate, seed = job
    net = fit(TRAIN, kind, h, steps, rate, seed)
    row = dict(kind=kind, hidden=h, steps=steps, lr=rate, seed=seed,
               train_cases=len(TRAIN[0]), batch=BATCH,
               **metrics(VALID, score(net, UNIQUE)[RESTORE]))
    costs = [MODULE[kind].cost(kind, h, n) for n in range(1, 5)]
    for i, c in enumerate(costs, 1):
        row.update({f"macs_{i}": c["macs"], f"cycles_{i}": c["cycles"]})
    row.update({k: costs[-1][k] for k in ("image_bytes", "state_bytes", "parameters")})
    assert row["parameters"] == sum(a.size for a in net.params.values())
    return row, net


def parity(exe, path, net, x):
    mod = MODULE[net.kind]
    image = mod.export(net, 0)
    path.write_text(image)
    ids = np.any(x != 0, axis=-1).sum(1)
    buf = np.column_stack((ids, x.reshape(len(x), -1))).astype(np.uint8)
    proc = subprocess.run([exe, path], input=buf.tobytes(), capture_output=True, check=True)
    expected = [mod.cost(net.kind, net.hidden, n) for n in range(1, 5)]
    assert list(map(int, proc.stderr.split())) == [v[k] for v in expected for k in ("macs", "cycles")]
    actual = np.frombuffer(proc.stdout, "<i4").reshape(-1, 4)
    np.testing.assert_array_equal(actual, score(net, x), err_msg=str(path))
    return actual


def check(exe):
    """Exercise all widths, saturated values, masking and variable fan-outs."""
    rng = np.random.default_rng(811)
    n = np.arange(512) % 4 + 1
    x = rng.integers(0, 16, size=(len(n), 4, 14), dtype=np.uint8)
    x[:, :, :6] = x[:, :1, :6]
    x[:4] = 15
    x[4:8] = 1
    x[np.arange(4) >= n[:, None]] = 0
    data = (n, rng.integers(n), n, x)
    count = 0
    with TemporaryDirectory(dir=exe.parent) as tmp:
        for kind, h in product(FAMILIES, WIDTHS):
            net = fit(data, kind, h, 3, .01, SEEDS[0])
            count += parity(exe, Path(tmp)/"sample.txt", net, x).size
    print(count, "integer field logits verified, including padding")


def write(name, rows):
    with (OUT/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def datasets(train, valid):
    global TRAIN, VALID, UNIQUE, RESTORE
    TRAIN, VALID = train, valid
    UNIQUE, RESTORE = compact(VALID)
    print("Training", len(TRAIN[0]), "validating", len(VALID[0]),
          "distinct validation snapshots", len(UNIQUE), flush=True)


def sweep(jobs, exe):
    datasets(read_data(RAW/"train.csv"), read_data(RAW/"validation.csv"))
    # Linux fork shares read-only data between workers on the training host.
    import multiprocessing as mp
    grid = list(product(WIDTHS, STEPS, RATES, SEEDS))
    # Rotate families to spread single and double-head cases across workers.
    tasks = [(k, *p) for p in grid for k in FAMILIES]
    fits = {}
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork")) as pool:
        for i, (r, m) in enumerate(pool.map(trial, tasks), 1):
            fits.setdefault(tasks[i-1][:-1], []).append((r, m))
            if i % 60 == 0:
                print(i, "/", len(tasks), "fits", flush=True)
    selected = []
    detail = []
    by_input = []
    for kind in FAMILIES:
        options = [p for p in fits if p[0] == kind]
        for p in options:
            vals = [r["mean_top1"] for r, _ in fits[p]]
            for r, _ in fits[p]:
                r.update(fit_mean=mean(vals), fit_sd=stdev(vals))
        def quality(p):
            r = fits[p][0][0]
            return r["fit_mean"], -r["cycles_4"], -r["macs_4"], -r["image_bytes"]
        winner = max(options, key=quality)
        print(winner, quality(winner), flush=True)
        for p in options:
            for r, net in fits[p]:
                r["chosen"] = int(p == winner)
                detail.append(r)
                if p != winner:
                    continue
                where = OUT/"models"/str(r["seed"])
                where.mkdir(parents=True, exist_ok=True)
                z = parity(exe, where/(kind+".txt"), net, VALID[3])
                selected.append(dict(**r, checked=z.size))
                for group in np.unique(VALID[0]):
                    mask = VALID[0] == group
                    local = tuple(a[mask] for a in VALID)
                    by_input.append(dict(kind=kind, seed=r["seed"], group=group,
                                         **metrics(local, z[mask])))
    write("field_sweep.csv", detail)
    write("field_selected.csv", selected)
    write("field_groups.csv", by_input)
    print(sum(r["checked"] for r in selected), "validation logits matched", flush=True)

    # Retrain at each selected setting, using identical balanced draws.
    # Save per-fit paired changes for the offline selector study.
    datasets(without_key(TRAIN), without_key(VALID))
    tasks = [(r["kind"], r["hidden"], r["steps"], r["lr"], r["seed"]) for r in selected]
    ablation = []
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork")) as pool:
        for ref, (r, m) in zip(selected, pool.map(trial, tasks)):
            r.update(with_key=ref["mean_top1"],
                     gain_pp=100*(ref["mean_top1"]-r["mean_top1"]))
            ablation.append(r)
    write("field_no_key.csv", ablation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--exe", type=Path, default=RAW/"qfield_test")
    parser.add_argument("--test", action="store_true")
    opts = parser.parse_args()
    if opts.test:
        check(opts.exe.resolve())
    else:
        sweep(opts.jobs, opts.exe.resolve())
