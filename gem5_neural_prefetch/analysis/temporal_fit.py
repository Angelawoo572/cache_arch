"""Pick a temporal memory, then fit two quantized gate/scorer pairs on early data."""
import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from statistics import mean

import numpy as np

from online_runs import write
from temporal_trials import OUT, RAW, SEEDS, TRAIN
from transfer_trials import installed

# Lags are line transitions. Horizon is an offline attribution window in cycles.
SLOTS = (64, 128, 256)
RATES = (1, 4, 16, 64, 128, 256, 512, 1024)
HORIZON = 4096
INVALID = np.iinfo(np.uint64).max
ARMS = ("timing", "pending")
WIDTHS = (2, 4, 8)


def latency(h):
    # lookup, two dependent MLPs, address calculation, minimum handoff
    rounds = sum((d*h*k+31)//32 + (h*k+31)//32 for d, k in [(6, 1), (14, 3)])
    return 2 + rounds + 2*3 + 1 + 4


def examples(name, slots, rate):
    folder = RAW / name
    path = folder / f"examples_{slots}_{rate}.bin"
    status = subprocess.check_output([RAW / "probe", folder / "trace.bin",
                                      path, str(slots), str(rate), str(HORIZON)])
    x = np.fromfile(path, "<u8").reshape(-1, 3, 21)
    path.unlink()
    meta = json.loads(status)
    assert meta["hits"] == len(x)
    trace = np.memmap(folder / "trace.bin", "<u8", "r").reshape(-1, 10)
    end = int(trace[-1, 4])
    split = int(trace[len(trace)*3//4, 4])
    # Do not let a query see labels across the time split or past the trace.
    t = x[:, 0, 1]
    train = x[(t + HORIZON < split) & (x[:, 0, 0] <= len(trace)*3//4)]
    val = x[(t >= split) & (t + HORIZON < end)]
    timely = target(val, latency(min(WIDTHS)))
    ids = np.unique(val[:, :, 2][timely])
    summary = dict(name=name, slots=slots, rate=rate, **meta, train=len(train),
                   calibration=len(val), reachable=len(ids),
                   reachable_pending=int(trace[ids.astype(int)-1, 8].sum()))
    return train, val, summary


def target(x, delay):
    return (x[:, :, 5] == 1) & (x[:, :, 4] > 0) & (x[:, :, 3] >= x[:, :, 4] + delay)


def dataset(pair):
    slots, rate = pair
    groups = [examples(name, slots, rate) for name in TRAIN]
    return [g[2] for g in groups]


def select_table(jobs):
    with ProcessPoolExecutor(jobs) as pool:
        grid = list(pool.map(dataset, product(SLOTS, RATES)))
    write(OUT / "geometry.csv", [r for pair in grid for r in pair])
    # Same memory for both training losses. Normalize opportunity per input.
    peaks = [max(1, max(pair[i]["reachable"] for pair in grid)) for i in range(len(TRAIN))]
    best = max(grid, key=lambda pair: sum(r["reachable"]/p for r, p in zip(pair, peaks)))
    return best[0]["slots"], best[0]["rate"]


def fit(x, y, weights, h, rng, epochs, lr):
    """Adam on a small full-batch, weighted binary cross entropy objective."""
    x = x.astype(float)/15
    d = x.shape[1]
    p = [rng.normal(0, np.sqrt(2/d), (d, h)), np.zeros(h),
         rng.normal(0, np.sqrt(1/h), h), np.zeros(1)]
    m, v = [[np.zeros_like(a) for a in p] for _ in range(2)]
    weights = weights / weights.sum()
    for step in range(1, epochs+1):
        w, b, head, bias = p
        act = np.clip(x @ w + b, 0, 127/30)
        pred = 1/(1+np.exp(-np.clip(act @ head + bias, -30, 30)))
        dy = (pred-y)*weights
        dh = dy[:, None]*head*(act>0)*(act<127/30)
        grad = [x.T @ dh, dh.sum(0), act.T @ dy, dy.sum(keepdims=True)]
        for a, u, r, g in zip(p, m, v, grad):
            u *= .9
            u += .1*g
            r *= .999
            r += .001*g*g
            a -= lr*(u/(1-.9**step))/(np.sqrt(r/(1-.999**step))+1e-8)
        np.clip(w, -127/64, 127/64, out=w)
    # The final bias and scalar scale fold into the learned integer cutoff.
    return (np.rint(w*64).astype(int), np.rint(b*960).astype(int),
            np.rint(head*(127/max(1e-8, abs(head).max()))).astype(int))


def score(net, x):
    w, b, head = net
    return np.clip((x.astype(int) @ w+b+16) >> 5, 0, 127) @ head


def pack(net, cut):
    w, b, head = net
    assert np.max(np.abs(b)) < 32768
    return (f"{len(b)} {cut}\n" +
            "".join(" ".join(map(str, r))+"\n" for r in np.c_[b, head, w.T]))


def fit_pair(rows, arm, h, seed, epochs, lr):
    x, y = rows[:, :, 7:], target(rows, latency(h))
    use = rows[:, :, 2] != INVALID
    # Upweight positive opportunities with observed Fast retirement blocking.
    # No per-load assignment of cycles from the group delay interventions.
    weights = np.ones_like(y, dtype=float)
    if arm == "pending":
        weights += y*np.log2(1.0+rows[:, :, 6])
    rng = np.random.default_rng(seed)
    gate = fit(x[:, 0, :6], y.any(1), weights.max(1), h, rng, epochs, lr)
    rank = fit(x[use], y[use], weights[use], h, rng, epochs, lr)
    return gate, rank


def cuts(scores):
    return np.unique(np.quantile(scores, [0, .1, .25, .5, .75, .9], method="nearest"))


def tune(groups, gate, rank, h, arm, spacing):
    val = np.concatenate(groups)
    y = target(val, latency(h))
    good = val[:, :, 2] != INVALID
    unique = val[:, :, 2].copy()
    for i, start in enumerate(np.cumsum([0]+[len(x) for x in groups[:-1]])):
        unique[start:start+len(groups[i])] += np.uint64(i << 32)
    stakes = np.ones(y.shape)
    if arm == "pending":
        stakes += np.log2(1.0+val[:, :, 6])
    def earned(mask):
        _, keep = np.unique(unique[mask], return_index=True)
        return len(keep), stakes[mask][keep].sum()
    available = earned(y)[1]
    g = score(gate, val[:, 0, 7:13])
    r = score(rank, val[:, :, 7:])
    r[~good] = np.iinfo(np.int64).min+1
    place = np.argsort(np.argsort(-r, axis=1, kind="stable"), axis=1)
    best = (-1,)
    for degree, gc, rc in product((1, 2, 3), cuts(g), cuts(r[good])):
        passed = g >= gc
        picks = good & (place < degree) & (r >= rc) & passed[:, None]
        yes = picks & y
        count = int(picks.sum())
        # Consecutive learned launches must also obey the issuer interval.
        ontime = yes & (val[:, :, 3] >= val[:, :, 4] + latency(h) + spacing*place.astype(np.uint64))
        n, pts = earned(ontime)
        prec = n/max(1, count)
        recall = pts/max(1, available)
        f1 = 2*prec*recall/max(1e-9, prec+recall)
        key = f1, -count, -passed.sum(), -degree
        if key > best:
            best = key
            result = dict(degree=degree, gate=int(gc), rank=int(rc), grants=int(passed.sum()),
                          proposed=count, distinct=n, precision=prec, recall=recall, f1=f1)
    return result


def train(job):
    arm, seed, h, epochs, lr, slots, rate = job
    train = np.load(RAW / "fit.npy")
    val = [np.load(RAW / (name+"_val.npy")) for name in TRAIN]
    gate, rank = fit_pair(train, arm, h, seed, epochs, lr)
    spacing = int(installed(seed, "b_only").read_text().split()[11])
    info = tune(val, gate, rank, h, arm, spacing)
    image = (f"{slots} {rate} {info['degree']}\n" + pack(gate, info["gate"])
             + pack(rank, info["rank"]))
    return dict(arm=arm, seed=seed, h=h, epochs=epochs, lr=lr, slots=slots, rate=rate,
                **info, gate_macs=h*7, rank_macs=h*45, min_cycles=latency(h), spacing=spacing), image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=5)
    args = p.parse_args()
    slots, rate = select_table(args.jobs)
    print("selected", slots, rate)
    parts = []
    for name in TRAIN:
        train_set, val, stats = examples(name, slots, rate)
        print(stats)
        parts.append(train_set)
        np.save(RAW / (name+"_val.npy"), val)
    np.save(RAW / "fit.npy", np.concatenate(parts))
    grid = list(product(WIDTHS, (48, 128), (.01, .04)))
    tasks = [(a, s, *cfg, slots, rate) for a, s, cfg in product(ARMS, SEEDS, grid)]
    with ProcessPoolExecutor(args.jobs) as pool:
        trials = list(pool.map(train, tasks))
    write(OUT / "training.csv", [r for r, _ in trials])
    selected = []
    for arm in ARMS:
        def matches(row, cfg):
            return row["arm"] == arm and (row["h"], row["epochs"], row["lr"]) == cfg
        chosen = max(grid, key=lambda cfg: mean(r["f1"] for r, _ in trials if matches(r, cfg)))
        print(arm, chosen)
        for row, image in trials:
            if not matches(row, chosen):
                continue
            selected.append(row)
            for base in (RAW, OUT):
                path = base / "models" / str(row["seed"]) / (arm+".txt")
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text(image)
    write(OUT / "selected.csv", selected)


if __name__ == "__main__":
    main()
