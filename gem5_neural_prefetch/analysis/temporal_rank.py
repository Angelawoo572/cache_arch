"""Compare neural scorers for temporal A with the same history and gate.

Each attention head reads three lag identities as values. Their normalized
masses are three learned pointers, which contribute to independent send logits.
All model selection uses the two early windows only.
"""
import argparse
import csv
import subprocess
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import ceil, sqrt
from statistics import mean

import numpy as np

from online_runs import write
from temporal_audit import weights
from temporal_fit import ARMS, HORIZON, INVALID, cuts, fit, pack, score, target
from temporal_trials import RAW, OUT, TRAIN, TEST, NATIVE, SMALL, SEEDS

FAMILIES = {"mlp": 0, "cnn": 0, "attention1": 1, "attention2": 2}
LUT = np.rint(255*np.exp(-np.arange(128)/16)).astype(int)
PARENTS = {(r["arm"], int(r["seed"])): r
           for r in csv.DictReader((OUT / "selected.csv").read_text().splitlines())}
BASE = int(next(iter(PARENTS.values()))["min_cycles"])
BUDGET = int(next(iter(PARENTS.values()))["rank_macs"])


def cost(family, h):
    """Optimistic isolated cycles, including a shared division unit for attention."""
    heads = FAMILIES[family]
    d = 30 if family == "cnn" else 14
    macs = 3*(d+1)*h
    image = (d+3)*h + 4
    rounds = ceil(3*d*h/32) + ceil(3*h/32)
    if heads:
        macs += 6*h + 3*h + 3*heads
        image += 6*h + heads + 128 + 2
        # Parallel query/key projection, QK, max and rescale, three LUT
        # reads and an eight-step division across three lanes per head.
        rounds = (ceil((3*d+6)*h/32) + ceil(3*h/32) + heads*(2+3+8)
                  + ceil((3*h+3*heads)/32))
    first = BASE - (ceil(3*14*8/32)+ceil(3*8/32)) + rounds
    return dict(macs=macs, bytes=image, cycles=first, within=int(macs <= BUDGET))


def tokens(family, rows):
    x = rows[:, :, 7:]
    if family != "cnn":
        return x
    # Convolve over lag order, never over consecutive numeric addresses.
    # The six query fields enter the center once. Adjacent keys are zero padded.
    padded = np.pad(x[:, :, 6:], ((0,0),(1,1),(0,0)))
    return np.concatenate([x, padded[:, :3], padded[:, 2:]], axis=2)


def attention_fit(x, y, valid, weights, heads, h, rng, epochs, lr):
    x = x.astype(float)/15
    query, dh = x[:, 0, :6], h//heads
    params = [rng.normal(0, sqrt(2/14), (14, h)), np.zeros(h),
              rng.normal(0, sqrt(1/h), h), np.zeros(1),
              rng.normal(0, sqrt(1/6), (6, h)), rng.normal(0, sqrt(1/heads), heads)]
    m, v = [[np.zeros_like(a) for a in params] for _ in range(2)]
    wgt = valid*weights
    wgt /= wgt.sum()
    for step in range(1, epochs+1):
        w, b, u, bias, a, mix = params
        k = np.clip(x @ w + b, 0, 127/30)
        q = np.clip(query @ a, -127/30, 127/30)
        key = k.reshape(-1, 3, heads, dh)
        qry = q.reshape(-1, 1, heads, dh)
        z = (key*qry).sum(-1)/sqrt(dh)
        prob = np.exp(z-z.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        logits = k @ u + prob @ mix + bias
        dy = wgt*(1/(1+np.exp(-np.clip(logits, -30, 30)))-y)
        dp = dy[:, :, None]*mix
        dz = prob*(dp-(dp*prob).sum(1, keepdims=True))/sqrt(dh)
        dq = (dz[:, :, :, None]*key).sum(1).reshape(q.shape)*(abs(q)<127/30)
        dk = dy[:, :, None]*u + (dz[:, :, :, None]*qry).reshape(k.shape)
        dk *= (k>0)*(k<127/30)
        grads = [x.reshape(-1, 14).T @ dk.reshape(-1, h), dk.sum((0,1)),
                 (dy[:, :, None]*k).sum((0,1)), np.array([dy.sum()]),
                 query.T @ dq, (dy[:, :, None]*prob).sum((0,1))]
        for param, first, second, grad in zip(params, m, v, grads):
            first *= .9
            first += .1*grad
            second *= .999
            second += .001*grad**2
            param -= lr*(first/(1-.9**step))/(np.sqrt(second/(1-.999**step))+1e-8)
        for p in (w, a):
            np.clip(p, -127/64, 127/64, out=p)
    scale = 127/max(abs(u).max(), abs(mix).max(), 1e-8)
    return tuple(np.rint(p*s).astype(int) for p, s in
                 [(w,64), (b,960), (u,scale), (a,64), (mix,scale)])


def predict(family, net, rows):
    x = tokens(family, rows).astype(int)
    heads = FAMILIES[family]
    if not heads:
        return score(net, x)
    w, b, u, a, mix = net
    dh = len(u)//heads
    k = np.clip((x @ w+b+16) >> 5, 0, 127)
    q = np.clip((x[:, 0, :6] @ a+16) >> 5, -127, 127)
    dot = (k*q[:, None, :]).reshape(len(x), 3, heads, dh).sum(-1)
    mult = round(65536*16/(900*sqrt(dh)))
    delta = ((dot.max(1, keepdims=True)-dot)*mult+32768) >> 16
    mass = LUT[np.minimum(127, delta)]
    total = mass.sum(1, keepdims=True)
    scaled = (30*mass+total//2)//total
    return k @ u + scaled @ mix


def train(job, rows):
    family, arm, seed, h, epochs, lr = job
    x = tokens(family, rows)
    y = target(rows, BASE)
    valid = rows[:, :, 2] != INVALID
    wt = np.ones(y.shape)
    if arm == "pending":
        wt += y*np.log2(1.0+rows[:, :, 6])
    rng = np.random.default_rng(seed)
    # Match the draws consumed by the existing 6 -> 8 gate so the
    # equal-width MLP control must reproduce its deployed ranker exactly.
    rng.normal(size=(6, 8))
    rng.normal(size=8)
    if FAMILIES[family]:
        return attention_fit(x, y, valid, wt, FAMILIES[family], h, rng, epochs, lr)
    return fit(x[valid], y[valid], wt[valid], h, rng, epochs, lr)


def evaluate(groups, arm, seed, family, net, first, cutoff=None):
    parent = PARENTS[arm, seed]
    _, _, degree, ((gate, gc), _) = weights(RAW / "models" / str(seed) / (arm+".txt"))
    spacing = int(parent["spacing"])
    rows = np.concatenate(groups)
    if not len(rows):
        assert cutoff is not None
        return dict(cut=cutoff, grants=0, proposed=0, distinct=0, pending=0,
                    available=0, precision=0., recall=0., f1=0., top1=0, eligible=0, fixed_count=0, fixed_distinct=0, fixed_pending=0)
    ids = rows[:, :, 2].copy()
    for i, start in enumerate(np.cumsum([0]+[len(x) for x in groups[:-1]])):
        ids[start:start+len(groups[i])] += np.uint64(i << 32)
    valid = rows[:, :, 2] != INVALID
    grant = score(gate, rows[:, 0, 7:13]) >= gc
    rank = predict(family, net, rows)
    rank[~valid] = -2**30
    order = np.argsort(np.argsort(-rank, axis=1, kind="stable"), axis=1)
    y = target(rows, BASE)
    timely = target(rows, first + spacing*order.astype(np.uint64))
    def unique(mask):
        keys, index = np.unique(ids[mask], return_index=True)
        stalls = rows[:, :, 6][mask][index]
        val = len(keys)
        if arm == "pending":
            val += np.log2(1.0+stalls).sum()
        return len(keys), int(stalls.sum()), val
    # Fix the recall denominator to the attainable set at the reference delay.
    # Faster designs may add further positives when charged their own latency.
    available, _, base = unique(y)
    eligible = int((grant & y.any(1)).sum())
    correct = int((grant[:, None] & (order == 0) & y).sum())
    fixed = (order<degree) & valid & grant[:, None]
    fixed_n, fixed_wait, _ = unique(fixed & timely)
    result = None
    for cut in (cuts(rank[valid]) if cutoff is None else [cutoff]):
        pick = (order<degree) & valid & grant[:, None] & (rank>=cut)
        n, stalls, earned = unique(pick & timely)
        count = int(pick.sum())
        p, r = n/max(1,count), earned/max(1,base)
        f1 = 2*p*r/max(1e-9,p+r)
        if result is None or (f1, -count) > (result["f1"], -result["proposed"]):
            result = dict(cut=int(cut), grants=int(grant.sum()), proposed=count, distinct=n,
                          pending=stalls, available=available, precision=p, recall=r,
                          f1=f1, top1=correct, eligible=eligible, fixed_count=int(fixed.sum()),
                          fixed_distinct=fixed_n, fixed_pending=fixed_wait)
    return result


def calibrate(job):
    family, arm, seed, h, epochs, lr = job
    net = train(job, np.load(RAW / "fit.npy"))
    parent = PARENTS[arm, seed]
    if family=="mlp" and (h, epochs, lr)==(8, int(parent["epochs"]), float(parent["lr"])):
        _, _, _, (_, (deployed, _)) = weights(RAW / "models" / str(seed) / (arm+".txt"))
        assert all(np.array_equal(a, b) for a, b in zip(net, deployed))
    groups = [np.load(RAW / (name+"_val.npy")) for name in TRAIN]
    hw = cost(family, h)
    val = evaluate(groups, arm, seed, family, net, hw["cycles"])
    row = dict(family=family, arm=arm, seed=seed, h=h, epochs=epochs, lr=lr, **hw, **val)
    return row, net


def experiment(jobs):
    grid = [(f, a, s, h, n, lr) for f, a, s, n, lr in
            product(FAMILIES, ARMS, SEEDS, (48, 128), (.01, .04))
            for h in ((2, 3, 4, 8) if f=="cnn" else (2, 4, 6, 8))]
    with ProcessPoolExecutor(jobs) as pool:
        outcomes = list(pool.map(calibrate, grid))
    write(OUT / "rank_sweep.csv", [r for r, _ in outcomes])
    selections = []
    for family, arm in product(FAMILIES, ARMS):
        trials = {}
        for r, net in outcomes:
            if r["within"] and (r["family"], r["arm"]) == (family, arm):
                trials.setdefault((r["h"], r["epochs"], r["lr"]), []).append((r, net))
        best = max(trials.values(), key=lambda group: (mean(r["f1"] for r, _ in group),
                                                      -group[0][0]["macs"]))
        print(arm, family, best[0][0]["h"], mean(r["f1"] for r, _ in best))
        selections.extend(best)
    write(OUT / "rank_selected.csv", [r for r, _ in selections])
    return selections


def compact_pending():
    """Export the smaller ROB-weighted MLP with its original gate intact."""
    with (OUT / "rank_selected.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["arm"]=="pending" and r["family"]=="mlp"]
    assert len(rows)==len(SEEDS)
    for r in rows:
        seed = int(r["seed"])
        job = ("mlp", "pending", seed, int(r["h"]), int(r["epochs"]), float(r["lr"]))
        net = train(job, np.load(RAW / "fit.npy"))
        folder = RAW / "models" / str(seed)
        slots, rate, degree, ((gate, gc), _) = weights(folder / "pending.txt")
        body = f"{slots} {rate} {degree}\n" + pack(gate, gc) + pack(net, int(r["cut"]))
        for root in (RAW, OUT):
            (root / "models" / str(seed) / "compact.txt").write_text(body)


def transfer(selected):
    scores = []
    for name in [*TEST, *NATIVE, *SMALL]:
        folder = RAW / name
        path = folder / "rank.bin"
        parent = next(iter(PARENTS.values()))
        subprocess.run([RAW / "probe", folder / "trace.bin", path, parent["slots"],
                        parent["rate"], str(HORIZON)], check=True)
        x = np.fromfile(path, "<u8").reshape(-1, 3, 21)
        path.unlink()
        for r, net in selected:
            for cost_mode, delay in [("equal", BASE), ("charged", r["cycles"])]:
                summary = evaluate([x], r["arm"], r["seed"], r["family"], net, delay, r["cut"])
                scores.append(dict(name=name, family=r["family"], arm=r["arm"],
                                   seed=r["seed"], mode=cost_mode, cycles=delay, **summary))
    write(OUT / "rank_transfer.csv", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--transfer", action="store_true")
    p.add_argument("--compact", action="store_true")
    opts = p.parse_args()
    if opts.compact:
        compact_pending()
    elif opts.transfer:
        with (OUT / "rank_selected.csv").open() as f:
            records = list(csv.DictReader(f))
        data = np.load(RAW / "fit.npy")
        chosen = []
        for row in records:
            for key in ("seed", "cycles", "cut", "h", "epochs"):
                row[key] = int(row[key])
            job = (row["family"], row["arm"], row["seed"], row["h"],
                   row["epochs"], float(row["lr"]))
            chosen.append((row, train(job, data)))
        transfer(chosen)
    else:
        experiment(opts.jobs)
