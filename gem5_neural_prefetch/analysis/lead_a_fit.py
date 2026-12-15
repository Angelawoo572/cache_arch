"""Train distance decisions on expected marginal load completions per request."""

import argparse
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from statistics import mean

import numpy as np
from address_data import CFG, SEEDS
from address_temporal import pack
from distance_encoders import encode, evaluate
from lead_a_data import WORK, examples, references, save
from stream_a_fit import backward, forward, model

OBJECTIVES = ("whole", "timely", "onset", "slack")


def targets(y, old, objective):
    if objective == "shared":
        return old
    reachable, timely, onset, loose = y.transpose(2, 0, 1)
    if objective == "whole":
        reward = reachable
    elif objective == "timely":
        reward = timely
    elif objective == "onset":
        # Equal total mass on first gaps and recurring gaps within this training fold.
        recurring = timely - onset
        reward = recurring + onset * (recurring.sum() / max(1, onset.sum()))
    elif objective == "slack":
        # Equal mixture of the projected and one-extra-inference handoff.
        reward = (timely + loose) / 2
    else:
        raise ValueError(objective)
    # Fix a common opportunity cost on *all* events. At the population optimum,
    # score(bin) - score(idle) = log(E[reward(bin)|x] / population price).
    price = float(reward.max(1).mean())
    return np.column_stack((reward, np.full(len(y), price, "f")))


def criterion(y):
    v = y[:, :, 1]
    return np.column_stack((v, v.sum(1) == 0)).astype("f")


def train(task):
    a, objective, seed, lr, epochs, omit = task
    x, h, old, all_targets = examples(a, "train", omit)
    labels = targets(all_targets, old, objective)
    xx, hh, _, dev = examples(a, "dev", omit)
    y = criterion(dev)
    rng = np.random.default_rng(seed)
    params = []
    for d, n in a.shape():
        params.extend([rng.normal(0, np.sqrt(2 / (d + n)), (d, n)).astype("f"), np.zeros(n, "f")])
    prior = np.log(1 + labels.sum(0, dtype="d"))
    params[-1][:] = prior - prior.mean()
    m = [np.zeros_like(t) for t in params]
    v = [np.zeros_like(t) for t in params]
    step = 0
    rows = []
    for epoch in range(1, max(epochs) + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), CFG["batch"]):
            ids = order[start : start + CFG["batch"]]
            z, cache = forward(a, params, x[ids], h[ids] if a.steps else None)
            grad = backward(a, params, cache, z, labels[ids])
            step += 1
            scale = lr * math.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for p, g, m1, v1 in zip(params, grad, m, v, strict=True):
                m1 *= 0.9
                m1 += 0.1 * g
                v1 *= 0.999
                v1 += 0.001 * g * g
                p -= scale * m1 / (np.sqrt(v1) + 1e-8)
        if epoch not in epochs:
            continue
        img = pack(params)
        z, _ = forward(a, img, xx, hh, True)
        margin = z[:, :-1].max(1) - z[:, -1]
        row = dict(
            key=f"{objective}_{a.key}_{lr}_{epoch}",
            target=objective,
            seed=seed,
            lr=lr,
            epoch=epoch,
            omitted=omit or "none",
            **vars(a),
            **a.cost(),
            **evaluate(z, y),
            p10=int(np.quantile(margin, 0.9)),
            p25=int(np.quantile(margin, 0.75)),
            image=encode(img),
        )
        rows.append(row)
    return rows


def fit(tasks, jobs, tag):
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for i, batch in enumerate(pool.map(train, tasks)):
            if i % 20 == 0:
                print(tag, i, len(tasks), flush=True)
            rows.extend(batch)
    save(tag, [{k: v for k, v in r.items() if k != "image"} for r in rows])
    return rows


def screen(jobs):
    options = [
        replace(a, steps=s, features=f)
        for a in references()
        for s, f in product((4, 8), ("base", "full"))
    ]
    tasks = [
        (a, o, s, CFG["lr"][-1], CFG["stream_epochs"], None)
        for a, o, s in product(options, OBJECTIVES, SEEDS)
    ]
    rows = fit(tasks, jobs, "screen")
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["key"]].append(r)
    summary = []
    for key, g in grouped.items():
        stats = {
            metric: mean(r[metric] for r in g)
            for metric in ("score", "utility", "send_rate", "ap", "top1", "precision", "recall")
        }
        a = model(g[0])
        summary.append(
            dict(
                key=key, target=g[0]["target"], epoch=g[0]["epoch"], **vars(a), **a.cost(), **stats
            )
        )
    save("screen_mean", summary)
    # Compare the best sampled setting per objective and the best per bank.
    shortlist = set()
    for k in ("target", "bank", "steps"):
        for value in {r[k] for r in summary}:
            best = max(
                (r for r in summary if r[k] == value),
                key=lambda r: (r["score"], -r["ii"], -r["model_bytes"]),
            )
            shortlist.add(best["key"])
    print("finalists", sorted(shortlist), flush=True)
    (WORK / "finalists.json").write_text(json.dumps([r for r in rows if r["key"] in shortlist]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    screen(p.parse_args().jobs)
