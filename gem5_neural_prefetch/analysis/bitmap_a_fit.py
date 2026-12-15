"""Learn independent, executable distances and screen with integer scores."""

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product

import numpy as np
from address_data import CFG, EARLY, FROZEN, SEEDS
from bitmap_a_data import BANKS, OUT, WORK, examples, save, timing

INPUTS = {"mass": (), "base": (0, 1), "full": (0, 1, 2)}
DEGREES = (1, 2, 4)


@cache
def cap():
    with (OUT.parents[1] / "address/targets.csv").open() as f:
        admitted = sum(
            int(r["rows"])
            for r in csv.DictReader(f)
            if r["service"] == "-1" and r["choice"] == "preset" and r["window"] in EARLY
        )
    return 1_500_000 / admitted


def patches(x, bins, k):
    p = k // 2
    padded = np.pad(x[:, :bins], ((0, 0), (p, p)))
    return np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(padded, k, axis=1))


def rewards(y, label):
    timely, onset = y.transpose(2, 0, 1)
    if label == "onset":
        recurring = timely - onset
        return recurring + onset * (recurring.sum() / max(1, onset.sum()))
    return timely


def train(x, y, k, channels, seed, epochs, lr):
    """Pair every distance reward with a constant slot price.

    With independent logistic losses the unconstrained optimum is the log
    expected load credit per bin minus log price. Neighboring bins can both win.
    """
    bins = y.shape[1]
    local = patches(x / 127, bins, k)
    ctx = np.column_stack((x[:, [bins + i for i in channels]] / 127, np.ones(len(x), "f")))
    price = y.mean()
    rng = np.random.default_rng(seed)
    p = rng.normal(0, np.sqrt(2 / (k + 1)), k + ctx.shape[1]).astype("f")
    p[-1] = 0
    m, v = np.zeros_like(p), np.zeros_like(p)
    step = 0
    for epoch in range(1, max(epochs) + 1):
        perm = rng.permutation(len(x))
        for start in range(0, len(x), CFG["batch"]):
            idx = perm[start : start + CFG["batch"]]
            part = local[idx].reshape(-1, k)
            extras = ctx[idx]
            logits = (part @ p[:k]).reshape(-1, bins) + (extras @ p[k:])[:, None]
            dz = ((y[idx] + price) / (1 + np.exp(-logits)) - y[idx]) / len(idx)
            grad = np.concatenate((part.T @ dz.ravel(), extras.T @ dz.sum(1)))
            step += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            p -= lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step) * m / (np.sqrt(v) + 1e-8)
        if epoch in epochs:
            # All heads share a bias, absorbed into the calibrated cutoff.
            q = np.rint(p[:-1] * 127 / np.max(np.abs(p[:-1]))).astype("i4")
            ctxq = np.zeros(3, "i4")
            ctxq[list(channels)] = q[k:]
            yield epoch, q[:k], ctxq


def predict(x, bins, taps, context):
    local = patches(x, bins, len(taps))
    return (
        (local.reshape(-1, len(taps)) @ taps.astype("f")).reshape(-1, bins)
        + (x[:, bins:] @ context.astype("f"))[:, None]
    ).astype("i4")


def screen(task):
    width, k, inputs, label, seed, omit, epochs, lr = task
    z = BANKS[width]
    channels = INPUTS[inputs]
    x, y = examples(width, "train", omit)
    xx, yy = examples(width, "dev", omit)
    rows = []
    for ep, taps, context in train(x, rewards(y, label), k, channels, seed, epochs, lr):
        logits = predict(xx, z.bins, taps, context)
        idx = np.argsort(-logits, axis=1, kind="stable")[:, : max(DEGREES)]
        scores = np.take_along_axis(logits, idx, axis=1)
        hits = np.take_along_axis(yy[:, :, 0], idx, axis=1)
        for degree in DEGREES:
            rank = scores[:, :degree]
            candidates = rank.ravel()
            # Include ties only when the full tied group fits the issue budget.
            for budget in (0.5, 0.75, 1.0):
                limit = int(cap() * len(xx) * budget)
                cut = int(np.partition(candidates, -limit - 1)[-limit - 1]) + 1
                mask = rank >= cut
                latency, ii = timing(z, degree, bool(channels))
                rows.append(
                    {
                        "width": width,
                        "bins": z.bins,
                        "kernel": k,
                        "inputs": inputs,
                        "label": label,
                        "macs": z.bins * k + len(channels),
                        "ii": ii,
                        "latency": latency,
                        "degree": degree,
                        "cutoff": cut,
                        "seed": seed,
                        "shape": z.key,
                        "omitted": omit,
                        "lr": lr,
                        "epoch": ep,
                        "taps": " ".join(map(str, taps)),
                        "context": " ".join(map(str, context)),
                        "budget": budget,
                        "dev": len(xx),
                        "proposals": int(mask.sum()),
                        "multi": int((mask.sum(1) > 1).sum()),
                        "credit": int(hits[:, :degree][mask].sum()),
                    }
                )
    return rows


def group(r):
    return (r["width"], r["kernel"], r["inputs"], r["label"], r["epoch"], r["degree"], r["budget"])


def run(jobs):
    with (OUT.parents[1] / "routing/a/conv.csv").open() as f:
        (lr,) = {float(r["lr"]) for r in csv.DictReader(f)}
    tasks = [
        (*t, "full", CFG["stream_epochs"], lr)
        for t in product(BANKS, (1, 3, 5), INPUTS, ("timely", "onset"), SEEDS)
    ]
    with ProcessPoolExecutor(jobs) as pool:
        rows = []
        for i, result in enumerate(pool.map(screen, tasks)):
            rows.extend(result)
            if (i + 1) % 20 == 0:
                print(i + 1, "of", len(tasks), flush=True)
    save("screen", rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[group(row)].append(row)
    finalists = []
    for degree in DEGREES:
        pool = [
            rr for rr in grouped.values() if rr[0]["degree"] == degree and rr[0]["budget"] == 1.0
        ]
        best = max(
            pool,
            key=lambda rr: (
                sum(r["credit"] for r in rr),
                -rr[0]["macs"],
                -sum(r["proposals"] for r in rr),
            ),
        )
        for b in (0.5, 0.75, 1.0):
            for r in grouped[group(best[0])[:-1] + (b,)]:
                tag = f"d{degree}_b{int(100 * b)}"
                model = WORK / f"{tag}_{r['seed']}.txt"
                export(r, model)
                finalists.append({**r, "tag": tag, "model": model})
    save("shortlist", [{**r, "model": r["model"].name} for r in finalists])


def export(r, path):
    z = BANKS[int(r["width"])]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        print(
            "A1",
            *z.params(),
            FROZEN["state"]["slots"],
            FROZEN["horizon"],
            r["kernel"],
            r["degree"],
            r["macs"],
            r["ii"],
            r["latency"],
            r["cutoff"],
            file=f,
        )
        print(r["taps"], file=f)
        print(r["context"], file=f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    run(ap.parse_args().jobs)
