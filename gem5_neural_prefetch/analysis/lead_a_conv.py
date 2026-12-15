"""A shared local filter over the distance histogram. Expand only for bit-exact replay."""

import argparse
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from statistics import mean

import numpy as np
from address_data import CFG, EARLY, FROZEN, SEEDS
from address_temporal import pack
from distance_encoders import encode, evaluate
from distance_select import choose
from lead_a_data import WORK, examples, read, save
from lead_a_fit import criterion, targets
from lead_a_select import config, export, replay
from stream_a_diagnostics import unpack
from stream_a_fit import forward, model


def taps(x, bins, width):
    pad = width // 2
    padded = np.pad(x[:, :bins], ((0, 0), (pad, pad)))
    values = np.lib.stride_tricks.sliding_window_view(padded, width, axis=1)
    return np.ascontiguousarray(values.reshape(-1, width))


def expand(a, width, p):
    # Column k sees only k-radius,...,k+radius. The idle column reads context.
    d = len(a.idx(False))
    weights = np.zeros((d, a.b + 1), "f")
    bias = np.zeros(a.b + 1, "f")
    for k in range(a.b):
        for j in range(width):
            i = k + j - width // 2
            if 0 <= i < a.b:
                weights[i, k] = p[j]
    weights[a.b :, -1] = p[width:-1]
    bias[-1] = p[-1]
    return [weights, bias]


def cost(a, width):
    # Each 8-lane dot group uses a static local slice. No dynamic zero detection.
    extra = len(a.idx(False)) - a.b
    groups = FROZEN["lanes"] // 8
    assert max(width, extra) <= 8
    base = a.cost()
    issues = math.ceil((a.b + 1) / groups)
    return {
        **base,
        "model_bytes": width + extra + 4 + 1 + 2,
        "read_mac": a.b * width + extra,
        "ii": issues,
        "latency": base["latency"] - base["ii"] + issues,
    }


def fit(task):
    a, width, name, seed, lr, epochs, omit = task
    x, _, old, raw = examples(a, "train", omit)
    y = targets(raw, old, name)
    xx, _, _, dev = examples(a, "dev", omit)
    truth = criterion(dev)
    local = taps(x, a.b, width).reshape(len(x), a.b, width)
    ctx = np.column_stack((x[:, a.b :], np.ones(len(x), "f")))
    rng = np.random.default_rng(seed)
    p = rng.normal(0, np.sqrt(2 / (width + 1)), width + ctx.shape[1]).astype("f")
    p[-1] = np.log((1 + y[:, -1].sum()) / (1 + y[:, :-1].sum() / a.b))
    first = np.zeros_like(p)
    second = np.zeros_like(p)
    step = 0
    rows = []
    for epoch in range(1, max(epochs) + 1):
        order = rng.permutation(len(x))
        for i in range(0, len(x), CFG["batch"]):
            ids = order[i : i + CFG["batch"]]
            part = local[ids].reshape(-1, width)
            scores = np.column_stack(((part @ p[:width]).reshape(-1, a.b), ctx[ids] @ p[width:]))
            probs = np.exp(scores - scores.max(1, keepdims=True))
            dz = (
                probs * (y[ids].sum(1, keepdims=True) / probs.sum(1, keepdims=True)) - y[ids]
            ) / len(ids)
            grad = np.concatenate((part.T @ dz[:, :-1].ravel(), ctx[ids].T @ dz[:, -1]))
            step += 1
            first = 0.9 * first + 0.1 * grad
            second = 0.999 * second + 0.001 * grad * grad
            p -= (
                lr * math.sqrt(1 - 0.999**step) / (1 - 0.9**step) * first / (np.sqrt(second) + 1e-8)
            )
        if epoch not in epochs:
            continue
        img = pack(expand(a, width, p))
        z, _ = forward(a, img, xx, None, True)
        margin = z[:, :-1].max(1) - z[:, -1]
        w, b, e = img[0]
        rows.append(
            dict(
                key=f"conv{width}_{a.features}_{name}_{lr}_{epoch}",
                target=name,
                seed=seed,
                kernel=width,
                lr=lr,
                epoch=epoch,
                omitted=omit or "none",
                taps=" ".join(map(str, w[:width, width // 2])),
                context=" ".join(map(str, w[a.b :, -1])),
                idle=int(b[-1]),
                shift=e,
                **vars(a),
                **cost(a, width),
                **evaluate(z, truth),
                p10=int(np.quantile(margin, 0.9)),
                p25=int(np.quantile(margin, 0.75)),
                image=encode(img),
            )
        )
    return rows


def run(tasks, jobs, tag):
    with ProcessPoolExecutor(jobs) as pool:
        result = [row for part in pool.map(fit, tasks) for row in part]
    save(tag, [{k: v for k, v in r.items() if k != "image"} for r in result])
    return result


def publish(rows, policy, tag):
    from lead_a_data import OUT

    specs = []
    for r in rows:
        path = export(r, OUT / "models" / f"{tag}_{r['omitted']}_{r['seed']}.txt")
        specs.append({**config(r, path, policy), "kernel": r["kernel"]})
    save(tag, specs)
    return specs


def experiment(jobs):
    # The main decision is immutable. This secondary study has its own early selection.
    ref = read("selected")[0]
    arch, _ = unpack(ref)
    a = replace(arch, steps=0, channels=0, hidden=0)
    tasks = [
        (replace(a, features=f), width, obj, seed, float(ref["lr"]), CFG["stream_epochs"], None)
        for f, width, obj, seed in product(("base", "full"), (1, 3, 5), ("timely", "onset"), SEEDS)
    ]
    raw = run(tasks, jobs, "conv_screen")
    groups = defaultdict(list)
    for r in raw:
        groups[r["key"]].append(r)
    finalists = []
    for width in sorted({r["kernel"] for r in raw}):
        group = max(
            (g for g in groups.values() if g[0]["kernel"] == width),
            key=lambda g: mean(r["score"] for r in g),
        )
        finalists.extend(group)
    trials = []
    for r in finalists:
        path = export(r, WORK / f"{r['key']}_{r['seed']}.txt")
        for policy in ("cut", "p10", "p25"):
            trials.append(
                (config(r, path, policy), {"model": "conv", "variant": r["key"] + "@" + policy})
            )
    scores, winners = choose(replay(trials, "conv_early", jobs, True))
    save("conv_choice", scores)
    key, policy = winners["conv"].split("@")
    best = groups[key]
    selected = publish(best, policy, "conv")
    print(selected[0], flush=True)
    r = best[0]
    a = model(r)
    folds = sorted({w.split("_")[1] for w in EARLY})
    tasks = [
        (a, r["kernel"], r["target"], s, r["lr"], [r["epoch"]], held)
        for held, s in product(folds, SEEDS)
    ]
    held = publish(run(tasks, jobs, "conv_fold_dev"), policy, "conv_omit")
    dense = [{**spec, **{k: a.cost()[k] for k in ("ii", "latency")}} for spec in selected]
    trials = [
        (r, {"model": name})
        for name, rows in [("conv", selected), ("conv_dense", dense), ("conv_omit", held)]
        for r in rows
    ]
    replay(trials, "conv_later", jobs, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    experiment(p.parse_args().jobs)
