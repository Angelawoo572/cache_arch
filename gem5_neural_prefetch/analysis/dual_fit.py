"""Calibrate paired neural producer decisions before reading any later labels."""

import argparse
import hashlib
import itertools
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import ceil

import numpy as np
from dual_data import BASE, EARLY, LATER, LEADS, OUT, RAW, SEEDS, dataset
from dual_model import export, score, train
from list_trials import freeze
from route_field_data import orig
from route_fit import EPOCHS, HIDDEN, LANES, LEARNING
from route_trials import write

(K,) = LEADS.shape
REFERENCE = list(LEADS).index(orig)
FAMILY = ("shared", "one", "two")
GOALS = ("timely", "exposed", "residual")
IMAGES = OUT / "models"


def cost(h, width, count):
    # A round is one issue on the existing byte lanes. Two-key attention
    # needs two 8x9 dots and a signed 19-bit value difference per output.
    # Use the smaller unsigned softmax weight for a three-byte mixture.
    stages = [count * 16 * width, count * width * K]
    for _ in range(h):
        stages.append(count * width * K)
        if count == 2:
            stages.extend([count * 4 * width, count * 2 * 2, count * K * 3])
    ii = sum(ceil(t / LANES) for t in stages)
    # Separate activation, per-head normalization and reduction tree.
    latency = ii + 1 + h * (3 if count == 2 else 1) + (K - 1).bit_length() + 1
    return {"macs": sum(stages), "ii": ii, "latency": latency}


def ledger(h, w):
    weights = w * (16 + K + h * (K + 4))
    shifts = 1 + 3 * h
    model = weights + 4 * w + shifts + K + 128 * int(h > 0)
    # Pooled root does not keep per-consumer inputs after the max reduction.
    # Charge both 16-byte vectors in each of the eight pending decisions.
    snapshots = 8 * 2 * 16
    # Reserve eight contexts with encoded rows, accumulators, one reused set of values,
    # two query/key pairs, mixture weights and a 64-bit continuation.
    context = 2 * w + 2 * K * 4 + (2 * K * 3 + 8 + 2 if h else 0) + 8
    cache = (4 + 2) * 32
    return dict(
        heads=h,
        width=w,
        params=weights + w,
        model_bytes=model,
        snapshot_bytes=snapshots,
        slots_bytes=8 * context,
        lead_bytes=cache,
        bytes=model + snapshots + 8 * context + cache,
        **{f"{k}_{n}": v for n in (1, 2) for k, v in cost(h, w, n).items()},
    )


@lru_cache(maxsize=3)
def samples(split):
    return dataset(split)


@lru_cache(maxsize=3)
def credits(goal):
    data = samples(0)
    label = "residual" if goal == "residual" else "fast"
    ids = data[label]
    valid = (ids > 0) & (data[label + "_slack"] >= BASE)
    window = data["window"].astype("u8")[:, None, None]
    key = ids.astype("u8") | (window << 32)
    _, idx, freq = np.unique(key[valid], return_inverse=True, return_counts=True)
    y = np.zeros(ids.shape, "f")
    y[valid] = 1.0 / freq[idx]
    if goal != "timely":
        y *= data[label + "_pending"]
    return y


def fit(spec, seed):
    x = samples(0)
    return train(
        x["x"],
        x["mask"],
        credits(spec["goal"]),
        spec["heads"],
        spec["width"],
        seed,
        spec["lr"],
        [spec["epoch"]] if "epoch" in spec else EPOCHS,
    )


def policy(data, pred, spec):
    both = data["mask"][:, 1]
    active = both if spec["pairs_only"] else np.ones(len(both), bool)
    shape = (len(both), 2)
    choice = np.full(shape, REFERENCE, dtype="i4")
    delay = np.zeros(len(both), "i4")
    if pred is None:
        return choice, delay
    if spec["mode"] == "split":
        choice[active] = pred.argmax(2)[active]
    else:
        join = pred.sum(1) if spec["mode"] == "sum" else pred.max(1)
        best = np.where(both, join.argmax(1), pred[:, 0].argmax(1))
        choice[active] = best[active, None]
    choice[~both, 1] = choice[~both, 0]
    for n in (1, 2):
        delay[active & (both == (n == 2))] = cost(spec["heads"], spec["width"], n)["latency"]
    return choice, delay


def evaluate(data, pred, spec):
    chosen, delay = policy(data, pred, spec)
    split = chosen[:, 0] != chosen[:, 1]
    latency = BASE + delay[:, None] + np.stack([np.zeros_like(delay), split], axis=1)
    result = {
        "queries": len(chosen),
        "pairs": int(data["mask"][:, 1].sum()),
        "two_elements": int(split.sum()),
        "changed": int((chosen != REFERENCE).any(1).sum()),
        "delay": int(delay.sum()),
    }
    for label in ("fast", "residual"):

        def pick(key):
            return np.take_along_axis(data[label + key], chosen[:, :, None], axis=2)[:, :, 0]

        ids = pick("")
        valid = (ids > 0) & (pick("_slack") >= latency)
        tagged = ids.astype("u8") | (data["window"].astype("u8")[:, None] << 32)
        _, rows = np.unique(tagged[valid], return_index=True)
        result[label + "_targets"] = len(rows)
        result[label + "_cycles"] = int(pick("_pending")[valid][rows].sum())
        result[label + "_pairs"] = int(valid.all(1).sum())
    return result


def screen(cfg):
    h, w, goal, lr = cfg
    spec = {"family": FAMILY[h], "heads": h, "width": w, "goal": goal, "lr": lr}
    data = samples(1)
    rows = []
    for epoch, image in fit(spec, SEEDS[0]):
        pred = score(data["x"], data["mask"], image)
        for mode, paired in itertools.product(("sum", "max"), (True, False)):
            rule = dict(**spec, epoch=epoch, mode=mode, pairs_only=paired)
            rows.append(dict(**rule, **evaluate(data, pred, rule)))
    print("calibrated", cfg, flush=True)
    return rows


def choose(jobs):
    cfgs = list(itertools.product(range(len(FAMILY)), HIDDEN[-2:], GOALS, LEARNING))
    with ProcessPoolExecutor(jobs) as pool:
        screen_rows = [r for part in pool.map(screen, cfgs) for r in part]
    # Rank by Fast head-pending exposure of distinct timely targets on
    # calibration. Tie-break with target count, then lower cost and width.
    ranking = sorted(
        screen_rows, key=lambda r: (-r["fast_cycles"], -r["fast_targets"], r["delay"], r["width"])
    )
    write(OUT / "screen.csv", ranking)
    write(
        OUT / "cost.csv",
        [ledger(h, w) for h, w in itertools.product(range(len(FAMILY)), HIDDEN[-2:])],
    )
    rules = {}
    for h, f in enumerate(FAMILY):
        winner = next(r for r in ranking if r["heads"] == h)
        rules[f] = {k: winner[k] for k in list(winner)[:8]}
    freeze(OUT / "policy.json", rules)
    return rules


def check(data, path):
    z = np.column_stack((data["x"].reshape(-1, 32), data["mask"].sum(1))).astype("i1")
    output = subprocess.check_output([RAW / "check", path], input=z.tobytes())
    return np.frombuffer(output, "<i4").reshape(-1, 2, K)


def report(item):
    spec, seed, later = item
    family = spec["family"]
    data = samples(2 if later else 1)
    path = IMAGES / f"{family}_{seed}.txt"
    if not later:
        ((_, model),) = fit(spec, seed)
        export(path, model)
    y = check(data, path)
    if not later:
        assert np.array_equal(y, score(data["x"], data["mask"], model))
    assert not y[~data["mask"]].any()
    stamp = {
        "family": family,
        "seed": seed,
        "rows": len(y),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "logits": hashlib.sha256(y.tobytes()).hexdigest(),
    }
    rows = []
    for i, w in [(-1, "all"), *enumerate(LATER if later else EARLY)]:
        keep = slice(None) if i < 0 else data["window"] == i
        sample = {k: v[keep] for k, v in data.items()}
        pred = y[keep]
        for name in ("chosen", "split", "fixed", "first"):
            variant = spec
            output = pred
            if name == "fixed":
                output = None
            elif name == "split":
                variant = dict(spec, mode="split")
            elif name == "first":
                output = pred.copy()
                output[:, 1] = output[:, 0]
            rows.append(
                dict(
                    family=family,
                    variant=name,
                    seed=seed,
                    scope=w,
                    **evaluate(sample, output, variant),
                )
            )
    print(family, seed, rows[0]["fast_cycles"], flush=True)
    return stamp, rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--later", action="store_true")
    args = cli.parse_args()
    stage = "later" if args.later else "early"
    IMAGES.mkdir(parents=True, exist_ok=True)
    rules = json.loads((OUT / "policy.json").read_text()) if args.later else choose(args.jobs)
    with ProcessPoolExecutor(args.jobs) as pool:
        pairs = list(pool.map(report, itertools.product(rules.values(), SEEDS, [args.later])))
    stamps, groups = zip(*pairs, strict=True)
    if args.later:
        from route_trials import read

        assert [r["sha256"] for r in read(OUT / "early_images.csv")] == [
            r["sha256"] for r in stamps
        ]
    write(OUT / (stage + "_images.csv"), stamps)
    write(OUT / (stage + "_projection.csv"), [r for g in groups for r in g])


if __name__ == "__main__":
    main()
