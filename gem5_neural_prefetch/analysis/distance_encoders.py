"""Small causal distance models over a common snapshot of earlier commit state."""

import argparse
import csv
import itertools
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from statistics import mean, stdev

import numpy as np
from address_data import CFG, FROZEN, SEEDS
from address_temporal import pack
from third_output_extract import REPORT, WORK

FAMILIES = ("mlp", "deep", "residual", "cnn", "tcn")
DATA = {}
LIMIT = 127 / 32


@dataclass(frozen=True)
class Model:
    kind: str
    width: int
    channels: int = 0

    def layout(self, f, bins):
        # Temporal filters reduce pairs (dilations 1, 2, 4) toward the query.
        # Spatial filters slide along neighboring distance bins only.
        h, c = self.width, self.channels
        dim = f
        if self.kind == "cnn":
            yield 3, c, bins
            dim += bins * c
        if self.kind == "tcn":
            for step in [4, 2, 1]:
                yield 2 * (f if step == 4 else c), c, step
            dim += c
        yield dim, h, 1
        if self.kind in ("deep", "residual"):
            yield h, h, 1
        yield h, bins + 1, 1

    def init(self, f, bins, y, rng):
        params = []
        for d, n, _ in self.layout(f, bins):
            params.extend(
                [(rng.normal(size=(d, n)) * math.sqrt(2 / (d + n))).astype("f"), np.zeros(n, "f")]
            )
        mass = y.sum(0, dtype="d") + 1
        p = np.log(mass / mass.sum())
        params[-1][:] = p - p.mean()
        return params


def conv_input(x, bins):
    v = np.pad(x[:, :bins], [(0, 0), (1, 1)])
    return np.stack([v[:, i : i + bins] for i in range(3)], axis=2).reshape(-1, 3)


def forward(s, p, x, history, integer=False, exact=False):
    n = len(x)
    cache = []
    idx = 0
    bins = (p[-1][1].size if integer else p[-1].size) - 1
    dtype = "i4" if exact else "f"

    def code(a):
        return np.clip(np.rint(a * 32), -128, 127).astype(dtype)

    if integer:
        x = code(x)
        if s.kind == "tcn":
            history = code(history)

    def layer(a, residual=False, last=False):
        nonlocal idx
        if integer:
            w, b, e = p[idx]
            z = a @ w.astype(dtype) + b.astype(dtype)
            if last:
                return np.clip(np.rint(z * 2.0 ** (e - 1)), -128, 128).astype("i2")
            # Round after the residual addition. The skip is in the same Q5 units.
            z = z * (2.0**e)
            if residual:
                z += a
            idx += 1
            return np.clip(np.rint(z), 0, 127).astype(dtype)
        z = a @ p[2 * idx] + p[2 * idx + 1]
        if residual:
            z += a
        v = z if last else np.clip(z, 0, LIMIT)
        cache.append((a, v, residual))
        idx += 1
        return v

    if s.kind == "cnn":
        conv = layer(conv_input(x, bins))
        x = np.column_stack((x, conv.reshape(n, -1)))
    if s.kind == "tcn":
        h = history
        for _ in range(3):
            h = layer(h.reshape(-1, 2 * h.shape[-1]))
        x = np.column_stack((x, h))
    h = layer(x)
    if s.kind in ("deep", "residual"):
        h = layer(h, residual=s.kind == "residual")
    return layer(h, last=True), cache


def gradients(s, p, cache, z, y):
    prob = np.exp(z - z.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    d = (prob * y.sum(1, keepdims=True) - y) / len(y)
    grad = [None] * len(p)
    for i in reversed(range(len(cache))):
        x, h, residual = cache[i]
        if i != len(cache) - 1:
            if s.channels and h.shape != d.shape:
                # The temporal or spatial branch was concatenated after raw features.
                if i == (0 if s.kind == "cnn" else 2):
                    d = d[:, -h.size // len(y) :]
                d = d.reshape(h.shape)
            d = d * ((h > 0) & (h < LIMIT))
        grad[2 * i] = x.T @ d
        grad[2 * i + 1] = d.sum(0)
        if i:
            incoming = d @ p[2 * i].T
            d = incoming + d if residual else incoming
    return grad


def train(s, x, history, y, seed, lr, epochs):
    rng = np.random.default_rng(seed)
    p = s.init(x.shape[1], y.shape[1] - 1, y, rng)
    m = [np.zeros_like(a) for a in p]
    v = [np.zeros_like(a) for a in p]
    batch = CFG["batch"]
    count = 0
    for ep in range(1, max(epochs) + 1):
        order = rng.permutation(len(x))
        for j in range(0, len(x), batch):
            ids = order[j : j + batch]
            z, cache = forward(s, p, x[ids], history[ids] if s.kind == "tcn" else None)
            gs = gradients(s, p, cache, z, y[ids])
            count += 1
            rate = lr * math.sqrt(1 - 0.999**count) / (1 - 0.9**count)
            for a, g, u, w in zip(p, gs, m, v, strict=True):
                u *= 0.9
                u += 0.1 * g
                w *= 0.999
                w += 0.001 * g * g
                a -= rate * u / (np.sqrt(w) + 1e-8)
        if ep in epochs:
            yield ep, pack(p)


def softmax_ap(y, margin):
    pos = np.bincount(margin + 256, weights=y, minlength=513)[::-1]
    n = np.bincount(margin + 256, minlength=513)[::-1]
    return float((pos * (pos.cumsum() / np.maximum(n.cumsum(), 1))).sum() / max(1, pos.sum()))


def evaluate(z, y, cut=None):
    # The confidence margin is in sixteenth-logit units. Equal scores stay tied.
    winner = z[:, :-1].argmax(1)
    idx = np.arange(len(z))
    margin = z[idx, winner] - z[:, -1]
    earned = y[idx, winner]
    positive = y[:, -1] == 0
    possible = y[:, :-1].max(1).sum(dtype="d")
    if cut is None:
        credit = np.bincount(margin + 256, weights=earned, minlength=514)[::-1].cumsum()
        n = np.bincount(margin + 256, minlength=514)[::-1].cumsum()
        curve = credit / max(possible, 1e-9) - n / len(z)
        cut = int(257 - np.argmax(curve))
    emit = margin >= cut
    hit = emit & (earned > 0)
    ratio = float(earned[emit].sum(dtype="d") / max(possible, 1e-9))
    return {
        "cut": cut,
        "events": len(z),
        "positive": int(positive.sum()),
        "sent": int(emit.sum()),
        "send_rate": float(emit.mean()),
        "top1": float((earned > 0).sum() / max(1, positive.sum())),
        "hit": int(hit.sum()),
        "precision": float(hit.sum() / max(1, emit.sum())),
        "recall": float(hit.sum() / max(1, positive.sum())),
        "no_send_recall": float((~emit & ~positive).sum() / max(1, (~positive).sum())),
        "no_send_precision": float((~emit & ~positive).sum() / max(1, (~emit).sum())),
        "ap": softmax_ap(positive, margin),
        "unmasked": float(earned.sum(dtype="d") / max(possible, 1e-9)),
        "utility": ratio,
        "score": ratio - float(emit.mean()),
    }


def resources(s, f, bins):
    shapes = list(s.layout(f, bins))
    weights = sum(k * n for k, n, _ in shapes)
    biases = sum(n for k, n, _ in shapes)
    macs = sum(k * n * steps for k, n, steps in shapes)
    groups = CFG["mac_lanes"] // 8
    ii = sum(math.ceil(k / 8) * math.ceil(n * steps / groups) for k, n, steps in shapes)
    latency = ii + len(shapes) - 1 + math.ceil(math.log2(bins + 1) / 3)
    return {
        "parameters": weights + biases,
        "model_bytes": weights + 4 * biases + len(shapes) + 2,
        "history_bytes": 8 * f * FROZEN["state"]["slots"] if s.kind == "tcn" else 0,
        "macs": macs,
        "residual_adds": s.width if s.kind == "residual" else 0,
        "ii": ii,
        "latency": latency,
    }


def write(name, rows):
    REPORT.mkdir(exist_ok=True, parents=True)
    with (REPORT / f"encoders_{name}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def extract(split):
    return tuple(DATA[f"{key}_{split}"] for key in ("x", "history", "y"))


def encode(img):
    return json.dumps([[a.tolist(), b.tolist(), int(e)] for a, b, e in img], separators=(",", ":"))


def decode(serial):
    return [(np.array(a, "i1"), np.array(b, "i4"), int(e)) for a, b, e in json.loads(serial)]


def fit_one(task):
    s, seed, lr = task
    x, h, y = extract("train")
    dx, dh, dy = extract("dev")
    meta = resources(s, x.shape[1], y.shape[1] - 1)
    out = []
    for ep, img in train(s, x, h, y, seed, lr, CFG["stream_epochs"]):
        z, _ = forward(s, img, dx, dh, True)
        results = evaluate(z, dy)
        key = f"{s.kind}_{s.width}_{s.channels}_{lr}_{ep}"
        out.append(
            dict(
                key=key,
                **asdict(s),
                seed=seed,
                lr=lr,
                epoch=ep,
                **meta,
                **results,
                image=encode(img),
            )
        )
    return out


def summarize(rows, selected=False):
    stats = []
    groups = {}
    for r in rows:
        groups.setdefault(r["key"], []).append(r)
    for g in groups.values():
        row = {
            k: v
            for k, v in g[0].items()
            if k not in ("seed", "cut", "image", "positive", "sent", "hit")
        }
        for key in [
            "send_rate",
            "top1",
            "precision",
            "recall",
            "no_send_recall",
            "no_send_precision",
            "ap",
            "unmasked",
            "utility",
            "score",
        ]:
            v = [r[key] for r in g]
            row[key] = mean(v)
            row[key + "_sd"] = stdev(v) if len(v) > 1 else 0
        row["seeds"] = len(g)
        row["selected"] = int(selected)
        stats.append(row)
    return stats


def evaluate_test(args):
    record = args.copy()
    s = Model(**{k: record[k] for k in ["kind", "width", "channels"]})
    img = decode(record.pop("image"))
    x, h, y = extract("test")
    z, _ = forward(s, img, x, h, True)
    exact, _ = forward(s, img, x, h, True, True)
    assert np.array_equal(z, exact)
    record.update(evaluate(z, y, record["cut"]))
    return record


def main(jobs):
    with np.load(WORK / "architecture.npz") as data:
        DATA.update(dict(data))
    _x, _h, _y = extract("train")
    for split in ["train", "dev", "test"]:
        features, history, target = extract(split)
        assert features.shape[1] == target.shape[1] + 2
        assert history.shape == (len(features), 8, features.shape[1])
        assert ((target[:, -1] == 1) == (target[:, :-1].sum(axis=1) == 0)).all()
        print(
            split, features.shape, history.shape, target.shape, np.mean(target[:, -1]), flush=True
        )
    models = [
        Model(k, w, c)
        for k in FAMILIES
        for w in CFG["hidden"][:2]
        for c in (CFG["stream_channels"] if k in ("tcn", "cnn") else [0])
    ]
    tasks = list(itertools.product(models, SEEDS, CFG["lr"]))
    print(len(tasks), "training jobs", flush=True)
    records = []
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork")) as pool:
        for i, rows in enumerate(pool.map(fit_one, tasks)):
            records.extend(rows)
            if i % 10 == 0:
                print(i, len(tasks), flush=True)
        dev = summarize(records)
        selected = []
        for kind in FAMILIES:
            best = max(
                (r for r in dev if r["kind"] == kind),
                key=lambda r: (r["score"], -r["macs"], -r["model_bytes"]),
            )
            best["selected"] = 1
            selected.extend(r for r in records if r["key"] == best["key"])
        write("sweep", dev)
        write("weights", selected)
        write("dev", [{k: v for k, v in r.items() if k != "image"} for r in records])
        holdout = list(pool.map(evaluate_test, selected))
    write("later", holdout)
    summary = summarize(holdout, selected=True)
    write("summary", summary)
    for r in summary:
        print(
            r["kind"], r["score"], r["macs"], r["latency"], r["utility"], r["send_rate"], flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=10)
    main(p.parse_args().jobs)
