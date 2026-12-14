"""Exploratory timing and ranking on admitted, positive consumer commits.

The label is shared credit over the signed direct-offset vocabulary. Each
architecture has the same dense readout. The finite GRU starts cold on each
window of history. Attention uses the current event as its only query.
"""

import argparse
import csv
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np
from address_history import NAMES, state_bits

STUDY = Path(__file__).resolve().parents[1]
RAW = STUDY / "raw/address"
OUT = STUDY / "measurement/address"
CONFIG = json.loads((STUDY / "measurement/neural/design.json").read_text())
DATA = {}


@dataclass(frozen=True)
class Shape:
    arch: str
    history: int
    width: int

    def layers(self, f, k, classes):
        h, w = self.history, self.width
        inputs = f
        if self.arch == "flat":
            inputs += h * k
        if self.arch == "tcn":
            assert h >= 2 and h & (h - 1) == 0
            for i in range(h.bit_length() - 1):
                yield 2 * (k if i == 0 else w), w
            inputs += w
        if self.arch == "gru":
            yield k + w, 2 * w
            yield k + w, w
            inputs += w
        if self.arch == "attention":
            yield f, w
            yield k, 2 * w
            inputs += w
        yield inputs, w
        yield w, classes

    def init(self, x, seq, y, rng):
        params = []
        for fan, units in self.layers(x.shape[1], seq.shape[-1], y.shape[1]):
            weight = rng.normal(0, math.sqrt(2 / fan), size=(fan, units)).astype("f")
            params.extend([weight, np.zeros(units, "f")])
        mass = y.sum(0, dtype="d") + 1
        params[-1][:] = np.log(mass / mass.sum())
        return params


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -20, 20)))


def clip(x):
    return np.clip(x, 0, 127 / 32)


def softmax(x):
    a = np.exp(x - x.max(axis=1, keepdims=True))
    return a / a.sum(axis=1, keepdims=True)


def concat(*parts):
    return np.concatenate(parts, axis=-1)


def predict(shape, p, x, seq):
    """Training pass and cache for backpropagation."""
    n, w = len(x), shape.width
    history = seq[:, -shape.history :] if shape.history else None
    cache = []
    if shape.arch == "flat":
        x = concat(x, history.reshape(n, -1))
    if shape.arch == "tcn":
        a = history
        for i in range(0, len(p) - 4, 2):
            z = a.reshape(-1, p[i].shape[0])
            a = clip(z @ p[i] + p[i + 1])
            cache.append((z, a))
        x = concat(x, a)
    if shape.arch == "gru":
        prev = np.zeros((n, w), x.dtype)
        for event in history.swapaxes(0, 1):
            valid = event[:, :1] > 0
            z = concat(event, prev)
            gates = sigmoid(z @ p[0] + p[1])
            reset, keep = gates[:, :w], gates[:, w:]
            candidate = concat(event, prev * reset)
            value = np.tanh(candidate @ p[2] + p[3])
            cache.append((valid, z, candidate, value, reset, keep, prev))
            prev = np.where(valid, keep * prev + (1 - keep) * value, prev)
        x = concat(x, prev)
    if shape.arch == "attention":
        q = x @ p[0] + p[1]
        z = history.reshape(-1, history.shape[-1])
        kv = (z @ p[2] + p[3]).reshape(n, -1, 2 * w)
        key, value = kv[:, :, :w], kv[:, :, w:]
        valid = history[:, :, 0] > 0
        score = (q[:, None] * key).sum(-1) / math.sqrt(w)
        weights = softmax(np.where(valid, score, -1e4)) * valid
        cache.append((x, z, q, key, value, weights))
        x = concat(x, (weights[:, :, None] * value).sum(1))
    hidden = clip(x @ p[-4] + p[-3])
    cache.append((x, hidden))
    return hidden @ p[-2] + p[-1], cache


def gradient(shape, p, cache, y, logits):
    """Cross entropy weighted by the credit assigned to each event and offset."""
    w = shape.width
    d = (softmax(logits) * y.sum(1, keepdims=True) - y) / len(y)
    x, z = cache[-1]
    grads = [None] * len(p)
    grads[-2:] = [z.T @ d, d.sum(0)]
    d = (d @ p[-2].T) * ((z > 0) & (z < 127 / 32))
    grads[-4:-2] = [x.T @ d, d.sum(0)]
    if shape.arch in ("mlp", "flat"):
        return grads
    dh = d @ p[-4][-w:].T
    if shape.arch == "tcn":
        for i in reversed(range(len(cache) - 1)):
            a, z = cache[i]
            dh = dh.reshape(z.shape) * ((z > 0) & (z < 127 / 32))
            grads[2 * i : 2 * i + 2] = [a.T @ dh, dh.sum(0)]
            if i:
                dh = dh @ p[2 * i].T
    if shape.arch == "gru":
        grads[:4] = [np.zeros_like(v) for v in p[:4]]
        for valid, a, candidate, value, reset, keep, prev in reversed(cache[:-1]):
            live = dh * valid
            dv = live * (1 - keep) * (1 - value * value)
            grads[2] += candidate.T @ dv
            grads[3] += dv.sum(0)
            drh = dv @ p[2][-w:].T
            dg = concat(drh * prev * reset * (1 - reset), live * (prev - value) * keep * (1 - keep))
            grads[0] += a.T @ dg
            grads[1] += dg.sum(0)
            dh = dh * (~valid) + live * keep + drh * reset + dg @ p[0][-w:].T
    if shape.arch == "attention":
        x, z, q, key, value, weights = cache[0]
        dv = dh[:, None] * weights[:, :, None]
        dw = (dh[:, None] * value).sum(-1)
        ds = weights * (dw - (dw * weights).sum(1, keepdims=True)) / math.sqrt(w)
        dq = (ds[:, :, None] * key).sum(1)
        dkv = concat(ds[:, :, None] * q[:, None], dv).reshape(-1, 2 * w)
        grads[:4] = [x.T @ dq, dq.sum(0), z.T @ dkv, dkv.sum(0)]
    return grads


def train(shape, x, seq, y, seed, lr, batch, epochs):
    rng = np.random.default_rng(seed)
    p = shape.init(x, seq, y, rng)
    moments = [[np.zeros_like(a) for a in p] for _ in range(2)]
    step = 0
    # One global factor keeps the relative event credit intact.
    y = y / y.sum(1).mean()
    for epoch in range(1, max(epochs) + 1):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch):
            rows = order[start : start + batch]
            logits, cache = predict(shape, p, x[rows], seq[rows])
            grads = gradient(shape, p, cache, y[rows], logits)
            step += 1
            rate = lr * math.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for a, g, m, v in zip(p, grads, *moments):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                a -= rate * m / (np.sqrt(v) + 1e-8)
        if epoch in epochs:
            yield epoch, p


def pack(p):
    """One power-of-two scale per INT8 weight matrix. Inputs use scale 1/32."""
    layers = []
    for w, b in zip(p[::2], p[1::2]):
        scale = max(abs(w).max() / 127, abs(b).max() * 32 / (2**22 - 1), 1e-12)
        e = math.ceil(math.log2(scale))
        weight = np.rint(w / (2.0**e)).astype("i1")
        bias = np.rint(b * 32 / (2.0**e)).astype("i4")
        bound = w.shape[0] * 128 * int(np.abs(weight).max()) + int(np.abs(bias).max())
        assert bound < 2**24
        layers.append((weight, bias, e))
    return layers


def signed(a):
    return np.clip(np.rint(a), -128, 127)


def unsigned(a):
    return np.clip(np.rint(a), 0, 127)


GATE = np.rint(128 * sigmoid(np.arange(-128, 128) / 16)).astype("f")
TANH = signed(128 * np.tanh(np.arange(-128, 128) / 16)).astype("f")
EXP = np.rint(255 * np.exp(-np.arange(256) / 16)).astype("f")


def integer(shape, layers, x, seq, exact=False):
    """INT8 dense and temporal arithmetic with 32-bit accumulation and LUTs.

    FP32 BLAS computes exact integer products within the checked bound.
    Set exact=True to force the independent INT32 matrix multiply.
    """
    dtype = np.int32 if exact else np.float32

    def layer(i, a, mode="relu"):
        weight, bias, e = layers[i]
        z = a.astype(dtype, copy=False) @ weight.astype(dtype) + bias.astype(dtype)
        if mode == "out":
            return z.astype("i4")
        z = z.astype("f") * (2.0**e)
        if mode == "lut":
            return signed(z * 0.5).astype("i4") + 128
        return signed(z) if mode == "linear" else unsigned(z)

    n, w = len(x), shape.width
    x = signed(x * 32)
    h = signed(seq[:, -shape.history :] * 32) if shape.history else None
    if shape.arch == "flat":
        x = concat(x, h.reshape(n, -1))
    if shape.arch == "tcn":
        z = h
        for i in range(len(layers) - 2):
            z = layer(i, z.reshape(-1, layers[i][0].shape[0]))
        x = concat(x, z)
    if shape.arch == "gru":
        prev = np.zeros((n, w), "f")
        for event in h.swapaxes(0, 1):
            gates = GATE[layer(0, concat(event, prev), "lut")]
            reset, keep = gates[:, :w], gates[:, w:]
            cand = concat(event, np.rint(reset * prev / 128))
            value = TANH[layer(1, cand, "lut")]
            new = np.rint((keep * (4 * prev) + (128 - keep) * value) / 512)
            prev = np.where(event[:, :1] > 0, new, prev)
        x = concat(x, prev)
    if shape.arch == "attention":
        q = layer(0, x, "linear")
        kv = layer(1, h.reshape(-1, h.shape[-1]), "linear").reshape(n, -1, 2 * w)
        key, value = kv[:, :, :w], kv[:, :, w:]
        # Fixed multiplier approximates the inverse square root in Q10.
        scale = round(1024 / math.sqrt(w))
        score = np.rint((q[:, None] * key).sum(-1, dtype="i4") * scale / (64 * 1024))
        valid = h[:, :, 0] > 0
        maximum = np.where(valid, score, -1e6).max(1, keepdims=True)
        weights = EXP[np.clip(maximum - score, 0, 255).astype("i4")] * valid
        numerator = (weights[:, :, None] * value).sum(1, dtype="i4")
        denominator = np.maximum(weights.sum(1, keepdims=True, dtype="i4"), 1)
        x = concat(x, np.rint(numerator / denominator).astype("f"))
    return layer(-1, layer(-2, x), "out")


def metrics(scores, y):
    """Ties prefer the lower vocabulary ID, in the same order for every model."""
    idx = np.arange(len(y))
    choice = scores.argmax(1)
    top = scores[idx, choice]
    positive = y > 0
    assert np.all(positive.any(1))
    # Stable ordering, including equal logits.
    order = np.argsort(-scores, axis=1, kind="stable")
    hits = np.take_along_axis(positive, order, axis=1)
    credit4 = np.take_along_axis(y, order[:, :4], axis=1)
    total = y.sum(dtype="d")
    return {
        "events": len(y),
        "weight": total,
        "top1": float(hits[:, 0].mean()),
        "top4": float(hits[:, :4].any(1).mean()),
        "credit1": y[idx, choice].sum(dtype="d") / total,
        "credit4": credit4.sum(dtype="d") / total,
        "mrr": float((1 / (1 + hits.argmax(1))).mean()),
        "tied": float(((scores == top[:, None]).sum(1) > 1).mean()),
    }


def cost(shape, layers, k):
    """Full suffix recomputation for each accepted commit, no sharing assumed.

    mac_cycles is an optimistic lower bound assuming 32 independent lanes.
    It excludes nonlinearities, comparisons, memory ports and score reduction.
    """
    h, w = shape.history, shape.width
    weights = sum(a.size for a, _, _ in layers)
    bias = sum(b.size for _, b, _ in layers)
    lut = 0
    ops = sum(a.size for a, _, _ in layers[-2:])
    extra = 0
    if shape.arch == "tcn":
        for i, (weight, _, _) in enumerate(layers[:-2]):
            ops += (h >> (i + 1)) * weight.size
    if shape.arch == "gru":
        lut = GATE.size + TANH.size
        ops += h * sum(a.size for a, _, _ in layers[:2])
        extra = 3 * w * h
    if shape.arch == "attention":
        lut = EXP.size
        ops += layers[0][0].size + h * layers[1][0].size + 2 * h * w
        extra = h
    return {
        "weights": weights,
        "biases": bias,
        "model_bytes": weights + 4 * bias + len(layers) + lut,
        "history_expanded_bytes": h * k,
        "feature_state_bits": state_bits(NAMES, h),
        "query_macs": ops,
        "elementwise_multiplies": extra,
        "mac_cycles": math.ceil(ops / CONFIG["mac_lanes"]),
    }


def save_image(path, shape, layers):
    image = {
        "arch": shape.arch,
        "history": shape.history,
        "width": shape.width,
        "exponents": [row[2] for row in layers],
    }
    for i, (w, b, _) in enumerate(layers):
        image[f"w{i}"] = w
        image[f"b{i}"] = b
    np.savez(path, **image)


def load_image(path):
    with np.load(path) as f:
        shape = Shape(str(f["arch"]), int(f["history"]), int(f["width"]))
        layers = [(f[f"w{i}"], f[f"b{i}"], int(e)) for i, e in enumerate(f["exponents"])]
    return shape, layers


def arrays(split):
    return tuple(DATA[f"{name}_{split}"] for name in ("x", "seq", "y"))


def infer(shape, layers, x, h):
    logits = []
    for i in range(0, len(x), 4096):
        logits.append(integer(shape, layers, x[i : i + 4096], h[i : i + 4096]))
    full = np.concatenate(logits)
    np.testing.assert_array_equal(full[:64], integer(shape, layers, x[:64], h[:64], exact=True))
    return full


def examples(src, splits):
    with np.load(src) as f:
        for split in splits:
            for field in ("x", "seq", "y"):
                key = f"{field}_{split}"
                value = f[key].astype("f", copy=False)
                assert np.isfinite(value).all()
                DATA[key] = value
            x, h, y = arrays(split)
            assert x.ndim == 2 and h.shape[0] == len(y) == len(x)
            assert y.shape[1] == 128 and (y >= 0).all() and np.all(y.sum(1) > 0)
            assert h.shape[1] == 16
            assert ((h[:, :, 0] == 0) | (h[:, :, 0] == 1)).all()
            print(split, x.shape, h.shape, y.shape, float(y.sum()), flush=True)


def checkpoint(shape, seed, lr, epoch):
    return (
        RAW
        / "temporal_models"
        / f"{shape.arch}_h{shape.history}_w{shape.width}_s{seed}_lr{lr}_e{epoch}.npz"
    )


def fit(task):
    shape, seed, lr, epochs = task
    x, h, y = arrays("train")
    xd, hd, yd = arrays("dev")
    result = []
    for epoch, params in train(shape, x, h, y, seed, lr, CONFIG["batch"], epochs):
        layers = pack(params)
        path = checkpoint(shape, seed, lr, epoch)
        save_image(path, shape, layers)
        logits = infer(shape, layers, xd, hd)
        result.append(
            dict(
                arch=shape.arch,
                history=shape.history,
                width=shape.width,
                seed=seed,
                lr=lr,
                epoch=epoch,
                **metrics(logits, yd),
                **cost(shape, layers, h.shape[-1]),
            )
        )
    return result


def write(name, rows):
    with (OUT / f"temporal_{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(name):
    with (OUT / f"temporal_{name}.csv").open() as f:
        return list(csv.DictReader(f))


def select(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("arch", "history", "width", "lr", "epoch"))
        groups.setdefault(key, []).append(row)
    summary = []
    for group in groups.values():
        r = {k: v for k, v in group[0].items() if k != "seed"}
        for k in ("top1", "top4", "credit1", "credit4", "mrr", "tied"):
            a = [b[k] for b in group]
            r[k] = mean(a)
            r[k + "_sd"] = float(np.std(a, ddof=1)) if len(a) > 1 else 0
        summary.append(dict(r, seeds=len(group)))
    for r in summary:
        family = [b for b in summary if b["arch"] == r["arch"]]
        r["selected"] = int(
            r is max(family, key=lambda b: (b["credit1"], -b["query_macs"], -b["model_bytes"]))
        )
    return summary


def evaluate(split, jobs):
    _x, _h, _y = arrays(split)
    chosen = [r for r in read("sweep") if int(r["selected"])]
    tasks = []
    for r in chosen:
        shape = Shape(r["arch"], int(r["history"]), int(r["width"]))
        for seed in CONFIG["replicas"][: int(r["seeds"])]:
            tasks.append((shape, seed, float(r["lr"]), int(r["epoch"]), split))
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork")) as pool:
        rows = list(pool.map(score_task, tasks))
    write(split, rows)
    for r in select(rows):
        print(
            split,
            r["arch"],
            r["history"],
            r["width"],
            "top1",
            round(r["top1"], 5),
            "credit1",
            round(r["credit1"], 5),
            "mac_cycles",
            r["mac_cycles"],
            flush=True,
        )


def score_task(task):
    shape, seed, lr, epoch, split = task
    x, h, y = arrays(split)
    path = checkpoint(shape, seed, lr, epoch)
    arch, layers = load_image(path)
    assert arch == shape
    logits = infer(shape, layers, x, h)
    top4 = np.argsort(-logits, axis=1, kind="stable")[:, :4]
    np.save(RAW / "temporal_models" / (path.stem + "_" + split + ".npy"), top4.astype("u1"))
    return dict(
        arch=shape.arch,
        history=shape.history,
        width=shape.width,
        seed=seed,
        lr=lr,
        epoch=epoch,
        **metrics(logits, y),
        **cost(shape, layers, h.shape[-1]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument(
        "--test", type=Path, help="Evaluate the locked family choices on the test arrays"
    )
    p.add_argument("--epochs", type=int, nargs="+", default=CONFIG["stream_epochs"])
    p.add_argument("--lr", type=float, nargs="+", default=CONFIG["lr"])
    p.add_argument("--width", type=int, nargs="+", default=CONFIG["hidden"][:2])
    p.add_argument("--history", type=int, nargs="+", default=[4, 8, 16])
    p.add_argument("--seeds", type=int, default=len(CONFIG["replicas"]))
    args = p.parse_args()
    if args.test:
        examples(args.test, ["test"])
        evaluate("test", args.jobs)
        return
    (RAW / "temporal_models").mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    examples(RAW / "temporal.npz", ["train", "dev"])
    tasks = []
    for arch in ("gru", "attention", "tcn", "flat", "mlp"):
        for h in sorted(args.history, reverse=True) if arch != "mlp" else [0]:
            for w in args.width:
                for lr in args.lr:
                    for seed in CONFIG["replicas"][: args.seeds]:
                        tasks.append((Shape(arch, h, w), seed, lr, args.epochs))
    rows = []
    with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("fork")) as pool:
        for i, batch in enumerate(pool.map(fit, tasks)):
            rows.extend(batch)
            if (i + 1) % 5 == 0:
                print("completed", i + 1, "of", len(tasks), flush=True)
    write("seeds", rows)
    write("sweep", select(rows))
    evaluate("dev", args.jobs)


if __name__ == "__main__":
    main()
