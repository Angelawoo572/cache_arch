"""Rank candidate element positions after B admits a producer.

Each trigger gets one choice, so only relative scores matter. Train on the
distribution of shared timely credit across positions, weighting that loss
by the trigger's total credit. A trigger without credit has no ranking label.
"""

from dataclasses import dataclass
from math import ceil

import numpy as np
from route_attention import DIM, LUT, SCALE, _bytes, _project, _shift
from route_fit import LANES

QUERY, KEY, HIDDEN = 15, 8, 4
HEADS = {"mlp": 0, "one": 1, "two": 2}
BATCH = 1024


@dataclass(frozen=True)
class Model:
    kind: str
    params: tuple


def _initial(seed, kind):
    rng = np.random.default_rng([seed, 1])

    def weights(width, out, factor=1):
        return rng.normal(0, np.sqrt(factor / width), (width, out)).astype("f")

    if kind == "mlp":
        w = weights(QUERY + KEY, HIDDEN, 2)
        return w[:QUERY], w[QUERY:], np.full(HIDDEN, 0.1, "f"), weights(HIDDEN, 1).ravel()
    # The first head starts identically in both attention controls.
    pairs = [(weights(QUERY, DIM), weights(KEY, DIM)) for _ in range(HEADS[kind])]
    return tuple(np.column_stack(part) for part in zip(*pairs))


def _softmax(z):
    offset = z - z.max(axis=-1, keepdims=True)
    exp = np.exp(offset)
    total = exp.sum(axis=-1, keepdims=True)
    return exp / total, offset - np.log(total)


def _loss_grad(kind, x, keys, credit, params):
    n, k = credit.shape
    positions = keys.reshape(-1, KEY)
    if kind == "mlp":
        w, u, b, v = params
        current = x @ w + b
        hidden = np.clip((positions @ u).reshape(n, k, HIDDEN) + current[:, None], 0, 127 / 32)
        flat = hidden.reshape(-1, HIDDEN)
        p, logp = _softmax((flat @ v).reshape(n, k))
        dz = (p * credit.sum(1, keepdims=True) - credit) / n
        dh = dz.reshape(-1, 1) * v * ((flat > 0) & (flat < 127 / 32))
        common = dh.reshape(n, k, HIDDEN).sum(1)
        grad = (x.T @ common, positions.T @ dh, common.sum(0), flat.T @ dz.ravel())
    else:
        w, u = params
        h = HEADS[kind]
        q = (x @ w).reshape(n, h, DIM)
        z = (positions @ u).reshape(n, k, h, DIM)
        p, lp = _softmax(np.einsum("nhd,nkhd->nhk", q, z) * SCALE)
        if h == 1:
            logp = lp[:, 0]
            share = credit[:, None]
        else:
            # The objective is log(mean(p)), so each head receives credit
            # proportional to its probability for this particular position.
            peak = lp.max(axis=1)
            mass = np.exp(lp - peak[:, None])
            total = mass.sum(axis=1)
            logp = peak + np.log(total / h)
            share = mass * (credit / total)[:, None]
        dz = (p * share.sum(2, keepdims=True) - share) * (SCALE / n)
        dq = np.einsum("nhk,nkhd->nhd", dz, z)
        dk = np.einsum("nhk,nhd->nkhd", dz, q)
        grad = (x.T @ dq.reshape(n, -1), positions.T @ dk.reshape(n * k, -1))
    return -(credit * logp).sum() / n, grad


def _image(kind, x, keys, params):
    if kind == "mlp":
        w, u, b, v = params
        matrix, shift = _bytes(np.vstack((w, u)))
        bias = np.rint(b * (32 * 2.0**shift)).astype("i4")
        out, _ = _bytes(v)
        return Model(kind, (shift, matrix[:QUERY], matrix[QUERY:], bias, out))
    heads = []
    # Projection shifts come only from training activations. The inputs are
    # Q5, and the difference between softmax scores indexes the Q4 exp table.
    for i in range(HEADS[kind]):
        sl = slice(i * DIM, (i + 1) * DIM)
        q, rq, eq = _project(params[0][:, sl] * SCALE, x)
        k, rk, ek = _project(params[1][:, sl], keys.reshape(-1, KEY))
        heads.append((rq, rk, eq + ek + 2 * 5 - 4, q, k))
    return Model(kind, tuple(heads))


def train(x, keys, reward, seed, kind, lr, epochs):
    """Yield one quantized model at each requested epoch."""
    keep = reward.sum(1) > 0
    if not keep.any():
        raise ValueError("No positions earned credit in the training split")
    x, keys = x[keep], keys[keep]
    credit = reward[keep].astype("f")
    # r_ij = (r_ij / row_sum_i) * row_sum_i. One global normalization keeps
    # the gradient scale stable without making low-credit rows count equally.
    credit *= len(credit) / credit.sum()
    a, k = x.astype("f") / 32, keys.astype("f") / 32
    rng = np.random.default_rng(seed)
    params = _initial(seed, kind)
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0
    for epoch in range(1, max(epochs) + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), BATCH):
            ids = order[start : start + BATCH]
            _, grads = _loss_grad(kind, a[ids], k[ids], credit[ids], params)
            step += 1
            alpha = lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for p, g, m, v in zip(params, grads, first, second):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                p -= alpha * m / (np.sqrt(v) + 1e-8)
        if epoch in epochs:
            yield epoch, _image(kind, x, keys, params)


def _integer(model, x, keys):
    if model.kind == "mlp":
        shift, w, u, b, v = model.params
        partial = x @ w + b
        hidden = np.clip(_shift(keys @ u + partial[:, None], shift), 0, 127)
        return hidden @ v
    weights = []
    for rq, rk, shift, w, u in model.params:
        q = np.clip(_shift(x @ w, rq), -127, 127)
        k = np.clip(_shift(keys @ u, rk), -127, 127)
        dot = np.einsum("nd,nkd->nk", q, k)
        if model.kind == "one":
            # A single softmax preserves order, so keep the full integer dot.
            return dot
        z = _shift(dot.astype("i8"), shift)
        index = np.minimum(z.max(axis=1, keepdims=True) - z, len(LUT) - 1)
        weights.append(LUT[index].astype("i4"))
    # Cancel the positive denominator shared by every position in this row.
    # This ranks the exact mean of the two normalized LUT distributions.
    a, b = weights
    return a * b.sum(1, keepdims=True, dtype="i4") + b * a.sum(1, keepdims=True, dtype="i4")


def predict(model, x, keys):
    """Integer within-query scores. Higher wins. Break ties in input order."""
    scores = np.empty(keys.shape[:2], "i4")
    for start in range(0, len(x), BATCH):
        sl = slice(start, start + BATCH)
        scores[sl] = _integer(model, x[sl].astype("i4"), keys[sl].astype("i4"))
    return scores


def serialize(model):
    """One field1 descriptor with input-major matrices and optional LUT."""
    fields = ["field1", model.kind]
    if model.kind == "mlp":
        shift, w, u, bias, v = model.params
        fields.extend([shift, *w.ravel(), *u.ravel(), *bias, *v])
    else:
        for rq, rk, shift, q, k in model.params:
            fields.extend([rq, rk, shift, *q.ravel(), *k.ravel()])
        if model.kind == "two":
            fields.extend(LUT)
    return " ".join(map(str, fields))


def parse(text):
    version, kind, *values = text.split()
    if version != "field1":
        raise ValueError(version)
    src = map(int, values)

    def take(*shape):
        return np.fromiter(src, "i4", count=int(np.prod(shape))).reshape(shape)

    if kind == "mlp":
        params = (next(src), take(QUERY, HIDDEN), take(KEY, HIDDEN), take(HIDDEN), take(HIDDEN))
    else:
        params = tuple(
            (next(src), next(src), next(src), take(QUERY, DIM), take(KEY, DIM))
            for _ in range(HEADS[kind])
        )
        if kind == "two" and not np.array_equal(take(len(LUT)), LUT):
            raise ValueError("Different field1 exponential table")
    if next(src, None) is not None:
        raise ValueError("Trailing model fields")
    return Model(kind, params)


def cost(model, k=8):
    """One isolated decision on 32 byte MAC lanes, including the final argmax.

    Inputs and scratch are charged once. No persistent per-PC state is needed.
    The estimate starts after the candidate features have become available.
    """
    rank = (k - 1).bit_length()
    h = HEADS[model.kind]
    lut = len(LUT) if h == 2 else 0
    reads = mix = 0
    if not h:
        params = (QUERY + KEY + 2) * HIDDEN
        stored = params + 3 * HIDDEN + 1  # wide biases and one shift
        scratch = 4 * HIDDEN + k * HIDDEN + 4 * k
        macs = QUERY * HIDDEN + k * (KEY + 1) * HIDDEN
        ii = (
            ceil(QUERY * HIDDEN / LANES) + ceil(k * KEY * HIDDEN / LANES) + ceil(k * HIDDEN / LANES)
        )
        latency = ii + 1 + rank  # cached query add and clipped activation
    else:
        params = h * (QUERY + KEY) * DIM
        stored = params + h * 3 + lut
        scratch = (1 + k) * DIM + 4 * k
        macs = h * (QUERY + k * KEY + k) * DIM
        dots = ceil(QUERY * DIM / LANES) + ceil(k * KEY * DIM / LANES) + ceil(k * DIM / LANES)
        ii = h * dots
        if h == 2:
            # One shared LUT port. Serialize heads, with a running byte sum.
            # Each 8 x (8+logK) product uses two byte partials at K=8.
            reads = h * k
            total_bytes = ceil((255 * k).bit_length() / 8)
            mix = h * k * total_bytes
            macs += mix
            scratch += h * (k + total_bytes)
            ii += h * (1 + rank + 1 + k) + ceil(mix / LANES)
        latency = ii + 1 + rank
    working = QUERY + k * KEY + scratch
    return {
        "parameters": params,
        "macs": macs,
        "ii": ii,
        "latency": latency,
        "model_bytes": stored,
        "working_bytes": working,
        "bytes": stored + working,
        "lut_bytes": lut,
        "lut_reads": reads,
        "mix_macs": mix,
    }
