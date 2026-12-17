"""A shared encoder with up to two consumer queries per producer.

Each consumer's output scores the same list of future producer positions.
The loss normalizes across both consumers and all positions in one event.
A sibling can therefore raise the score of a position that benefits both.
Only training activations set the scales for integer inference.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

INPUTS = 16
DIM = 2
SCALE = np.float32(1 / np.sqrt(DIM))
BATCH = 1024
# Two-key softmax depends only on the logit difference. Store the lesser
# probability in Q8, then recover the other by subtracting it from 256.
LUT = np.rint(256 / (1 + np.exp(np.arange(128) / 16))).astype("u1")


@dataclass(frozen=True)
class Image:
    shift: int
    encoder: np.ndarray
    bias: np.ndarray
    direct: np.ndarray
    heads: tuple
    output_shift: int  # Common scale for analysis. Ranking cancels this factor.


def _initial(seed, heads, width, leads):
    rng = np.random.default_rng(seed)

    def draw(n, m, scale=1):
        return rng.normal(0, np.sqrt(scale / n), (n, m)).astype("f")

    params = [draw(INPUTS, width, 2), np.full(width, 0.1, "f"), draw(width, leads)]
    # Give every variant the same initial logits and training order. Distinct
    # Q and K draws break symmetry as the zero-initialized value paths learn.
    for _ in range(heads):
        params.extend((draw(width, DIM), draw(width, DIM), np.zeros((width, leads), "f")))
    return tuple(params)


def _loss_grad(x, mask, credit, params):
    n, _, leads = credit.shape
    w, bias, direct, *weights = params
    features = x.reshape(-1, INPUTS)
    e = np.clip(features @ w + bias, 0, 127 / 32)
    logits = (e @ direct).reshape(n, 2, leads)
    tape = []
    for i in range(0, len(weights), 3):
        q, k, v = weights[i : i + 3]
        query = (e @ q).reshape(n, 2, DIM)
        keys = (e @ k).reshape(n, 2, DIM)
        values = (e @ v).reshape(n, 2, leads)
        diff = keys[:, 0] - keys[:, 1]
        delta = np.einsum("nid,nd->ni", query, diff) * SCALE
        # sigmoid(delta) is exactly the probability on the first of two keys.
        z = np.exp(-np.abs(delta))
        p = np.where(delta >= 0, 1, z) / (1 + z)
        p[~mask[:, 0]] = 0
        p[~mask[:, 1]] = 1
        change = values[:, 0] - values[:, 1]
        logits += values[:, 1:] + p[:, :, None] * change[:, None]
        tape.append((q, k, v, query, diff, change, p))

    # One joint distribution gives the two lanes comparable logits. The
    # caller excludes events with no valid credit from the ranking task.
    logits[~mask] = -np.inf
    logits -= logits.max((1, 2), keepdims=True)
    mass = np.exp(logits)
    total = mass.sum((1, 2), keepdims=True)
    logits[~mask] = 0  # avoid 0 * -inf when reporting the loss
    loss = -(credit * (logits - np.log(total))).sum() / n
    dz = (mass / total * credit.sum((1, 2), keepdims=True) - credit) / n
    flat = dz.reshape(-1, leads)
    de = flat @ direct.T
    grads = [e.T @ flat]
    for q, k, v, query, diff, change, p in tape:
        dv0 = np.einsum("ni,nil->nl", p, dz)
        dv = np.stack((dv0, dz.sum(1) - dv0), axis=1).reshape(-1, leads)
        dp = np.einsum("nil,nl->ni", dz, change)
        dd = dp * p * (1 - p) * SCALE
        dq = (dd[:, :, None] * diff[:, None]).reshape(-1, DIM)
        dk0 = np.einsum("ni,nid->nd", dd, query)
        dk = np.stack((dk0, -dk0), axis=1).reshape(-1, DIM)
        de += dq @ q.T + dk @ k.T + dv @ v.T
        grads.extend((e.T @ dq, e.T @ dk, e.T @ dv))
    de *= (e > 0) & (e < 127 / 32)
    return loss, (features.T @ de, de.sum(0), *grads)


def train(x, mask, y, heads, width, seed, lr, epochs):
    """Yield an integer Image at each requested Adam checkpoint."""
    assert x.shape == (len(y), 2, INPUTS) and y.shape[:2] == mask.shape == x.shape[:2]
    mask = np.asarray(mask, dtype=bool)
    assert np.all(y >= 0) and not y[~mask].any()
    keep = y.sum((1, 2)) > 0
    if not keep.any():
        raise ValueError("No candidate earned utility credit")
    x, mask = x[keep], mask[keep]
    credit = y[keep].astype("f")
    # Preserve the relative total utility of every event.
    credit *= len(credit) / credit.sum()
    features = x.astype("f") / 32
    rng = np.random.default_rng(seed)
    params = _initial(seed, heads, width, y.shape[2])
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0
    for epoch in range(1, max(epochs) + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), BATCH):
            ids = order[start : start + BATCH]
            _, grads = _loss_grad(features[ids], mask[ids], credit[ids], params)
            step += 1
            alpha = lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for p, g, m, v in zip(params, grads, first, second, strict=True):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                p -= alpha * m / (np.sqrt(v) + 1e-8)
        if epoch in epochs:
            yield epoch, _image(x[mask].astype("i4"), params)


def _bytes(w):
    peak = np.abs(w).max()
    exponent = int(np.floor(np.log2(127 / peak))) if peak else 0
    return np.rint(w * 2.0**exponent).astype("i4"), exponent


def _shift(z, bits):
    if bits <= 0:
        return z * (1 << -bits)
    return (z + (1 << (bits - 1))) >> bits


def _project(w, e):
    weights, exponent = _bytes(w)
    peak = int(np.abs(e @ weights).max())
    shift = max(1, int(np.ceil(np.log2(max(1, peak) / 127))))
    return weights, shift, exponent - shift


def _image(active, params):
    w, bias, direct, *weights = params
    encoder, shift = _bytes(w)
    b = np.rint(bias * (32 * 2.0**shift)).astype("i4")
    e = np.clip(_shift(active @ encoder + b, shift), 0, 127)
    # Direct and value scores are added in one accumulator.
    outputs, out_shift = _bytes(np.stack([direct, *weights[2::3]]))
    heads = []
    for h in range(len(outputs) - 1):
        q, rq, eq = _project(weights[3 * h] * SCALE, e)
        k, rk, ek = _project(weights[3 * h + 1], e)
        # Two Q5 operands, followed by a Q4 softmax difference.
        heads.append((rq, rk, eq + ek + 2 * 5 - 4, q, k, outputs[h + 1]))
    return Image(shift, encoder, b, outputs[0], tuple(heads), out_shift + 5 + 8)


def _integer(x, mask, image):
    n = len(x)
    e = np.clip(_shift(x.reshape(-1, INPUTS) @ image.encoder + image.bias, image.shift), 0, 127)
    result = (256 * (e @ image.direct)).reshape(n, 2, -1)
    for rq, rk, right, q, k, v in image.heads:
        query = np.clip(_shift(e @ q, rq), -127, 127).reshape(n, 2, DIM)
        keys = np.clip(_shift(e @ k, rk), -127, 127).reshape(n, 2, DIM)
        delta = np.einsum("nid,nd->ni", query, keys[:, 0] - keys[:, 1])
        diff = _shift(delta.astype("i8"), right)
        small = LUT[np.minimum(np.abs(diff), len(LUT) - 1)].astype("i4")
        left = np.where(diff >= 0, 256 - small, small)
        left[~mask[:, 0]] = 0
        left[~mask[:, 1]] = 256
        values = (e @ v).reshape(n, 2, -1)
        result += 256 * values[:, 1:] + left[:, :, None] * (values[:, 0] - values[:, 1])[:, None]
    result[~mask] = 0
    return result


def score(x, mask, image):
    """Exact signed integer logits for every valid (consumer, position) pair."""
    result = np.empty((len(x), 2, image.direct.shape[1]), "i4")
    mask = np.asarray(mask, dtype=bool)
    for start in range(0, len(x), BATCH):
        rows = slice(start, start + BATCH)
        result[rows] = _integer(x[rows].astype("i4"), mask[rows], image)
    return result


def export(file, image):
    """Write input-major matrices in the same order as the live dual1 decoder."""
    with Path(file).open("w") as f:
        width, leads = image.direct.shape
        print("dual1", len(image.heads), width, leads, image.shift, file=f)
        print(*image.encoder.ravel(), file=f)
        print(*image.bias, file=f)
        print(*image.direct.ravel(), file=f)
        if image.heads:
            print(*LUT, file=f)
        for rq, rk, right, q, k, v in image.heads:
            print(rq, rk, right, file=f)
            print(*q.ravel(), file=f)
            print(*k.ravel(), file=f)
            print(*v.ravel(), file=f)
