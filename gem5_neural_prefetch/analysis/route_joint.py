"""Offline test of B history at the local Indicator.

All arms start from the same local MLP. A memory reader uses a local query
and four earlier B tokens. The token itself is the value. With no position
embedding, only the recorded features (including age) can distinguish tokens.
"""

from dataclasses import dataclass
from math import ceil

import numpy as np
from brain_c_fit import credit, encode
from route_attention import DIM, LUT, SCALE, _project, _shift
from route_fit import INPUTS, LANES, resources

LOCAL = len(INPUTS["local"]["no_time"])
STEPS, FEATURES, HIDDEN = 4, 8, 8
HEADS = {"local": 0, "latest": 0, "mean": 0, "one": 1, "two": 2}


@dataclass(frozen=True)
class Model:
    kind: str
    readout: tuple
    readers: tuple


def _latest(hist, valid):
    # argmax on the reversed mask also handles gaps in a partially filled row.
    index = STEPS - 1 - np.argmax(valid[:, ::-1], axis=1)
    return np.where(valid.any(1)[:, None], hist[np.arange(len(hist)), index], 0)


def _weights(ids):
    pos = ids > 0
    assert pos.any() and not pos.all()
    weights = np.where(pos, credit(ids), 1.0).astype("f")
    for mask in (pos, ~pos):
        weights[mask] *= len(ids) / (2 * weights[mask].sum())
    return pos.astype("f"), weights


def _initial(kind, seed):
    # Preserve route_fit's exact initialization and sample permutations.
    rng = np.random.default_rng(seed)
    w = rng.normal(0, np.sqrt(2 / LOCAL), (LOCAL, HIDDEN)).astype("f")
    b = np.full(HIDDEN, 0.1, "f")
    v = rng.normal(0, np.sqrt(2 / HIDDEN), HIDDEN).astype("f")
    d = np.zeros(1, "f")
    if kind == "local":
        return (w, b, v, d), rng
    extra = np.random.default_rng([seed, 1])
    h = HEADS[kind]
    width = FEATURES * max(1, h)
    added = extra.normal(0, np.sqrt(2 / (LOCAL + width)), (width, HIDDEN)).astype("f")
    params = (np.vstack((w, added)), b, v, d)
    if h:
        q = extra.normal(0, np.sqrt(1 / LOCAL), (LOCAL, DIM * h)).astype("f")
        k = extra.normal(0, np.sqrt(1 / FEATURES), (FEATURES, DIM * h)).astype("f")
        params += (q, k)
    return params, rng


def _read(x, hist, valid, q, k):
    n, h = len(x), q.shape[1] // DIM
    queries = (x @ q).reshape(n, h, DIM)
    keys = (hist.reshape(-1, FEATURES) @ k).reshape(n, STEPS, h, DIM)
    z = np.einsum("nhd,nthd->nht", queries, keys) * SCALE
    z = np.where(valid[:, None, :], z, -np.inf)
    p = np.exp(z - z.max(2, keepdims=True, initial=np.finfo("f").min))
    p /= np.where(valid.any(1)[:, None, None], p.sum(2, keepdims=True), 1)
    pooled = np.einsum("nht,ntf->nhf", p, hist)
    return np.column_stack((x, pooled.reshape(n, h * FEATURES))), queries, keys, p


def _grad(x, hist, valid, labels, weights, params):
    w, b, v, d, *reader = params
    if reader:
        a, queries, keys, p = _read(x, hist, valid, *reader)
    else:
        a = x
    hidden = np.clip(a @ w + b, 0, 127 / 32)
    logit = hidden @ v + d
    pred = 1 / (1 + np.exp(-np.clip(logit, -30, 30)))
    dz = (pred - labels) * weights / len(x)
    dh = (dz[:, None] * v) * ((hidden > 0) & (hidden < 127 / 32))
    gradients = (a.T @ dh, dh.sum(0), hidden.T @ dz, dz.sum())
    if reader:
        # Backpropagate through the value mixture and the masked softmax.
        dv = (dh @ w[LOCAL:].T).reshape(len(x), p.shape[1], FEATURES)
        dp = np.einsum("nhf,ntf->nht", dv, hist)
        ds = p * (dp - (p * dp).sum(2, keepdims=True)) * SCALE
        dq = np.einsum("nht,nthd->nhd", ds, keys)
        dk = np.einsum("nht,nhd->nthd", ds, queries)
        gradients += (
            x.T @ dq.reshape(len(x), -1),
            hist.reshape(-1, FEATURES).T @ dk.reshape(len(x) * STEPS, -1),
        )
    return logit, gradients


def _image(kind, x, hist, valid, params):
    readers = []
    if HEADS[kind]:
        # Calibrate projected bytes on training activations only. Ignore
        # invalid tokens even if their storage contains nonzero stale bytes.
        active = x[valid.any(1)].astype("i4")
        tokens = hist[valid].astype("i4")
        if not len(active):
            active = np.zeros((1, LOCAL), "i4")
            tokens = np.zeros((1, FEATURES), "i4")
        for h in range(HEADS[kind]):
            sl = slice(h * DIM, (h + 1) * DIM)
            q, rq, eq = _project(params[4][:, sl] * SCALE, active)
            k, rk, ek = _project(params[5][:, sl], tokens)
            # Q5 input features, Q4 softmax offsets. Fold 1/sqrt(2) into Q.
            readers.append((q, k, rq, rk, eq + ek + 2 * 5 - 4))
    return Model(kind, encode(*params[:4]), tuple(readers))


def train(x, hist, valid, ids, seed, kind, lr, epochs):
    """Yield (epoch, integer model) with the same loss and Adam budget as route_fit."""
    params, rng = _initial(kind, seed)
    labels, weights = _weights(ids)
    a = np.ascontiguousarray(x, dtype="f") / 32
    history = hist.astype("f") / 32
    if kind == "latest":
        a = np.column_stack((a, _latest(history, valid)))
    elif kind == "mean":
        total = np.einsum("nt,ntf->nf", valid.astype("f"), history)
        count = np.maximum(1, valid.sum(1, dtype="f"))
        a = np.column_stack((a, total / count[:, None]))
    m = [np.zeros_like(p) for p in params]
    u = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(1, max(epochs) + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 1024):
            ix = order[start : start + 1024]
            tokens = history[ix] if HEADS[kind] else None
            _, gradients = _grad(a[ix], tokens, valid[ix], labels[ix], weights[ix], params)
            t += 1
            alpha = lr * np.sqrt(1 - 0.999**t) / (1 - 0.9**t)
            for param, grad, mt, vt in zip(params, gradients, m, u):
                mt *= 0.9
                mt += 0.1 * grad
                vt *= 0.999
                vt += 0.001 * grad * grad
                param -= alpha * mt / (np.sqrt(vt) + 1e-8)
        if epoch in epochs:
            yield epoch, _image(kind, x, hist, valid, params)


def _average(hist, weight):
    total = weight.sum(1, dtype="i4")[:, None]
    num = np.einsum("nt,ntf->nf", weight, hist)
    return np.sign(num) * ((np.abs(num) + total // 2) // np.maximum(total, 1))


def _context(model, x, hist, valid):
    if model.kind == "latest":
        return _latest(hist, valid)
    if model.kind == "mean":
        return _average(hist, valid.astype("i4"))
    pooled = []
    for q, k, rq, rk, shift in model.readers:
        query = np.clip(_shift(x @ q, rq), -127, 127)
        keys = np.clip(_shift(hist @ k, rk), -127, 127)
        dot = np.einsum("nd,ntd->nt", query, keys)
        z = _shift(dot.astype("i8"), shift).astype("i4")
        peak = z.max(1, where=valid, initial=-(1 << 30))
        delta = np.clip(peak[:, None] - z, 0, len(LUT) - 1)
        weight = np.where(valid, LUT[delta], 0).astype("i4")
        pooled.append(_average(hist, weight))
    return np.column_stack(pooled)


def predict(model, x, hist, valid):
    """Return integer logits, before the independently calibrated threshold."""
    a = x.astype("i4")
    if model.kind != "local":
        a = np.column_stack((a, _context(model, a, hist.astype("i4"), valid)))
    w, b, v, d, shift = model.readout
    hidden = np.clip(_shift(a @ w + b, shift), 0, 127)
    return hidden @ v + d


def cost(model):
    """Logical cost of this gate in isolation. Serial heads share the exp LUT.

    Charge a cycle per token captured, one LUT read and value accumulation
    per cycle, and eight parallel bit-serial dividers. Reserve the 32-lane
    engine through normalization. Latency excludes contention and translation.
    """
    h = len(model.readers)
    uses_b = model.kind != "local"
    pooled = h + int(model.kind == "mean")
    inputs = len(model.readout[0])
    base = resources(LOCAL, HIDDEN)
    mlp = resources(inputs, HIDDEN)
    # B fields use fixed wires. The original local selector and cut remain.
    qk = h * (LOCAL + FEATURES) * DIM
    parameters = mlp["macs"] + HIDDEN + 1 + qk
    lut = len(LUT) if h else 0
    learned = base["model_bytes"] + mlp["macs"] - base["macs"] + qk + 3 * h
    macs = mlp["macs"] + h * (LOCAL * DIM + STEPS * FEATURES * DIM + STEPS * DIM + STEPS * FEATURES)
    # 32 PC tags. Each token keeps eight bytes, a clock, and a valid bit.
    # Snapshot ages have already been derived when the query enters the FIFO.
    bank = ceil(32 * (64 + STEPS * (FEATURES * 8 + 32 + 1)) / 8) if uses_b else 0
    queued = ceil(8 * STEPS * (FEATURES * 8 + 1) / 8) if uses_b else 0
    # Delayed publications keep a consumer tag and observed/publish clocks
    # per token, plus two 3-bit cursors, a 4-bit count and next write cycle.
    pending = ceil((8 * (64 + FEATURES * 8 + 32 + 32) + 10 + 32) / 8) if uses_b else 0
    scratch = HIDDEN * 4 + 4 + HIDDEN + inputs
    if pooled:
        scratch += FEATURES * 4 + 2
    if h:
        scratch += (1 + STEPS) * DIM + 4 * (STEPS + 1)
    # One query dot pair, all key pairs, shift and score, peak tree, LUT setup.
    ii = mlp["ii"] + (STEPS if uses_b else 0)
    ii += h * (
        ceil(LOCAL * DIM / LANES)
        + ceil(STEPS * FEATURES * DIM / LANES)
        + 1
        + ceil(STEPS * DIM / LANES)
        + (STEPS - 1).bit_length()
        + 1
    )
    ii += pooled * (STEPS + 8)
    return {
        "macs": macs,
        "ii": ii,
        "latency": ii + 3,
        "parameters": parameters,
        "bytes": learned + lut + bank + pending + queued + scratch,
        "model_bytes": learned + lut,
        "history_bytes": bank,
        "snapshot_bytes": queued,
        "scratch_bytes": scratch,
        "pending_bytes": pending,
        "working_bytes": pending + queued + scratch,
        "lut_bytes": lut,
        "lut_reads": h * STEPS,
        "divider_cycles": pooled * 8,
    }
