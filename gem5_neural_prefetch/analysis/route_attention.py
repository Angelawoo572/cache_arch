"""Can earlier local histograms improve A's residual spatial filter?

Axis one is current, oldest, ..., newest. Each historical row supplies its
eight masses as the value. Its step, service and usefulness can change the
attention weights but never enter the mixture as predicted distances.
"""

from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np
from address_data import CFG, FROZEN
from bitmap_a_fit import patches

BINS, INPUTS, KERNEL, DIM = 8, 11, 5, 2
SCALE = np.float32(1 / np.sqrt(DIM))
LUT = np.rint(255 * np.exp(-np.arange(128) / 16)).astype("u1")


@dataclass(frozen=True)
class Shape:
    kind: str
    heads: int
    steps: int

    @property
    def relative(self):
        return self.kind in ("relative", "attention")

    @property
    def content(self):
        return self.kind == "attention"


def cost(shape):
    """Incremental scorer, excluding the existing distance table and issuer.

    The 32 byte lanes schedule four 8-element dot products per cycle. Two
    11-element projections use all four groups. Serialize heads and charge
    one read per cycle from a shared exp LUT. The same cycle accumulates
    eight values. One shift/subtract lane per bin consumes eight cycles to
    divide all bins by their common sum. Reserve compute through this step.
    As in the spatial baseline the pipelined top-four readout adds six cycles.
    """
    h, t = shape.heads, shape.steps
    lanes = FROZEN["lanes"]
    groups = lanes // 8
    params = KERNEL + 3 + h
    macs = BINS * KERNEL + 3 + h * BINS
    ii = ceil((BINS + 1) / groups)
    # Capture one 11-byte row per cycle. Queue operands retain this snapshot
    # so the next update to the same PC cannot change the query.
    ii += t
    if shape.content:
        params += h * 2 * INPUTS * DIM
        macs += h * ((t + 1) * INPUTS * DIM + t * DIM)
        ii += h * ((t + 1) * ceil(DIM * ceil(INPUTS / 8) / groups) + ceil(t * DIM / lanes) + 1)
    if shape.relative:
        params += h * t
        macs += h * t * BINS
        ii += h * ((t - 1).bit_length() + 1)  # peak reduction and LUT startup
    ii += h * (t + 8 + 1)  # value stream, parallel division and scalar readout
    history = FROZEN["state"]["slots"] * INPUTS * t
    snapshots = FROZEN["gate"]["queue"] * INPUTS * t
    lut = len(LUT) if shape.relative else 0
    weights = params + (3 * h if shape.content else 0) + 4  # three shifts and a shared cut
    # One active head. Per-bin 32-bit sums double as division registers.
    scratch = (4 * BINS + 2 if h else 0) + (t * 4 + 4 if shape.relative else 0)
    if shape.content:
        scratch += DIM * (1 + t)
    return {
        "macs": macs,
        "ii": ii,
        "latency": ii + 6,
        "parameters": params,
        "bytes": weights + history + snapshots + lut + scratch,
        "history_bytes": history,
        "snapshot_bytes": snapshots,
        "lut_bytes": lut,
        "weight_bytes": weights,
        "scratch_bytes": scratch,
        "lut_reads": h * t if shape.relative else 0,
        "divider_lanes": BINS if h else 0,
        "divider_cycles": 8 * h,
    }


def _parts(w, shape):
    """Views into the flat parameter vector, including the training intercept."""
    h, t = shape.heads, shape.steps
    f = w[:9]
    gain = w[9 : 9 + h]
    r = 9 + h
    b = w[r : r + h * t].reshape(h, t) if shape.relative else None
    if shape.content:
        q, k = w[r + h * t :].reshape(2, INPUTS, h * DIM)
    else:
        q = k = None
    return f, gain, b, q, k


def _initial(shape, seed):
    rng = np.random.default_rng(seed)
    # A separate stream keeps the CNN and minibatch order matched across controls.
    w = np.zeros(cost(shape)["parameters"] + 1, "f")
    f, gain, b, q, k = _parts(w, shape)
    f[:8] = rng.normal(0, np.sqrt(2 / (KERNEL + 1)), 8)
    temporal = np.random.default_rng([seed, 1])
    if shape.relative:
        b[:] = temporal.normal(0, np.sqrt(1 / shape.steps), b.shape)
    if shape.content:
        for matrix in (q, k):
            matrix[:] = temporal.normal(0, np.sqrt(1 / INPUTS), matrix.shape)
    # Start with the same score in every arm. Only the residual starts at zero.
    gain.fill(0)
    return w, rng


def _mix(x, valid, shape, b, q, k):
    n, h, t = len(x), shape.heads, shape.steps
    a = keys = None
    if shape.content:
        a = (x[:, 0] @ q).reshape(n, h, DIM)
        keys = (x[:, 1:].reshape(-1, INPUTS) @ k).reshape(n, t, h, DIM)
        z = np.einsum("nhd,nthd->nht", a, keys) * SCALE + b
    elif shape.relative:
        z = np.broadcast_to(b, (n, h, t))
    else:
        z = np.zeros((n, h, t), "f")
    # Zero rows include unfilled history on a cold PC. All-padding queries
    # must leave the original CNN logits unchanged and have zero gradient.
    z = np.where(valid[:, None, :], z, -np.inf)
    p = np.exp(z - z.max(axis=2, keepdims=True, initial=np.finfo("f").min))
    p /= np.where(valid.any(1)[:, None, None], p.sum(2, keepdims=True), 1)
    return p, a, keys


def _loss_grad(x, tiles, valid, y, price, shape, w):
    f, gain, b, q, k = _parts(w, shape)
    g = np.empty_like(w)
    gf, gg, gb, gq, gk = _parts(g, shape)
    windows = tiles.reshape(-1, KERNEL)
    u = x[:, 0, BINS:]
    logits = (windows @ f[:KERNEL]).reshape(-1, BINS) + (u @ f[KERNEL:8] + f[8])[:, None]
    if shape.heads:
        p, a, keys = _mix(x, valid, shape, b, q, k)
        values = x[:, 1:, :BINS]
        mix = np.einsum("nht,h->nt", p, gain)
        logits += np.einsum("nt,ntb->nb", mix, values)
    # Same independent logistic objective as local_design. A whole sample
    # has one fixed price per bin and may reward several distinct addresses.
    error = ((y + price) / (1 + np.exp(-logits)) - y) / len(x)
    common = error.sum(1)
    gf[:KERNEL] = windows.T @ error.ravel()
    gf[KERNEL:8] = u.T @ common
    gf[8] = common.sum()
    if shape.heads:
        dmix = np.einsum("nb,ntb->nt", error, values)
        expected = np.einsum("nt,nht->nh", dmix, p)
        gg[:] = expected.sum(0)
    if shape.relative:
        dz = (dmix[:, None, :] - expected[:, :, None]) * p * gain[None, :, None]
        gb[:] = dz.sum(0)
    if shape.content:
        dz *= SCALE
        dq = np.einsum("nht,nthd->nhd", dz, keys)
        dk = np.einsum("nht,nhd->nthd", dz, a)
        gq[:] = x[:, 0].T @ dq.reshape(len(x), -1)
        gk[:] = x[:, 1:].reshape(-1, INPUTS).T @ dk.reshape(-1, shape.heads * DIM)
    return logits, g


def train(x, y, shape, seed, lr, epochs):
    """Yield integer images. All activation calibration uses training rows only."""
    assert x.shape == (len(y), 1 + shape.steps, INPUTS) and y.shape[1] == BINS
    w, rng = _initial(shape, seed)
    m, v = np.zeros_like(w), np.zeros_like(w)
    step = 0
    price = y.mean()
    assert price > 0
    valid = x[:, 1:].any(2)
    z = x.astype("f") / 127
    tiles = patches(z[:, 0], BINS, KERNEL)
    for epoch in range(1, max(epochs) + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), CFG["batch"]):
            ids = order[start : start + CFG["batch"]]
            _, g = _loss_grad(z[ids], tiles[ids], valid[ids], y[ids], price, shape, w)
            step += 1
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            w -= lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step) * m / (np.sqrt(v) + 1e-8)
        if epoch in epochs:
            yield epoch, _image(x, shape, w)


def _bytes(w):
    peak = np.max(np.abs(w))
    exponent = int(np.floor(np.log2(127 / peak))) if peak else 0
    return np.rint(w * 2.0**exponent).astype("i4"), exponent


def _project(matrix, rows):
    weights, exponent = _bytes(matrix)
    peak = int(np.abs(rows @ weights).max())
    shift = max(1, ceil(np.log2(max(1, peak) / 127)))
    return weights, shift, exponent - shift


def _image(x, shape, w):
    f, gain, b, q, k = _parts(w, shape)
    # Absorb the common intercept into cutoff calibration. The convolution,
    # context and every head's residual gain share a power-of-two weight scale.
    readout, _ = _bytes(np.r_[f[:8], gain])
    image = {"shape": shape, "cnn": readout[:8], "gain": readout[8:]}
    if shape.relative:
        center = (b.max(1) + b.min(1)) * 0.5
        image["bias"] = np.clip(np.rint(16 * (b - center[:, None])), -127, 127).astype("i4")
    if shape.content:
        current = x[:, 0].astype("i4")
        past = x[:, 1:].reshape(-1, INPUTS).astype("i4")
        image["q"], image["k"], image["shift"] = [], [], []
        for h in range(shape.heads):
            sl = slice(h * DIM, (h + 1) * DIM)
            # Two Q7 inputs, one scaled dot, and Q4 logits in the softmax.
            # The small correction reconciles training's /127 with two /128 shifts.
            a, rq, eq = _project(q[:, sl] * (SCALE * (128 / 127) ** 2), current)
            keys, rk, ek = _project(k[:, sl], past)
            final = eq + ek + 2 * 7 - 4
            assert -8 <= final <= 60
            image["q"].append(a)
            image["k"].append(keys)
            image["shift"].append((rq, rk, final))
    return image


def _shift(z, r):
    if r <= 0:
        return z * (1 << -r)
    return (z + (1 << (r - 1))) >> r


def score(x, image):
    """Exact att1 arithmetic. All returned logits share a single cutoff."""
    shape = image["shape"]
    assert x.shape[1:] == (1 + shape.steps, INPUTS)
    now = x[:, 0].astype("i4")
    w = image["cnn"]
    logits = (patches(now, BINS, KERNEL) @ w[:KERNEL]) + (now[:, BINS:] @ w[KERNEL:])[:, None]
    if not shape.heads:
        return logits
    past = x[:, 1:].astype("i4")
    valid = past.any(2)
    for h in range(shape.heads):
        if shape.relative:
            z = np.broadcast_to(image["bias"][h], valid.shape)
            if shape.content:
                rq, rk, r = image["shift"][h]
                q = np.clip(_shift(now @ image["q"][h], rq), -127, 127)
                k = np.clip(_shift(past @ image["k"][h], rk), -127, 127)
                dot = np.einsum("nd,ntd->nt", q, k)
                z = z + _shift(dot.astype("i8"), r).astype("i4")
            maximum = np.max(z, axis=1, where=valid, initial=-(1 << 30))
            delta = np.clip(maximum[:, None] - z, 0, len(LUT) - 1)
            weight = np.where(valid, LUT[delta], 0).astype("i4")
        else:
            weight = valid.astype("i4")
        total = weight.sum(1, dtype="i4")[:, None]
        num = np.einsum("nt,ntb->nb", weight, past[:, :, :BINS])
        mean = np.sign(num) * ((np.abs(num) + total // 2) // np.maximum(total, 1))
        logits += image["gain"][h] * mean
    return logits


def export(path, image):
    shape = image["shape"]
    c = cost(shape)
    with Path(path).open("w") as f:
        print(
            "att1", shape.kind, shape.heads, shape.steps, c["macs"], c["ii"], c["latency"], file=f
        )
        print(*image["cnn"], file=f)
        if shape.relative:
            print(*LUT, file=f)
        for h in range(shape.heads):
            print(image["gain"][h], file=f)
            if shape.relative:
                print(*image["bias"][h], file=f)
            if shape.content:
                print(*image["shift"][h], file=f)
                for key in ("q", "k"):
                    print(*image[key][h].ravel(), file=f)
