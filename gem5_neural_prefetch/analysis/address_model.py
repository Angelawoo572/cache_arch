"""Train one compact neural offset ranker. No workload, PC or algorithm IDs enter it."""

import itertools
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from math import ceil, log2

import numpy as np
from address_data import CFG, DELTA, samples
from address_history import GROUPS, NAMES, state_bits


@dataclass(frozen=True)
class Spec:
    inputs: str = "core"
    label: str = "credit"
    output: str = "frequent"
    width: int = 8
    hidden: int = 4
    lr: float = 0.006
    epochs: int = 6
    bits: int = 8


def fields(key):
    groups = {"all": list(GROUPS), "core": ["address", "timing", "fast"]}
    if key in groups:
        return [feature for k in groups[key] for feature in GROUPS[k]]
    if key in GROUPS:
        return GROUPS[key]
    if key.startswith("no_"):
        return [k for k in NAMES if k not in GROUPS[key[3:]]]
    if key.startswith("add_"):
        return fields("core") + GROUPS[key[4:]]
    if key == "stream":
        return [
            "delta",
            "prior_delta",
            "byte_delta",
            "run",
            "interval",
            "age",
            "event_service",
            "gap_age",
        ]
    if key == "small":
        return fields("stream") + [
            "width",
            "line_offset",
            "recent_gaps",
            "current_gap",
            "stride_timely",
            "spp_timely",
            "service",
            "history",
        ]
    raise KeyError(key)


def columns(s):
    return [NAMES.index(n) for n in fields(s.inputs)]


@lru_cache(maxsize=16)
def training(label, omit):
    t = samples("train", label, omit)
    return t["x"], t["y"]


def vocabulary(y, s):
    """Observed classes only for frequent, weighted medians for adaptive bins."""
    if s.output in ("dense", "bitmap", "factor"):
        return np.arange(len(DELTA))
    mass = y.sum(0, dtype="d")
    ranked = np.argsort(-mass, kind="stable")
    if s.output == "frequent":
        return ranked[: s.width]
    if s.output != "bins":
        raise KeyError(s.output)
    order = np.argsort(DELTA)
    cuts = np.cumsum(mass[order])
    q = cuts[-1] * (np.arange(s.width) + 0.5) / s.width
    idx = order[np.searchsorted(cuts, q)]
    return np.array(list(dict.fromkeys([*idx, *ranked])))[: s.width]


def targets(s, y, vocab):
    if s.output == "bins":
        distances = np.abs(DELTA[:, None] - DELTA[vocab][None, :])
        y = y @ np.eye(len(vocab), dtype="f")[distances.argmin(1)]
    elif s.output == "factor":
        block = y.reshape(-1, 16, 8)
        y = np.column_stack([block.sum(2), block.sum(1)])
    else:
        y = y[:, vocab].copy()
    if s.output == "bitmap":
        return np.minimum(y, 1)
    # Softmax loss accepts fractional labels. Each fragment retains its credit.
    return y / max(float(y.sum(1).mean()), 1e-9)


def grad(z, y, output):
    if output == "bitmap":
        return 1 / (1 + np.exp(np.clip(-z, -60, 60))) - y
    for a, b in [(0, 16), (16, 24)] if output == "factor" else [(0, z.shape[1])]:
        q = z[:, a:b]
        q -= q.max(1, keepdims=True)
        np.exp(q, out=q)
        q *= y[:, a:b].sum(1, keepdims=True) / q.sum(1, keepdims=True)
    return z - y


def train(s, seed, omit=None, checkpoints=(), mask=None):
    raw, y = training(s.label, omit)
    vocab = vocabulary(y, s)
    x = np.ascontiguousarray(raw[:, columns(s)])
    if mask is not None:
        x[:, fields(s.inputs).index(mask)] = 0
    y = targets(s, y, vocab)
    rng = np.random.default_rng(seed)
    shapes = [x.shape[1], s.hidden, y.shape[1]]
    p = []
    for a, b in itertools.pairwise(shapes):
        p.extend([(rng.normal(size=(a, b)) * np.sqrt(2 / (a + b))).astype("f"), np.zeros(b, "f")])
    m = [np.zeros_like(w) for w in p]
    v = [np.zeros_like(w) for w in p]
    batch = CFG["batch"]
    step = 0
    for ep in range(1, s.epochs + 1):
        ids = rng.permutation(len(x))
        for j in range(0, len(x), batch):
            idx = ids[j : j + batch]
            u = x[idx]
            h = np.clip(u @ p[0] + p[1], 0, 4)
            dz = grad(h @ p[2] + p[3], y[idx], s.output) / len(idx)
            dh = (dz @ p[2].T) * ((h > 0) & (h < 4))
            step += 1
            rate = s.lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for k, g in enumerate([u.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0)]):
                m[k] *= 0.9
                m[k] += 0.1 * g
                v[k] *= 0.999
                v[k] += 0.001 * g * g
                p[k] -= rate * m[k] / (np.sqrt(v[k]) + 1e-8)
        if ep == s.epochs or ep in checkpoints:
            yield ep, p, vocab


def pack(s, p, vocab):
    model = {"spec": asdict(s), "names": fields(s.inputs), "delta": DELTA[vocab].tolist()}
    # Q6 signed inputs, Q5 hidden activations. Use per-layer power-of-two scales.
    for j, scale in enumerate((64, 32)):
        w, b = p[2 * j : 2 * j + 2]
        limit = (1 << (s.bits - 1)) - 1
        unit = 2 ** int(np.floor(np.log2(limit / max(abs(w).max(), 1e-8))))
        model[f"w{j}"] = np.clip(np.rint(w * unit), -limit, limit).astype(int).tolist()
        model[f"b{j}"] = np.rint(b * (scale * unit)).astype(int).tolist()
        model[f"s{j}"] = float(scale * unit)
    return model


def integer(x, m):
    # Integer codes use exact float32 dot products for batched BLAS. All products
    # and partial sums stay below 2**24. The C++ integer path is checked separately.
    z = np.rint(x * 64)
    for j in range(2):
        w = np.asarray(m[f"w{j}"], "f")
        b = np.asarray(m[f"b{j}"], "f")
        assert np.max(np.abs(b)) + 128 * 127 * len(w) < 2**24
        z = z @ w + b
        if not j:
            z = np.clip(np.rint(z * (32 / m["s0"])), 0, 128)
    return z


def logits(z, output):
    if output == "factor":
        return (z[:, :16, None] + z[:, None, 16:]).reshape(-1, 128)
    return z


def cost(s, lanes=None):
    n, h = len(columns(s)), s.hidden
    k = 24 if s.output == "factor" else s.width
    assert s.output not in ("dense", "bitmap", "factor") or s.width == 128
    mac = (n + k) * h
    extra = state_bits(fields(s.inputs))

    # Explicit additional 32-lane array alongside the frozen gate. Eight-input
    # dot products, four outputs per group. One rank stage per three tree levels.
    def schedule(lanes):
        fan = lanes // 8
        ii = ceil(n / 8) * ceil(h / fan) + ceil(h / 8) * ceil(k / fan)
        latency = ii + 1 + ceil(log2(k if s.output != "factor" else 16) / 3)
        return ii, latency

    ii, lat = schedule(lanes or CFG["mac_lanes"])
    params = mac + h + k
    weights = mac * s.bits + 32 * (h + k) + 16 + (8 * k if s.output in ("frequent", "bins") else 0)
    scratch = (n + h) * 8 + 32 * (h + k) + ceil(lat / ii) * (64 + 32 + 8)
    return {
        "features": n,
        "parameters": params,
        "macs": mac,
        "state_bits": extra,
        "model_bits": weights,
        "scratch_bits": scratch,
        "bytes": ceil((weights + extra + scratch) / 8),
        "ii": ii,
        "latency": lat,
    }


def save(path, m):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(m, indent=2) + "\n")


def fit(s, seed, omit=None):
    _, p, vocab = next(train(s, seed, omit))
    return pack(s, p, vocab)
