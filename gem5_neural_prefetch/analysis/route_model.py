"""Small shared readout for a candidate action. All inference paths use integer MACs."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from neural_data import CFG
from neural_model import sigmoid

FIELDS = [
    "A",
    "root",
    "child",
    "recent_gap",
    "prior_gap",
    "late",
    "stride_timely",
    "spp_timely",
    "interval",
    "service",
    "age",
    "gap_age",
    "confidence",
    "strength",
    "run_or_link_age",
    "stride",
    "byte_step",
    "distance",
    "history",
    "same_line_pending",
    "same_consumer_pending",
    "pressure",
    "in_flight",
    "lead",
]
RECORD = np.dtype(
    [
        ("x", "i1", 24),
        ("risk", "u1"),
        ("split", "u1"),
        ("kind", "u1"),
        ("pad", "u1"),
        ("utility", "<f4"),
    ]
)
PATHS = ("A", "root", "child")
GROUP = {
    "type": FIELDS[0:3],
    "feedback": FIELDS[3:8],
    "timing": FIELDS[8:12] + ["lead"],
    "plan": FIELDS[12:19],
    "pending": FIELDS[19:21],
    "pressure": FIELDS[21:23],
}
LAYOUT = {
    "type_score": ["A", "root", "child", "confidence"],
    "small": [
        "A",
        "root",
        "child",
        "recent_gap",
        "confidence",
        "same_consumer_pending",
        "pressure",
        "lead",
    ],
    "core": [
        "A",
        "root",
        "child",
        "recent_gap",
        "late",
        "stride_timely",
        "spp_timely",
        "interval",
        "service",
        "confidence",
        "strength",
        "distance",
        "same_line_pending",
        "same_consumer_pending",
        "pressure",
        "lead",
    ],
    "full": FIELDS,
}
SHIFT = 5
SCALE = 1 << SHIFT
LIMIT = 127 / SCALE


@dataclass(frozen=True)
class Spec:
    layout: str
    hidden: int
    rate: float
    label: str = "signed"
    omit_group: str = ""

    def columns(self):
        return tuple(FIELDS.index(k) for k in LAYOUT[self.layout])

    def mask(self):
        # Hold the model shape and random initialization fixed for single-group refits.
        return [i for i, k in enumerate(LAYOUT[self.layout]) if k in GROUP.get(self.omit_group, ())]

    def cost(self, lanes=CFG["mac_lanes"]):
        n, h = len(self.columns()), self.hidden
        groups = lanes // 8
        ii = ceil(n / 8) * ceil(h / groups) + ceil(h / 8) * ceil(2 / groups)
        macs = n * h + 2 * h
        # Fixed wiring, two shifts, two signed 10-bit cutoffs and one disable flag.
        bits = 8 * macs + 32 * (h + 2) + 2 * 8 + 2 * 10 + 1
        return {
            "inputs": n,
            "macs": macs,
            "model_bits": bits,
            "bytes": ceil(bits / 8),
            "ii": ii,
            "latency": ii + 2,
        }


def features(spec, records):
    x = records["x"][:, spec.columns()].astype("f") / 127
    x[:, spec.mask()] = 0
    return np.ascontiguousarray(x)


def labels(records, kind):
    u = records["utility"].astype("f")
    if kind == "gain":
        u = np.maximum(u, 0)
    elif kind != "signed":
        raise ValueError(kind)
    # Normalizing by the training RMS prevents rare marginal outcomes from vanishing
    # at Q5. Multiplying by this scale recovers the units of paired replay credit.
    rms = float(np.sqrt(np.mean(u * u, dtype="d"))) or 1.0
    return np.column_stack((records["risk"], u / rms)).astype("f"), rms


def backward(x, y, p):
    w, b, v, c = p
    h = np.clip(x @ w + b, 0, LIMIT)
    out = h @ v + c
    out[:, 0] = sigmoid(out[:, 0])
    # BCE on risk, half squared error on signed utility.
    delta = (out - y) / len(y)
    dh = (delta @ v.T) * ((h > 0) & (h < LIMIT))
    return [x.T @ dh, dh.sum(0), h.T @ delta, delta.sum(0)]


def train(spec, records, seed, checkpoints):
    rng = np.random.default_rng(seed)
    x = features(spec, records)
    y, rms = labels(records, spec.label)
    p = []
    for fan, n in [(x.shape[1], spec.hidden), (spec.hidden, 2)]:
        p.extend([rng.normal(0, np.sqrt(2 / (fan + n)), (fan, n)).astype("f"), np.zeros(n, "f")])
    p[0][spec.mask()] = 0
    mean = np.clip(y[:, 0].mean(dtype="d"), 1e-5, 1 - 1e-5)
    p[-1][0] = np.log(mean / (1 - mean))
    p[-1][1] = y[:, 1].mean(dtype="d")
    m = [np.zeros_like(t) for t in p]
    v = [np.zeros_like(t) for t in p]
    batch = CFG["batch"]
    step = 0
    for epoch in range(1, max(checkpoints) + 1):
        idx = rng.permutation(len(y))
        for i in range(0, len(idx), batch):
            ids = idx[i : i + batch]
            grad = backward(x[ids], y[ids], p)
            step += 1
            lr = spec.rate * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for j, g in enumerate(grad):
                m[j] *= 0.9
                m[j] += 0.1 * g
                v[j] *= 0.999
                v[j] += 0.001 * g * g
                p[j] -= lr * m[j] / (np.sqrt(v[j]) + 1e-8)
        if epoch in checkpoints:
            yield epoch, pack(spec, p), rms


def pack(spec, p):
    """Absorb /127 into the first projection, so both layers use binary shifts."""
    layers = []
    for w, b, unit in [(p[0] * (128 / 127), p[1], 128), (p[2], p[3], SCALE)]:
        peak = max(float(np.abs(w).max()), 1e-5)
        exponent = int(np.clip(np.floor(np.log2(127 / peak)), 0, 17))
        factor = 2**exponent
        iw = np.rint(w * factor).astype("i")
        ib = np.rint(b * factor * unit).astype("i")
        shift = exponent + (2 if unit == 128 else 0)
        assert np.abs(iw).max() <= 127
        assert np.abs(ib).max() + w.shape[0] * 128 * 127 < 2**30
        layers.append((iw, ib, shift))
    return spec.columns(), *layers


def score(model, x):
    columns, first, last = model
    raw = np.ascontiguousarray(x[:, columns], dtype="i")
    for layer, low, high in [(first, 0, 127), (last, -512, 511)]:
        w, b, shift = layer
        acc = raw @ w + b
        raw = np.rint(np.ldexp(acc.astype("d"), -shift)).clip(low, high).astype("i")
    return raw.astype("i2")


def export(model, path):
    cols, (w, b, a), (v, c, d) = model
    with path.open("w") as f:
        print("plan1", len(cols), len(b), a, d, file=f)
        print(*cols, file=f)
        for row in (w.T.ravel(), b, v.T.ravel(), c):
            print(*row, file=f)


def ap(truth, pred):
    """AP over tied integer scores with identical thresholds for an entire tie."""
    y = np.bincount(pred.astype("i") + 512, weights=truth, minlength=1024)[::-1]
    n = np.bincount(pred.astype("i") + 512, minlength=1024)[::-1]
    return float(y @ (np.cumsum(y) / np.maximum(np.cumsum(n), 1)) / max(y.sum(), 1))


def calibrate(utility, pred):
    """Evaluate every observed pair of inclusive score cuts by suffix sums."""
    risk = pred[:, 0].astype("i")
    value = pred[:, 1].astype("i")
    ri = risk - risk.min()
    vi = value - value.min()
    den = max(np.maximum(utility, 0).sum(dtype="d"), 1e-12)
    # Maximize signed share minus the fraction of routed offers. No fixed routing rate.
    gain = utility.astype("d") / den - 1 / len(utility)
    size = (ri.max() + 1, vi.max() + 1)
    grid = np.bincount(ri * size[1] + vi, weights=gain, minlength=size[0] * size[1])
    surface = grid.reshape(size)[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]
    r, v = np.unravel_index(np.argmax(surface), size)
    # A tied minimum admits any score, including a lower unseen later value.
    if surface[r, v] <= 0:
        return -512, 512
    return int(r + risk.min()) if r else -512, int(v + value.min()) if v else -512


def metrics(records, pred, cuts):
    u = records["utility"]
    plus = u > 0
    take = (pred[:, 0] >= cuts[0]) & (pred[:, 1] >= cuts[1])
    total = u[plus].sum(dtype="d")
    net = u[take].sum(dtype="d")
    frac = take.mean()
    share = float(net / max(total, 1e-12)) if total else 0.0
    return {
        "rows": len(u),
        "positive": int(plus.sum()),
        "negative": int((u < 0).sum()),
        "permitted": int(take.sum()),
        "risk_ap": ap(records["risk"], pred[:, 0]),
        "utility_ap": ap(plus, pred[:, 1]),
        "permits": float(frac),
        "retained": share,
        "credit": float(net),
        "objective": share - float(frac),
    }
