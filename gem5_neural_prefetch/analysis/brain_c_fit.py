"""Integer two-action policy with a joint-credit head and a three-way clock."""

import ctypes
import subprocess

import numpy as np
from brain_c_data import DATA, FROZEN, ROOT, ROW

FEATURES = {
    "all": list(range(32)),
    "lean": [0, 1, 3, 4, 5, 6, 8, 9, 10, 13, 14, 16, 19, 22, 24, 25, 26, 28, 29, 31],
    "tiny": [0, 1, 3, 4, 5, 6, 8, 10, 13, 16, 22, 26],
    "no_coverage": [i for i in range(32) if i not in [1, 2, 5, 6, 7, 8, 9, 26, 27, 28, 29, 31]],
    "no_clock": [i for i in range(32) if i not in [3, 4, 5, 24, 25, 30, 31]],
    "no_edge": list(range(16)),
    "no_consumer": list(range(23)),
}
assert all(len(np.unique(v)) == len(v) for v in FEATURES.values())
LIB = DATA / "c_cache.so"


def build():
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-shared",
            "-fPIC",
            "analysis/brain_c_cache.cc",
            "-o",
            LIB,
        ],
        cwd=ROOT,
        check=True,
    )


def credit(ids):
    # Each target has unit mass across all competing observations in its split.
    w = np.zeros(len(ids), np.float32)
    p = ids > 0
    _, rev, n = np.unique(ids[p], return_inverse=True, return_counts=True)
    w[p] = 1 / n[rev]
    return w


def read(w, k, dev):
    z = np.memmap(DATA / f"{w}.bin", dtype=ROW, mode="r")
    z = z[z["part"] == dev]
    for name in ["a", "b"]:
        assert z[name].max() < 1 << 25
        z[name][z[name] > 0] += k << 25
    z["clock"] -= z["clock"][0]
    assert z["clock"].max() < 1 << 28
    z["clock"] += k << 28
    return z


def sample(w, k, seed):
    x = read(w, k, False)
    rng = np.random.default_rng(seed + 17 * k)
    pos = (x["a"] > 0) & (x["b"] > 0)
    p = [rng.choice(len(x), 4096, replace=False)]
    for ids in (x["a"], x["b"]):
        n = np.flatnonzero(ids)
        p.append(rng.choice(n, min(len(n), 1024), replace=False))
    # Retain every rare double-hit. No example enters the training set twice.
    i = np.unique(np.r_[*p, np.flatnonzero(pos)])
    wt = np.stack([credit(x["a"])[i], credit(x["b"])[i]], 1)
    return x[i], wt


def trainset(windows, seed):
    rows, wt = zip(*(sample(w, k, seed) for k, w in enumerate(windows)))
    return np.concatenate(rows), np.concatenate(wt)


def labels(rows, wt, label, near):
    n = len(rows)
    edge = rows["x"][:, 0] > 0
    joint = (rows["a"] > 0) & (rows["b"] > 0) & (rows["a"] != rows["b"])
    y = np.zeros((n, 6), np.float32)
    y[:, 0] = rows["a"] > 0
    y[:, 1] = rows["b"] > 0
    y[:, 2] = joint
    gap = rows["gap"]
    y[np.arange(n), 3 + (gap > 0).astype(int) + (gap > near)] = 1
    # Weight each class equally, masking B and A+B where the path is absent.
    weight = np.ones_like(y)
    weight[~edge, 1:3] = 0
    if label == "shared":
        weight[:, :2] *= np.where(y[:, :2] > 0, wt, 1)
        weight[joint, 2] *= np.min(wt[joint], 1)
    for h in range(3):
        for v in (0, 1):
            m = y[:, h] == v
            total = weight[m, h].sum()
            if total:
                weight[m, h] *= n / (2 * total)
    # Prevent very rare joint labels from dominating the hidden gradients.
    # Squared-root class weighting is normalized to mean one per active task.
    weight[:, 2] = np.sqrt(weight[:, 2])
    if not joint.any():
        weight[:, 2] = 0
    return y, weight


def encode(w, b, v, d):
    def q(m):
        s = 2.0 ** np.floor(np.log2(127 / np.abs(m).max()))
        return np.rint(m * s).astype(np.int32), s

    w, s = q(w)
    v, t = q(v)
    right = max(1, int(np.log2(s)))
    activation = 32 * s / 2**right
    b = np.rint(b * 32 * s).astype(np.int32)
    d = np.rint(d * t * activation).astype(np.int32)
    return w, b, v, d, right


def fit(dataset, seed, features, hidden, label, quantile, lr, epochs):
    rows, wt = dataset
    g = rows["gap"]
    near = int(np.percentile(g[g > 0], quantile))
    x = np.ascontiguousarray(rows["x"][:, FEATURES[features]], dtype=np.float32) / 32
    y, weight = labels(rows, wt, label, near)
    rng = np.random.default_rng(seed)

    def init(n, m):
        return (rng.standard_normal((n, m)) * np.sqrt(2 / n)).astype(np.float32)

    w = init(x.shape[1], hidden)
    b = np.full(hidden, 0.1, np.float32)
    v = init(hidden, 6)
    d = np.zeros(6, np.float32)
    params = (w, b, v, d)
    m = [np.zeros_like(u) for u in params]
    r = [np.zeros_like(u) for u in params]
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(order), 1024):
            i = order[start : start + 1024]
            s = x[i]
            h = np.clip(s @ w + b, 0, 127 / 32)
            p = h @ v + d
            p[:, :3] = 1 / (1 + np.exp(-np.clip(p[:, :3], -30, 30)))
            z = p[:, 3:]
            z -= z.max(1, keepdims=True)
            np.exp(z, out=z)
            z /= z.sum(1, keepdims=True)
            err = (p - y[i]) * weight[i] / len(i)
            dh = (err @ v.T) * ((h > 0) & (h < 127 / 32))
            grads = (s.T @ dh, dh.sum(0), h.T @ err, err.sum(0))
            step += 1
            alpha = lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for q, u, a, g2 in zip(params, grads, m, r):
                a *= 0.9
                a += 0.1 * u
                g2 *= 0.999
                g2 += 0.001 * u * u
                q -= alpha * a / (np.sqrt(g2) + 1e-8)
    return encode(*params), near


def hardware(features, hidden):
    n = len(FEATURES[features])
    macs = hidden * (n + 6)
    ii = (hidden * n + 31) // 32 + (6 * hidden + 31) // 32
    # Packed parameter image, int32 biases, 5-bit feature IDs, 3 int32
    # thresholds and one byte shift. Other static settings are fixed at synthesis.
    size = macs + 4 * (hidden + 6) + (5 * n + 7) // 8 + 12 + 1
    return {"macs": macs, "ii": ii, "latency": ii + 3, "model_bytes": size}


def scores(rows, features, q):
    w, b, v, d, right = q
    x = np.ascontiguousarray(rows["x"][:, FEATURES[features]], dtype=np.int32)
    a = np.clip((x @ w + b + (1 << (right - 1))) >> right, 0, 127)
    return a @ v + d


def output(rows, z, cut):
    a = z[:, 0] >= cut[0]
    b = (rows["x"][:, 0] > 0) & (z[:, 1] >= cut[1])
    a &= ~b | (z[:, 2] >= cut[2])
    return a, b, np.argmax(z[:, 3:], axis=1).astype("u1")


def export(path, features, q, ttl, cut, rows, z):
    w, b, v, d, right = q
    h = hardware(features, len(b))
    state = FROZEN["state"]
    layers = [np.c_[b, w.T], np.c_[d, v.T]]
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w") as f:
        print("brain1", len(w), len(b), right, ttl, state["delay"], state["shift"], file=f)
        print(*h.values(), *cut, file=f)
        print(*FEATURES[features], file=f)
        for mat in layers:
            np.savetxt(f, mat, fmt="%d")
    # Verify actual C++ decisions, TTL and signed utility logits byte-for-byte.
    rows = rows[::31]
    z = z[::31]
    a, b, t = output(rows, z, cut)
    expected = np.c_[a, b, t, np.choose(t, [ttl, ttl // 4, ttl // 2]), z[:, :3]]
    x = np.ascontiguousarray(rows["x"])
    actual = np.empty((len(rows), 7), np.int32)
    run = ctypes.CDLL(str(LIB)).deploy
    run(ctypes.c_char_p(str(path).encode()), len(rows), ptr(x), ptr(actual))
    np.testing.assert_array_equal(expected, actual)
    return len(rows)


def ptr(x):
    assert x.flags.c_contiguous
    return ctypes.c_void_p(x.ctypes.data)


def reuse(rows, time, ttl, latency):
    cols = [np.ascontiguousarray(rows[k]) for k in ("clock", "tag", "slot")]
    dst = np.zeros(len(rows), dtype=np.uint32)
    fn = ctypes.CDLL(str(LIB)).cache
    fn(len(dst), *map(ptr, cols), ptr(time), ttl, latency, ptr(dst))
    return dst
