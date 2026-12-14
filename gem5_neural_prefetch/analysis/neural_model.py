"""Small causal predictors. Temporal filters share weights across commit positions."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class Spec:
    arch: str
    inputs: str = "core"
    label: str = "credit"
    tag: str = "32"
    hidden: int = 16
    history: int = 0
    kernel: int = 0
    channels: int = 0
    depth: int = 0
    lr: float = 0.006

    def __post_init__(self):
        if self.arch == "tcn":
            assert self.kernel**self.depth == self.history and self.channels > 0


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def layers(spec, features, seq_features, heads):
    size = features
    if spec.arch == "tcn":
        c = seq_features
        for _ in range(spec.depth):
            yield c * spec.kernel, spec.channels
            c = spec.channels
        size += c
    if spec.arch == "flat":
        size += seq_features * spec.history
    yield size, spec.hidden
    yield spec.hidden, heads


def init(spec, x, h, y, rng):
    params = []
    for fan, units in layers(spec, x.shape[1], h.shape[-1], y.shape[1]):
        params.extend(
            [rng.normal(0, (2 / fan) ** 0.5, (fan, units)).astype("f"), np.zeros(units, "f")]
        )
    mean = np.clip(y.mean(0, dtype="d"), 0.0001, 0.9999)
    params[-1][:] = np.log(mean / (1 - mean))
    return params


def forward(spec, params, x, h, train=False):
    # Compute only the ancestors of the last output. The adjacent groups in
    # layer l are the K taps at dilation K**l of a causal convolution.
    cache = []

    def layer(a, i, last=False):
        z = a @ params[2 * i] + params[2 * i + 1]
        if not last:
            np.clip(z, 0, 4, out=z)
        if train:
            cache.append((a, z))
        return z

    n = len(x)
    count = spec.depth if spec.arch == "tcn" else 0
    for i in range(count):
        h = layer(h.reshape(-1, params[2 * i].shape[0]), i)
    if spec.history:
        x = np.concatenate([x, h.reshape(n, -1)], axis=1)
    z = layer(layer(x, count), count + 1, True)
    return sigmoid(z), cache


def gradient(spec, params, cache, y, prob):
    delta = (prob - y) / y.size
    grads = [None] * len(params)
    for i in reversed(range(len(cache))):
        a, z = cache[i]
        if i != len(cache) - 1:
            delta = delta.reshape(z.shape) * ((z > 0) & (z < 4))
        grads[2 * i : 2 * i + 2] = [a.T @ delta, delta.sum(0)]
        if i:
            delta = delta @ params[2 * i].T
            if i == len(cache) - 2:
                delta = delta[:, -spec.channels :]
    return grads


def train(spec, x, h, y, seed, epochs, batch, checkpoints=()):
    start = perf_counter()
    rng = np.random.default_rng(seed)
    params = init(spec, x, h, y, rng)
    m, v = ([np.zeros_like(p) for p in params] for _ in range(2))
    steps = 0
    saved = {}
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(y))
        for j in range(0, len(y), batch):
            idx = order[j : j + batch]
            yy = y[idx]
            prob, cache = forward(spec, params, x[idx], h[idx] if spec.history else h, True)
            grads = gradient(spec, params, cache, yy, prob)
            steps += 1
            rate = spec.lr * np.sqrt(1 - 0.999**steps) / (1 - 0.9**steps)
            for w, g, a, b in zip(params, grads, m, v):
                a *= 0.9
                a += 0.1 * g
                b *= 0.999
                b += 0.001 * g * g
                w -= rate * a / (np.sqrt(b) + 1e-8)
        if epoch in checkpoints or epoch == epochs:
            saved[epoch] = ([w.copy() for w in params], perf_counter() - start)
    return saved


def pack(params, bits, fusion_only=False):
    # Power-of-two weight steps. Activations are Q0.7, then unsigned Q3.5.
    layers = []
    for i in range(0, len(params), 2):
        w, b = params[i : i + 2]
        top = (1 << (bits - 1)) - 1
        exponent = int(np.ceil(np.log2(max(float(abs(w).max()), 1e-9) / top)))
        input_step = 2.0 ** (-7 if i == 0 and not fusion_only else -5)
        bias_step = max(float(np.abs(b).max()), 1e-12) / (input_step * (2**22 - 1))
        exponent = max(exponent, int(np.ceil(np.log2(bias_step))))
        weight = np.rint(w / 2.0**exponent).astype(np.int8)
        assert np.max(abs(weight)) <= top
        # The fusion layer aligns static and temporal branches at Q3.5.
        bias = np.rint(b.astype("d") / (input_step * 2.0**exponent)).astype(np.int32)
        shift = (
            (-7 if i == 0 and not fusion_only else -5)
            + exponent
            + (4 if i == len(params) - 2 else 5)
        )
        layers.append((weight, bias, shift))
    return layers


def integer(spec, packed, x, h, exact=False, fusion_only=False):
    # Float32 BLAS is an exact integer dot product below the asserted 24-bit
    # bound. An int32 implementation provides an independent audit.
    dtype = np.int32 if exact else np.float32

    def to_input(a, bits):
        return np.clip(np.rint(a * (1 << bits)), -128, 127).astype(dtype)

    def layer(a, i, last=False):
        w, b, shift = packed[i]
        bound = w.shape[0] * 128 * int(abs(w).max()) + int(abs(b.astype(np.int64)).max())
        assert bound < 2**24
        acc = a @ w.astype(dtype) + b.astype(dtype)
        out = np.rint(acc.astype("f") * (2.0**shift))
        return np.clip(out, -128 if last else 0, 128).astype(dtype, copy=False)

    n = len(x)
    count = spec.depth if spec.arch == "tcn" else 0
    x = to_input(x, 5 if count or fusion_only else 7)
    if spec.history:
        h = to_input(h, 5 if fusion_only else 7)
    for i in range(count):
        h = layer(h.reshape(-1, packed[i][0].shape[0]), i)
    if spec.history:
        x = np.concatenate([x, h.reshape(n, -1)], axis=1)
    logits = layer(layer(x, count), count + 1, True)
    return SIGMOID_LUT[logits.astype(np.int32) + 128]


SIGMOID_LUT = np.rint(255 * sigmoid(np.arange(-128, 129) / 16)).astype(np.uint8)
