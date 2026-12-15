"""Screen causal temporal readouts on the early suffix only."""

import argparse
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
from statistics import mean

import numpy as np
from address_data import CFG, FROZEN, SEEDS
from address_temporal import pack
from distance_encoders import encode, evaluate
from stream_a_data import BANKS, WORK, samples, save


@dataclass(frozen=True)
class Arch:
    bank: int
    steps: int
    channels: int
    hidden: int
    features: str = "base"
    shuffled: bool = False

    @property
    def z(self):
        return BANKS[self.bank]

    @property
    def b(self):
        return self.z.bins

    @property
    def key(self):
        return f"b{self.bank}_{self.steps}_{self.channels}_{self.hidden}_{self.features}_{int(self.shuffled)}"

    def idx(self, past):
        b = self.b
        names = list(range(b + 2))
        if self.features.endswith("no_reward"):
            names.remove(b)
        if self.features.endswith("no_step"):
            names.remove(b + 1)
        if self.features.endswith("no_mass"):
            names = names[b:]
        if self.features.startswith(("service", "full")):
            names.append(b + 2)
        if past and not self.features.endswith("no_fast"):
            names.extend([b + 3, b + 4])
        if self.features.startswith(("interval", "full")):
            names.append(b + 5)
        return names

    def shape(self):
        k = self.channels
        for i in range(self.steps.bit_length() - 1):
            yield 2 * (k if i else len(self.idx(True))), k
        n = len(self.idx(False)) + k
        if self.hidden:
            yield n, self.hidden
            n = self.hidden
        yield n, self.b + 1

    def cost(self):
        dims = list(self.shape())
        split = max(0, self.steps.bit_length() - 1)
        groups = FROZEN["lanes"] // 8
        ii = [math.ceil(d / 8) * math.ceil(n / groups) for d, n in dims]
        mac = [d * n for d, n in dims]
        params = sum(mac) + 4 * sum(n for d, n in dims) + len(dims) + 2
        hist = len(self.idx(True)) + (self.steps - 1) * self.channels if self.steps else 0
        queries = max(1, math.ceil(math.log2(self.b + 1) / 3))
        # Same recent filter and six low byte-address bits per tag / pending write
        # as the previous study. The ablations mask features on an unchanged table.
        recent_bits = 4 * 41 + 2
        sidecar_bits = 6 * (FROZEN["state"]["slots"] + FROZEN["state"]["fifo"])
        # Independent dot groups on the same MAC port. Charge the serial update as well.
        return {
            "read_mac": sum(mac[split:]),
            "update_mac": sum(mac[:split]),
            "ii": sum(ii),
            "latency": sum(ii) + queries + 1 + int(bool(self.hidden)),
            "full_mac": sum(m * (self.steps >> (i + 1)) for i, m in enumerate(mac[:split]))
            + sum(mac[split:]),
            "model_bytes": params,
            "history_bytes": hist * FROZEN["state"]["slots"],
            "state_bytes": (self.z.bits() + recent_bits + sidecar_bits + 7) // 8,
            "queue_bytes": FROZEN["gate"]["queue"] * (6 + self.channels) if self.steps else 0,
        }


@lru_cache(maxsize=6)
def data(a, tag, omit=None, target="direct"):
    x, y = samples(a.z, tag, omit, target)
    current = np.ascontiguousarray(x[:, 0, a.idx(False)])
    if not a.steps:
        return current, None, y
    hist = np.ascontiguousarray(x[:, -a.steps :, a.idx(True)])
    if a.shuffled:
        # Row-specific permutation of prior steps only, never the current input.
        rng = np.random.default_rng(CFG["seed"] + ["train", "dev", "test"].index(tag))
        hist = hist[np.arange(len(hist))[:, None], rng.random(hist.shape[:2]).argsort(axis=1)]
    return current, hist, y


def forward(a, p, x, h, digital=False, ste=False):
    idx = 0
    cache = []

    def layer(z, final=False):
        nonlocal idx
        if digital:
            w, b, e = p[idx]
            s = np.rint((z @ w.astype("i") + b) * 2.0 ** (e - int(final))).astype("i")
            v = np.clip(s, -128, 128) if final else np.clip(s, 0, 127)
            if ste:
                cache.append((z.astype("f") / 32, v.astype("f") / (16 if final else 32)))
        else:
            s = z @ p[2 * idx] + p[2 * idx + 1]
            v = s if final else np.clip(s, 0, 127 / 32)
            cache.append((z, v))
        idx += 1
        return v

    if digital:
        x = np.rint(32 * x).astype("i")
        if a.steps:
            h = np.rint(32 * h).astype("i")
    if a.steps:
        for _ in range(a.steps.bit_length() - 1):
            h = layer(h.reshape(-1, h.shape[-1] * 2))
        x = np.column_stack((x, h))
    if a.hidden:
        x = layer(x)
    return layer(x, True), cache


def backward(a, p, cache, z, y):
    dz = np.exp(z - z.max(1, keepdims=True))
    dz = (dz * (y.sum(1, keepdims=True) / dz.sum(1, keepdims=True)) - y) / len(y)
    g = [None] * len(p)
    for i in range(len(cache) - 1, -1, -1):
        x, v = cache[i]
        if i != len(cache) - 1:
            if a.steps and i == a.steps.bit_length() - 2:
                dz = dz[:, -a.channels :]
            dz = dz.reshape(v.shape) * ((v > 0) & (v < 127 / 32))
        g[2 * i] = x.T @ dz
        g[2 * i + 1] = dz.sum(0)
        if i:
            dz = dz @ p[2 * i].T
    return g


def fit(a, seed, lr, epochs, omit=None, target="direct", qat=False):
    rng = np.random.default_rng(seed)
    x, h, y = data(a, "train", omit, target)
    p = []
    for d, n in a.shape():
        p.extend([rng.normal(0, np.sqrt(2 / (d + n)), (d, n)).astype("f"), np.zeros(n, "f")])
    # Initialize abstention from this training fold only.
    prior = np.log(1 + y.sum(0, dtype="d"))
    p[-1][:] = prior - prior.mean()
    m = [np.zeros_like(t) for t in p]
    v = [np.zeros_like(t) for t in p]
    step = 0
    for ep in range(1, max(epochs) + 1):
        order = rng.permutation(len(y))
        for start in range(0, len(y), CFG["batch"]):
            ids = order[start : start + CFG["batch"]]
            history = h[ids] if a.steps else None
            if qat:
                # Integer forward pass. The gradient uses dequantized weights
                # and straight-through derivatives for the rounding operations.
                image = pack(p)
                z, cache = forward(a, image, x[ids], history, digital=True, ste=True)
                actual = p.copy()
                for j, (weight, _, shift) in enumerate(image):
                    actual[2 * j] = weight.astype("f") * (2.0**shift)
                g = backward(a, actual, cache, z.astype("f") / 16, y[ids])
            else:
                z, cache = forward(a, p, x[ids], history)
                g = backward(a, p, cache, z, y[ids])
            step += 1
            rate = lr * math.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for w, grad, m1, v1 in zip(p, g, m, v, strict=True):
                m1 *= 0.9
                m1 += 0.1 * grad
                v1 *= 0.999
                v1 += 0.001 * grad * grad
                w -= rate * m1 / (np.sqrt(v1) + 1e-8)
        if ep in epochs:
            yield ep, pack(p)


def train(task):
    a, seed, lr, _epochs, omit, target = task[:6]
    x, h, y = data(a, "dev", omit, target)
    out = []
    for ep, img in fit(*task):
        z, _ = forward(a, img, x, h, True)
        row = dict(
            key=f"{a.key}_{lr}_{ep}",
            **vars(a),
            **vars(a.z),
            seed=seed,
            lr=lr,
            epoch=ep,
            omitted=omit or "none",
            target=target,
            **a.cost(),
            **evaluate(z, y),
        )
        m = z[:, :-1].max(axis=1) - z[:, -1]
        for t in (10, 25, 37):
            row[f"p{t}"] = int(np.quantile(m, 1 - t / 100))
        out.append(dict(**row, image=encode(img)))
    return out


def run(tasks, jobs, tag):
    out = []
    with ProcessPoolExecutor(jobs) as pool:
        for i, part in enumerate(pool.map(train, tasks)):
            if i % 20 == 0:
                print(tag, i, len(tasks), flush=True)
            out.extend(part)
    save(tag + "_dev", [{k: v for k, v in r.items() if k != "image"} for r in out])
    return out


def groups(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["key"]].append(r)
    out = []
    for g in grouped.values():
        r = {
            k: v
            for k, v in g[0].items()
            if k not in ("image", "seed", "cut", "p10", "p25", "p37", "sent", "hit")
        }
        for k in [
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
            r[k] = mean(d[k] for d in g)
        out.append(r)
    return out


def model(r):
    return Arch(**{k: r[k] for k in vars(Arch(0, 0, 0, 0))})


def order(r):
    return r["score"], -r["ii"], -r["history_bytes"], -r["model_bytes"]


def screen(n):
    options = [
        Arch(i, t, c, h)
        for i, t, c, h in product(range(len(BANKS)), (2, 4, 8), CFG["stream_channels"], (0, 4))
    ]
    tasks = [
        (a, s, CFG["lr"][1], CFG["stream_epochs"][:2], None, "direct")
        for a, s in product(options, SEEDS)
    ]
    raw = run(tasks, n, "screen")
    coarse = groups(raw)
    save("screen", coarse)
    finalists = set()
    for k in ("bank", "steps", "channels", "hidden"):
        for v in {r[k] for r in coarse}:
            finalists.add(model(max((r for r in coarse if r[k] == v), key=order)))
    print("refine", len(finalists), flush=True)
    expanded = sorted(
        {replace(a, features=f) for a in finalists for f in ("base", "full")}, key=lambda a: a.key
    )
    jobs = [
        (a, s, lr, CFG["stream_epochs"], None, "direct")
        for a, s, lr in product(expanded, SEEDS, CFG["lr"])
    ]
    rows = run(jobs, n, "refine")
    table = groups(rows)
    save("refine", table)
    # Private serialized candidates, before the dense suffix chooses a setting.
    import json

    (WORK / "shortlist.json").write_text(json.dumps(rows))
    print("PASS", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    screen(p.parse_args().jobs)
