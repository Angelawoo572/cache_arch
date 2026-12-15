"""Fit distance classes plus an explicit abstention class on early prefixes."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from statistics import mean

import numpy as np
from address_data import CFG, SEEDS
from distance_data import CONTROL, Bank, layouts, sample
from rebook import WORK, write

MODELS = WORK / "weights"
RATES = CFG["lr"]
STEPS = CFG["stream_epochs"]
WIDTHS = CFG["hidden"][:3]


@lru_cache(maxsize=6)
def inputs(bank, tag, omit):
    x, y = sample(bank, tag, 0, omit)
    return x[:, 0], y


def learned(bank, hidden, rate, seed, omit=None, max_epochs=None, mask=()):
    x, y = inputs(bank, "train", omit)
    if mask:
        x = x.copy()
        x[:, list(mask)] = 0
    rng = np.random.default_rng(seed)
    p = []
    for a, b in [(x.shape[1], hidden), (hidden, y.shape[1])]:
        p.extend([rng.normal(0, np.sqrt(2 / (a + b)), (a, b)).astype("f"), np.zeros(b, "f")])
    m = [np.zeros_like(v) for v in p]
    v = [np.zeros_like(v) for v in p]
    bs = CFG["batch"]
    step = 0
    for ep in range(1, (max_epochs or max(STEPS)) + 1):
        idx = rng.permutation(len(x))
        for i in range(0, len(idx), bs):
            ids = idx[i : i + bs]
            a = x[ids]
            b = y[ids]
            h = np.clip(a @ p[0] + p[1], 0, 127 / 32)
            z = h @ p[2] + p[3]
            z -= z.max(1, keepdims=True)
            np.exp(z, out=z)
            dz = (z * (b.sum(1, keepdims=True) / z.sum(1, keepdims=True)) - b) / len(a)
            dh = (dz @ p[2].T) * ((h > 0) & (h < 127 / 32))
            step += 1
            factor = rate * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for j, g in enumerate([a.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0)]):
                m[j] *= 0.9
                m[j] += 0.1 * g
                v[j] *= 0.999
                v[j] += 0.001 * g * g
                p[j] -= factor * m[j] / (np.sqrt(v[j]) + 1e-8)
        if ep in STEPS or ep == max_epochs:
            yield ep, p


def pack(p):
    data = []
    for j, scale in enumerate((127, 32)):
        w, b = p[2 * j : 2 * j + 2]
        q = 2.0 ** np.floor(np.log2(127 / np.max(abs(w))))
        data.append(
            {
                "w": np.rint(w * q).astype("i").tolist(),
                "b": np.rint(b * (q * scale)).astype("i").tolist(),
                "scale": int(q * scale),
            }
        )
    return data


def predict(x, layers):
    z = np.rint(x * 127)
    for j, layer in enumerate(layers):
        z = z @ np.asarray(layer["w"], "f") + np.asarray(layer["b"], "f")
        z = np.rint(z * (32 / layer["scale"]))
        if not j:
            z = np.clip(z, 0, 127)
    return z


def performance(y, z):
    idx = z[:, :-1].argmax(1)
    top = z[np.arange(len(y)), idx] - z[:, -1]
    credit = y[np.arange(len(y)), idx]
    # Proxy for screening: normalized timely credit minus proposal fraction.
    order = np.argsort(-top, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(top[order])), len(order) - 1]
    total = max(y[:, :-1].max(1).sum(), 1e-9)
    fraction = (ends + 1) / len(y)
    cum = credit[order].cumsum(dtype="d")[ends] / total
    best = np.argmax(cum - fraction)
    return {
        "criterion": cum[best] - fraction[best],
        "coverage": cum[best],
        "rate": fraction[best],
        "cutoff": int(top[order[ends[best]]]),
        "upper": float(credit.sum() / total),
        "p10": int(np.quantile(top, 0.9)),
        "p25": int(np.quantile(top, 0.75)),
        "p37": int(np.quantile(top, 0.63)),
    }


def name(s, h, lr, ep):
    return f"{s.key}_h{h}_r{lr}_e{ep}"


def architecture(s, h):
    p = (s.bins + 3) * h + h * (s.bins + 1)
    return {"macs": p, "weights_bits": 8 * p + 32 * (h + s.bins + 1) + 32, "state_bits": s.bits()}


def fit_job(t):
    s, h, lr, seed, stop = t
    x, y = inputs(s, "dev", None)
    rows = []
    for ep, p in learned(s, h, lr, seed, max_epochs=stop):
        key = name(s, h, lr, ep)
        model = pack(p)
        row = dict(
            key=key,
            bank=s.key,
            **vars(s),
            hidden=h,
            lr=lr,
            epoch=ep,
            seed=seed,
            **architecture(s, h),
            **performance(y, predict(x, model)),
        )
        rows.append(row)
        if stop is None or ep == stop:
            (MODELS / f"{key}_{seed}.json").write_text(json.dumps(model))
    return rows


def gather(tasks, pool, tag):
    results = []
    for i, part in enumerate(pool.map(fit_job, tasks)):
        results.extend(part)
        if i % 100 == 0:
            print(tag, i, len(tasks), flush=True)
    write(tag + "_seeds", results)
    groups = {}
    for r in results:
        groups.setdefault(r["key"], []).append(r)
    agg = []
    for rs in groups.values():
        t = rs[0].copy()
        del t["seed"]
        for k in ["criterion", "coverage", "rate", "upper", "cutoff", "p10", "p25", "p37"]:
            t[k] = mean(r[k] for r in rs)
        agg.append(t)
    write(tag, agg)
    return sorted(agg, key=lambda z: -z["criterion"])


def bankof(row):
    return Bank(*(int(row[k]) for k in ["bins", "width", "step", "depth", "decay"]))


def screen(n):
    MODELS.mkdir(exist_ok=True)
    all_banks = list(layouts())
    with ProcessPoolExecutor(n) as pool:
        coarse = gather(
            [(s, 4, RATES[1], seed, STEPS[1]) for s, seed in product(all_banks, SEEDS)],
            pool,
            "banks",
        )
        # Each capacity, spacing style and history budget gets a chance.
        cases = {CONTROL}
        for key in ["bins", "width", "depth", "decay"]:
            for v in sorted({r[key] for r in coarse}):
                cases.add(bankof(next(r for r in coarse if r[key] == v)))
        for overlap in [False, True]:
            cases.add(bankof(next(r for r in coarse if (r["width"] != r["step"]) == overlap)))
        selected = sorted(cases, key=lambda s: s.key)
        print("banks", len(selected), [k.key for k in selected], flush=True)
        final = gather(
            [(s, h, lr, seed, None) for s, h, lr, seed in product(selected, WIDTHS, RATES, SEEDS)],
            pool,
            "hidden",
        )
    print("best", final[0], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=16)
    screen(p.parse_args().jobs)
