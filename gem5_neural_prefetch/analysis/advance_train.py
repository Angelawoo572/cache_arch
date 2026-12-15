"""Choose an integer distance head on early counter-stream offers only."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from statistics import mean, stdev

import numpy as np
from address_data import CFG
from discover_train import update
from plan_io import EARLY, LATER, OUT, RAW, SEEDS, STEPS, write
from plan_targets import records, windows

DEST = OUT / "advance"
# Producer-trigger one-hot is constant on this stream. Omit queue delay, which
# varies with discovery latency. No PC, VA, word response or oracle relation.
GROUPS = {
    "feedback": (3, 4, 5, 6, 7, 18),
    "timing": (8, 9, 10, 11, 23),
    "link": (12, 13, 14, 19),
    "movement": (15, 16, 17),
}
N = len(STEPS) + 1
SPLIT = {}


def features(mode):
    return sorted(j for key, ids in GROUPS.items() if mode != "no_" + key for j in ids)


def data(w):
    e, y, good = records(w)
    signal = []
    for mask in windows(w, e["at"]):
        x = e["x"][mask].copy()
        x[:, 21] = 0
        g = good[mask]
        ids = y["id"][mask]
        labels = credit(ids, g)
        signal.append((x, labels))
    return signal


def credit(ids, good):
    # Each future load fragment owns one unit, shared over all timely
    # (logging trigger, candidate distance) pairs in the same split.
    y = np.zeros((len(ids), N), "f")
    _, inv, n = np.unique(ids[good], return_inverse=True, return_counts=True)
    y[:, :-1][good] = 1 / n[inv]
    y[:, -1] = ~good.any(1)
    return y


def batch(omit, j):
    return tuple(
        np.concatenate([SPLIT[w][j][i] for w in EARLY if w.split("_")[1] != omit]) for i in range(2)
    )


def initial(seed, k, h):
    rng = np.random.default_rng(seed)
    return [
        rng.normal(0, np.sqrt(2 / k), (k, h)).astype("f"),
        np.zeros(h, "f"),
        rng.normal(0, np.sqrt(2 / h), (h, N)).astype("f"),
        np.zeros(N, "f"),
    ]


def gradient(p, x, y):
    h = x @ p[0] + p[1]
    np.clip(h, 0, 127 / 32, out=h)
    z = h @ p[2] + p[3]
    z -= z.max(1, keepdims=True)
    np.exp(z, out=z)
    z *= y.sum(1, keepdims=True) / z.sum(1, keepdims=True)
    z -= y
    z /= len(x)
    dh = z @ p[2].T
    dh[(h == 0) | (h >= 127 / 32)] = 0
    return [x.T @ dh, dh.sum(0), h.T @ z, z.sum(0)]


def quantize(p):
    def encode(x, scale, bound):
        return np.clip(np.rint(x * scale), -bound, bound).astype("i")

    return [
        encode(x, s, b)
        for x, s, b in zip(p, [32, 4096, 32, 1024], [127, 32767, 127, 32767], strict=True)
    ]


def train(inputs, seed, h, lr, epochs):
    x, y = inputs
    x = x.astype("f") / 128
    rng = np.random.default_rng(seed)
    p = initial(seed, x.shape[1], h)
    m = [np.zeros_like(a) for a in p]
    v = [a.copy() for a in m]
    b = CFG["batch"] * 4
    tick = 0
    for ep in range(1, max(epochs) + 1):
        order = rng.permutation(len(x))
        for j in range(0, len(x), b):
            idx = order[j : j + b]
            tick += 1
            update(p, m, v, gradient(p, x[idx], y[idx]), tick, lr)
        if ep in epochs:
            yield ep, quantize(p)


def scores(p, x):
    # Exact signed integer inference. Retain 32-bit accumulators.
    h = (x.astype("i") @ p[0] + p[1] + 64) >> 7
    np.clip(h, 0, 127, out=h)
    return h @ p[2] + p[3]


def evaluate(p, inputs, cut=None):
    x, y = inputs
    z = scores(p, x)
    choice = z[:, :-1].argmax(1)
    i = np.arange(len(x))
    margin = z[i, choice] - z[:, -1]
    weight = y[i, choice]
    total = float(y[:, :-1].sum(dtype=np.float64))
    if cut is None:
        # Integer margins permit exact threshold search without subsampling.
        lo = margin.min()
        count = np.bincount(margin - lo)[::-1].cumsum()
        mass = np.bincount(margin - lo, weights=weight)[::-1].cumsum()
        cut = int(margin.max() - np.argmax(2 * mass / (total + count)))
    fire = margin >= cut
    got = float(weight[fire].sum(dtype=np.float64))
    sent = int(fire.sum())
    return dict(
        cut=cut,
        offers=len(x),
        launches=sent,
        credit=got,
        total=round(total),
        any_timely=int(np.count_nonzero(weight[fire])),
        f1=2 * got / max(1, total + sent),
        **{
            f"step_{step}": int(np.count_nonzero(fire & (choice == i)))
            for i, step in enumerate(STEPS)
        },
    )


def hardware(k, h):
    lanes = CFG["mac_lanes"]
    macs = (k + N) * h
    ii = (k * h + lanes - 1) // lanes + (h * N + lanes - 1) // lanes
    return {"latency": ii + 2, "ii": ii, "macs": macs, "bits": macs * 8 + 16 * (h + N) + 32 + k * 5}


def export(path, index, p):
    with path.open("w") as f:
        print(len(index), len(p[1]), file=f)
        print(*index, file=f)
        for w in p:
            print(*w.ravel(), file=f)


def run(config):
    seed, h, lr, epochs, mode, omit = config
    idx = features(mode)

    def inputs(j):
        x, y = batch(omit, j)
        return np.ascontiguousarray(x[:, idx]), y

    dev = inputs(1)
    rows = []
    for ep, p in train(inputs(0), seed, h, lr, epochs):
        result = evaluate(p, dev)
        key = f"{mode}_h{h}_r{lr}_e{ep}"
        if omit:
            key = f"omit_{omit}"
        file = RAW / f"advance_{key}_{seed}.txt"
        export(file, idx, p)
        rows.append(
            dict(
                key=key,
                seed=seed,
                width=h,
                rate=lr,
                epoch=ep,
                mode=mode,
                omit=omit,
                **result,
                **hardware(len(idx), h),
            )
        )
    return rows


def summarize(rows):
    out = []
    for key in sorted({r["key"] for r in rows}):
        s = [r for r in rows if r["key"] == key]
        out.append(
            {
                j: s[0][j]
                for j in ("key", "mode", "width", "rate", "epoch", "latency", "ii", "macs", "bits")
            }
            | {
                "f1": mean(r["f1"] for r in s),
                "sd": stdev(r["f1"] for r in s),
                "launches": mean(r["launches"] for r in s),
                "credit": mean(r["credit"] for r in s),
            }
        )
    return out


def winner(rows):
    return max(rows, key=lambda r: (r["f1"], -r["bits"]))


def save(chosen, rows, name):
    manifest = []
    for r in rows:
        if chosen and r["key"] != chosen["key"]:
            continue
        key = f"omit_{r['omit']}" if r["omit"] else "full"
        file = f"measurement/plan/advance/{key}_{r['seed']}.txt"
        (OUT.parent.parent / file).write_bytes(
            (RAW / f"advance_{r['key']}_{r['seed']}.txt").read_bytes()
        )
        manifest.append(
            dict(
                seed=r["seed"],
                file=file,
                **{
                    j: r[j]
                    for j in ["cut", "latency", "ii", "macs", "bits"]
                    + (["omit"] if r["omit"] else [])
                },
            )
        )
    write("advance/" + name, manifest)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for w in EARLY:
        SPLIT[w] = data(w)
    import multiprocessing as mp

    with ProcessPoolExecutor(7, mp_context=mp.get_context("fork")) as pool:

        def collect(args):
            rows = []
            for i, block in enumerate(pool.map(run, args)):
                rows.extend(block)
                if i % 5 == 4:
                    print("fit", i + 1, flush=True)
            return rows

        rows = collect(
            (s, h, lr, CFG["epochs"], "all", "")
            for h, lr, s in product(CFG["hidden"][:3], CFG["lr"], SEEDS)
        )
        first = winner(summarize(rows))
        print(first, flush=True)
        write("advance/width", rows)
        rows += collect(
            (s, first["width"], first["rate"], CFG["epochs"], "no_" + m, "")
            for m, s in product(GROUPS, SEEDS)
        )
        stats = summarize(rows)
        best = winner(stats)
        print(best, flush=True)
        write("advance/dev", rows)
        write("advance/summary", stats)
        save(best, rows, "selected")
        (DEST / "choice.json").write_text(json.dumps(best, indent=2) + "\n")
        refits = collect(
            (s, best["width"], best["rate"], [best["epoch"]], best["mode"], omit)
            for omit, s in product(sorted({w.split("_")[1] for w in LATER}), SEEDS)
        )
        write("advance/refits", refits)
        save(None, refits, "omit")
    print("PASS")


if __name__ == "__main__":
    main()
