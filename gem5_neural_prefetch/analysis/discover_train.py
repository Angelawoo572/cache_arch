"""Train cross-attention without supplying known program links as features."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from statistics import mean, stdev

import numpy as np
from address_data import CFG, EARLY, LATER, SEEDS
from discover_data import OUT, WORK, dump

FRAME = np.dtype(
    [
        ("tick", "<u8"),
        ("mask", "<u4"),
        ("exact", "<u4"),
        ("count", "u1"),
        ("gap", "u1"),
        ("pad", "V6"),
        ("q", "i1", 8),
        ("key", "i1", (16, 8)),
    ]
)
assert FRAME.itemsize == 160


@lru_cache(8)
def samples(stage, omit=""):
    wins = LATER if stage == "test" else EARLY
    suffix = "train" if stage == "train" else "eval"
    return np.concatenate(
        [
            np.fromfile(WORK / w / f"discovery_{suffix}.bin", FRAME)
            for w in wins
            if not omit or (w.split("_")[1] == omit) == (stage == "test")
        ]
    )


def unpack(frames, h):
    q = frames["q"].astype("f") / 32
    k = frames["key"][:, :h].astype("f") / 32
    pos = np.arange(h)
    ok = pos[None, :] < frames["count"][:, None]
    keys = (frames["exact"][:, None] >> pos[None, :]) & 1
    y = np.zeros((len(q), h + 1), "f")
    y[:, :h] = keys
    y[:, -1] = keys.sum(1) == 0
    y /= y.sum(1, keepdims=True)
    return q, k, y, ok


def parameters(seed, h, d):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, 0.25, shape).astype("f") for shape in [(8, d), (8, d), (h + 1, d)]]


def grad(p, q, k, y, ok, position):
    h = k.shape[1]
    n = len(q)
    z = q @ p[0]
    keys = k @ p[1]
    if position:
        keys += p[2][:h]
    score = np.empty((n, h + 1), "f")
    score[:, :h] = np.einsum("ijk,ik->ij", keys, z)
    score[:, h] = z @ p[2][h]
    score[:, :h][~ok] = -1e8
    score -= score.max(1, keepdims=True)
    np.exp(score, out=score)
    score /= score.sum(1, keepdims=True)
    score -= y
    score /= n
    dq = np.einsum("ijk,ij->ik", keys, score[:, :h]) + score[:, h:] * p[2][h]
    dk = score[:, :h, None] * z[:, None, :]
    de = score.T @ z
    if not position:
        de[:h] = 0
    return [q.T @ dq, k.reshape(-1, 8).T @ dk.reshape(-1, z.shape[1]), de]


def update(p, m, v, g, step, rate):
    fac = rate * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
    for j, a in enumerate(g):
        m[j] *= 0.9
        m[j] += 0.1 * a
        v[j] *= 0.999
        v[j] += 0.001 * a * a
        p[j] -= fac * m[j] / (np.sqrt(v[j]) + 1e-8)


def train(frames, seed, h, d, rate, stop, position):
    x = unpack(frames, h)
    rng = np.random.default_rng(seed)
    p = parameters(seed, h, d)
    if not position:
        p[2][:h] = 0
    m = [np.zeros_like(w) for w in p]
    v = [w.copy() for w in m]
    step = 0
    bs = CFG["batch"] * 2
    for ep in range(1, stop + 1):
        ids = rng.permutation(len(frames))
        for i in range(0, len(frames), bs):
            idx = ids[i : i + bs]
            step += 1
            g = grad(p, *(z[idx] for z in x), position)
            update(p, m, v, g, step, rate)
        if ep in CFG["epochs"] or ep == stop:
            yield ep, [np.clip(np.rint(w * 32), -127, 127).astype("i") for w in p]


def scores(frames, p):
    h = p[-1].shape[0] - 1
    z = (frames["q"].astype("i") @ p[0] + 16) // 32
    keys = (frames["key"][:, :h].astype("i") @ p[1] + 16) // 32 + p[2][:h]
    match = np.einsum("ijk,ik->ij", keys, z)
    match[np.arange(h)[None, :] >= frames["count"][:, None]] = -100000000
    idx = match.argmax(1)
    margin = match[np.arange(len(idx)), idx] - z @ p[2][h]
    return idx, margin


def evaluate(frames, p, cut=None):
    idx, margin = scores(frames, p)
    right = (frames["exact"] >> idx) & 1
    positive = frames["exact"] != 0
    any_valid = (frames["mask"] >> idx) & 1
    if cut is None:
        order = np.argsort(-margin)
        ends = np.r_[np.where(np.diff(margin[order]))[0], len(margin) - 1]
        metric = 2 * right[order].cumsum()[ends] / (positive.sum() + ends + 1)
        cut = int(margin[order[ends[np.argmax(metric)]]])
    sent = margin >= cut
    hit = int((right * sent).sum())
    all_pos = int(positive.sum())
    collisions = (frames["mask"] & (frames["mask"] - 1)) != 0
    return {
        "cut": cut,
        "n": len(idx),
        "positive": all_pos,
        "predicted": int(sent.sum()),
        "hit": hit,
        "exact_before_reject": int(right.sum()),
        "any_hit": int((any_valid * sent).sum()),
        "ambiguous": int(collisions.sum()),
        "ambiguous_correct": int((right * sent * collisions).sum()),
        "precision": hit / max(1, int(sent.sum())),
        "recall": hit / max(1, all_pos),
        "f1": 2 * hit / max(1, all_pos + int(sent.sum())),
        "verified_fraction": float((any_valid * sent).sum() / len(idx)),
    }


def configs():
    return product(SEEDS, [4, 8, 16], [2, 4], CFG["lr"][1:], [True])


def fit(args):
    seed, h, d, lr, position = args
    rows = []
    for ep, p in train(samples("train"), seed, h, d, lr, max(CFG["epochs"]), position):
        m = evaluate(samples("dev"), p)
        k = f"h{h}_d{d}_r{lr}_e{ep}"
        rows.append(dict(key=k, seed=seed, history=h, dim=d, rate=lr, epoch=ep, **m))
        write_model(WORK / f"discover_{k}_{seed}.txt", p, m["cut"])
    return rows


def write_model(path, p, cut):
    h, d = p[-1].shape
    h -= 1
    with path.open("w") as f:
        print(h, d, cut, file=f)
        for a in p:
            print(*a.ravel(), file=f)


def read_model(path):
    h, d, cut, *a = map(int, path.read_text().split())
    w = np.array(a, "i").reshape(17 + h, d)
    return [w[:8], w[8:16], w[16:]], cut


def choose(rows):
    summary = []
    for name in sorted({r["key"] for r in rows}):
        s = [r for r in rows if r["key"] == name]
        summary.append(
            {
                "key": name,
                "history": s[0]["history"],
                "dim": s[0]["dim"],
                "epoch": s[0]["epoch"],
                "rate": s[0]["rate"],
                "f1": mean(r["f1"] for r in s),
                "sd": stdev(r["f1"] for r in s),
                "precision": mean(r["precision"] for r in s),
                "recall": mean(r["recall"] for r in s),
            }
        )
    best = max(summary, key=lambda r: (r["f1"], -r["history"], -r["dim"]))
    for r in summary:
        r["selected"] = int(r == best or r["key"] == best["key"])
    dump("dev_summary", summary)
    (OUT / "encoder.json").write_text(json.dumps(best, indent=2) + "\n")
    return best


def refit(args):
    best, seed, omit, position = args
    h, d, ep, lr = (best[x] for x in ("history", "dim", "epoch", "rate"))
    p = list(train(samples("train", omit), seed, h, d, lr, ep, position))[-1][1]
    f = samples("dev", omit)
    cut = evaluate(f, p)["cut"]
    key = f"omit_{omit}" if omit else ("full" if position else "orderless")
    model = OUT / f"{key}_{seed}.txt"
    write_model(model, p, cut)
    if not omit and position:
        assert model.read_bytes() == (WORK / f"discover_{best['key']}_{seed}.txt").read_bytes()
    return dict(model=key, seed=seed, **evaluate(samples("test", omit), p, cut))


def main():
    with ProcessPoolExecutor(7) as pool:
        results = []
        for i, x in enumerate(pool.map(fit, configs())):
            results += x
            if i % 6 == 0:
                print("sweep", i, flush=True)
        dump("dev", results)
        best = choose(results)
        print(best, flush=True)
        todo = [(best, seed, "", True) for seed in SEEDS]
        todo.extend(
            (best, seed, omit, True)
            for omit in sorted({w.split("_")[1] for w in LATER})
            for seed in SEEDS
        )
        todo.extend((best, seed, "", False) for seed in SEEDS)
        summary = list(pool.map(refit, todo))
        dump("test", summary)
        print("PASS")


if __name__ == "__main__":
    main()
