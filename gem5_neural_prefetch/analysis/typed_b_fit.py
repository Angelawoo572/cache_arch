"""Fit hard top-1 cross-attention. Delayed future matches supply supervision only."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np
from address_data import CFG, EARLY, LATER, SEEDS
from discover_train import grad, parameters, scores, update
from typed_b_data import OUT, WORK, dump

FRAME = np.dtype(
    [("q", "i1", 8), ("key", "i1", (16, 8))]
    + [(name, "u1", 16) for name in ["lag", "trials", "exact", "gaps"]]
)
assert FRAME.itemsize == 200


@lru_cache(4)
def samples(stage, omit="full"):
    test = stage == "test"
    suffix = "train" if stage == "train" else "eval"
    return np.concatenate(
        [
            np.fromfile(WORK / f"{w}_{suffix}.bin", FRAME)
            for w in (LATER if test else EARLY)
            if omit == "full" or (w.split("_")[1] == omit) == test
        ]
    )


def inputs(f, h, label):
    ok = (f["lag"][:, :h] > 0) & (f["lag"][:, :h] <= h)
    q = f["q"].astype("f") / 32
    k = f["key"][:, :h].astype("f") / 32
    y = np.zeros((len(q), h + 1), "f")
    value = {"stable": f["exact"], "useful": f["gaps"], "joint": f["exact"] + f["gaps"]}[label]
    y[:, :h] = value[:, :h] * ok / np.maximum(1, f["trials"][:, :h])
    y[:, -1] = y[:, :h].max(1) == 0
    y /= y.sum(1, keepdims=True)
    return q, k, y, ok


def fit(f, seed, h, d, rate, stop, label):
    x = inputs(f, h, label)
    rng = np.random.default_rng(seed)
    p = parameters(seed, h, d)
    p[2][:h] = 0
    m = [np.zeros_like(w) for w in p]
    v = [w.copy() for w in m]
    step = 0
    bs = CFG["batch"] * 2
    for ep in range(1, stop + 1):
        ids = rng.permutation(np.flatnonzero(x[-1].any(1)))
        for start in range(0, len(ids), bs):
            idx = ids[start : start + bs]
            step += 1
            g = grad(p, *(a[idx] for a in x), False)
            update(p, m, v, g, step, rate)
        if ep in CFG["epochs"] or ep == stop:
            yield ep, [np.clip(np.rint(w * 32), -127, 127).astype("i") for w in p]


def evaluate(f, p, cut=None):
    h = p[-1].shape[0] - 1
    count = ((f["lag"] > 0) & (f["lag"] <= h)).sum(1)
    idx, margin = scores({"q": f["q"], "key": f["key"], "count": count}, p)
    rows = np.arange(len(idx))
    hit = (f["gaps"][rows, idx] > 0) & (count > 0)
    positive = (f["gaps"].max(1) > 0).sum()
    if cut is None:
        order = np.argsort(-margin)
        ends = np.r_[np.where(np.diff(margin[order]))[0], len(margin) - 1]
        f1 = 2 * hit[order].cumsum()[ends] / (positive + ends + 1)
        cut = int(margin[order[ends[np.argmax(f1)]]])
    sent = (margin >= cut) & (count > 0)
    good = sent & hit
    amb = count > 1
    return {
        "cut": cut,
        "n": len(f),
        "positive": positive,
        "sent": sent.sum(),
        "hits": good.sum(),
        "verified": ((f["exact"][rows, idx] > 0) & sent).sum(),
        "ambiguous": amb.sum(),
        "amb_hits": (amb & good).sum(),
        "amb_first": (amb & sent & (f["gaps"][:, 0] > 0)).sum(),
        "macs": int(((count + 1) * (count > 0) * 9 * p[0].shape[1]).sum()),
        "f1": 2 * good.sum() / max(1, positive + sent.sum()),
    }


def export(path, p, cut, support=2, leads=(1, 1, 1)):
    h, d = p[-1].shape
    with path.open("w") as f:
        print("typed1", h - 1, d, cut, support, *leads, file=f)
        for w in [p[0], p[1], p[2][-1]]:
            print(*w.flatten(), file=f)


def screen(args):
    h, d, label, rate = args
    rows = []
    for ep, p in fit(samples("train"), SEEDS[0], h, d, rate, max(CFG["epochs"]), label):
        rows.append(
            dict(h=h, d=d, label=label, rate=rate, epoch=ep, **evaluate(samples("eval"), p))
        )
    return rows


def refit(args):
    cfg, omit, seed = args
    for _, p in fit(
        samples("train", omit), seed, cfg["h"], cfg["d"], cfg["rate"], cfg["epoch"], cfg["label"]
    ):
        pass
    dev = evaluate(samples("eval", omit), p)
    path = WORK / f"{omit}_{seed}.txt"
    export(path, p, dev["cut"])
    return dict(omit=omit, seed=seed, **dev)


def main():
    with ProcessPoolExecutor(6) as ex:
        rows = [
            r
            for run in ex.map(
                screen, product([4, 8, 16], [2, 4], ["stable", "useful", "joint"], CFG["lr"])
            )
            for r in run
        ]
        dump("screen", rows)
        # Equal F1 resolves in favor of a cheaper rank operation.
        best = max(rows, key=lambda r: (r["f1"], -r["macs"], -r["epoch"]))
        cfg = {k: best[k] for k in ["h", "d", "label", "rate", "epoch"]}
        print("Winner", cfg, best, flush=True)
        (OUT / "architecture.json").write_text(json.dumps(cfg, indent=2) + "\n")
        algs = sorted({w.split("_")[1] for w in EARLY})
        design = list(product([cfg], ["full", *algs], SEEDS))
        dev = []
        for row in ex.map(refit, design):
            dev.append(row)
            print(row["omit"], row["seed"], row["f1"], flush=True)
        dump("calibration", dev)


if __name__ == "__main__":
    main()
