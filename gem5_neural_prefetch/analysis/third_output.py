"""A trainable C confidence output on a read-only indicator hidden vector.

The label, dictionary, train sample and development clock follow the original
confidence tree. No gradient ever passes into the four frozen hidden units.
"""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, stdev

import numpy as np
from address_data import (
    CFG,
    EARLY,
    FROZEN,
    LATER,
    OUT,
    SEEDS,
    WINDOWS,
    boundary,
    labels,
)
from address_history import NAMES, read_history
from address_infer import score_tree
from address_model import Spec, cost
from address_replay import Window
from address_runtime import choose
from indicator_data import arrays
from neural_model import SIGMOID_LUT, pack
from third_output_extract import REPORT, WORK, write

SETUP = json.loads((OUT / "predictor.json").read_text())
TREE = json.loads((OUT / "confidence.json").read_text())
TRAIN = {}
MODELS = {}


def hidden(w):
    return np.fromfile(WORK / w / "hidden.u8", "u1").reshape(-1, FROZEN["shape"][1])


def data(w):
    r, e, _, a = labels(w)
    meta, x, _ = read_history(w)
    h = hidden(w)
    assert len(r) == len(h) and np.array_equal(meta["event"], r["event"])
    y = np.zeros(len(r), "u1")
    timely = ((e["flags"] & 1) != 0) & np.isin(e["delta"], SETUP["model"]["delta"])
    y[a[timely]] = 1
    tree = score_tree(x[:, [NAMES.index(k) for k in TREE["names"]]], TREE["nodes"])
    d = WORK / w
    tree.tofile(d / "tree_score.u8")
    (tree >= TREE["cut"]).astype("u1").tofile(d / "tree.u8")
    y.tofile(d / "dictionary_label.u8")
    if w in EARLY:
        span = WINDOWS[w]["period"] * FROZEN["horizon"]
        edge = boundary(w)
        fit = np.flatnonzero(meta["tick"] + span < edge)
        rng = np.random.default_rng(CFG["seed"] + EARLY.index(w))
        sample = np.sort(rng.choice(fit, min(CFG["screen_per_window"], len(fit)), replace=False))
        dev = (meta["tick"] >= edge) & (meta["tick"] + span < int(arrays(w)["tick"][-1]))
        dev.astype("u1").tofile(d / "third_dev.u8")
        return h[sample], y[sample], h[dev], y[dev]
    return None


def fit(x, y, seed, lr, epochs):
    """Minimize binary cross entropy, using the same Adam settings as the gate."""
    n = x.shape[1]
    z = np.column_stack([x.astype("d") / 32, np.ones(len(x))])
    rng = np.random.default_rng(seed)
    weights = rng.normal(0, np.sqrt(2 / (n + 1)), n + 1)
    weights[-1] = 0
    m = np.zeros_like(weights)
    v = m.copy()
    batch = CFG["batch"]
    step = 0
    for ep in range(1, max(epochs) + 1):
        order = rng.permutation(len(z))
        for i in range(0, len(z), batch):
            step += 1
            ids = order[i : i + batch]
            h = z[ids]
            p = 1 / (1 + np.exp(-np.clip(h @ weights, -40, 40)))
            grad = h.T @ (p - y[ids]) / len(ids)
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            rate = lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            weights -= rate * m / (np.sqrt(v) + 1e-8)
        if ep in epochs:
            yield ep, weights.copy()


def quantize(params, bits):
    (q,) = pack([params[:-1, None], params[-1:]], bits, fusion_only=True)
    return {"weights": q[0].ravel().tolist(), "bias": int(q[1][0]), "shift": int(q[2])}


def score(h, model):
    z = h.astype("i4") @ np.array(model["weights"], "i4") + model["bias"]
    logits = np.clip(np.rint(z * (2.0 ** model["shift"])), -128, 128).astype("i4")
    return SIGMOID_LUT[128 + logits]


def stats(s, y, cut):
    offered = np.cumsum(np.bincount(s, minlength=256)[::-1])[::-1]
    correct = np.cumsum(np.bincount(s[y > 0], minlength=256)[::-1])[::-1]
    precision = correct / np.maximum(offered, 1)
    recall = correct / max(1, correct[0])
    ap = float(np.dot(precision, -np.diff(recall, append=0)))
    return {
        "n": len(y),
        "positive": int(correct[0]),
        "sent": int(offered[cut]),
        "tp": int(correct[cut]),
        "precision": float(precision[cut]),
        "recall": float(recall[cut]),
        "ap": ap,
        "brier": float(np.mean((s / 255 - y) ** 2)),
    }


def screen(task):
    seed, lr = task
    x, y, h, target = TRAIN["arrays"]
    records = []
    for ep, p in fit(x, y, seed, lr, CFG["stream_epochs"]):
        for b in (4, 8):
            model = quantize(p, b)
            s = score(h, model)
            q = stats(s, target, 0)
            records.append(
                dict(seed=seed, lr=lr, epochs=ep, bits=b, ap=q["ap"], brier=q["brier"], **model)
            )
    return records


def select(records):
    groups = {}
    for r in records:
        key = tuple(r[k] for k in ["lr", "epochs", "bits"])
        groups.setdefault(key, []).append(r)
    table = []
    for (lr, epochs, bits), g in groups.items():
        assert {r["seed"] for r in g} == set(SEEDS)
        table.append(
            {
                "lr": lr,
                "epochs": epochs,
                "bits": bits,
                "ap": mean(z["ap"] for z in g),
                "ap_sd": stdev(z["ap"] for z in g),
                "brier": mean(z["brier"] for z in g),
                "selected": 0,
            }
        )
    top = max(table, key=lambda a: (a["ap"], -a["brier"], -a["bits"]))
    top["selected"] = 1
    write("settings", table)
    print("chosen", top, flush=True)
    return {r["seed"]: r for r in groups[top["lr"], top["epochs"], top["bits"]]}


def project(w):
    h = hidden(w)
    for seed, m in MODELS.items():
        s = score(h, m)
        s.tofile(WORK / w / f"projection_{seed}.u8")
    return w


def calibration(w):
    # Same early stall-retention minus proposal fraction criterion as the
    # depth-six tree. Recompute the recent-line history for every cutoff.
    t = Window(w)
    p = SETUP["decision"]["neural"]
    result = []
    for seed, m in MODELS.items():
        model = json.loads((OUT / "models" / f"offset_{seed}.json").read_text())
        c = cost(Spec(**model["spec"]))
        assert (
            c["latency"] + p["extra"] <= FROZEN["gate"]["decision"]
            and c["ii"] <= FROZEN["gate"]["query_ii"]
        )
        q = t.predict(model, p["k"])
        s = np.fromfile(WORK / w / f"projection_{seed}.u8", "u1")
        prev = None
        for cut in m["cuts"]:
            can = s >= cut
            if prev is None or not np.array_equal(can, prev):
                pred = choose(t.line, q, can, p["depth"])
                sent = int(np.count_nonzero((pred != 0) & t.keep))
                ticks = mean(r["net_ticks"] for r in t.result(pred))
                prev = can
            result.append((seed, cut, ticks, sent))
    print(w, "calibration ready", flush=True)
    return result


def tune(parts):
    curve = []
    for seed, m in MODELS.items():
        trial = []
        for cut in m["cuts"]:
            g = [(t, n) for part in parts for i, j, t, n in part if (i, j) == (seed, cut)]
            ticks = sum(k for k, v in g)
            n = sum(v for k, v in g)
            if cut == 0:
                t0, n0 = ticks, n
            trial.append(
                {
                    "seed": seed,
                    "cut": cut,
                    "net_ticks": ticks,
                    "sent": n,
                    "retained": ticks / t0,
                    "line_fraction": n / n0,
                    "separation": ticks / t0 - n / n0,
                    "selected": 0,
                }
            )
        best = max(trial, key=lambda r: r["separation"])
        best["selected"] = 1
        m["cut"] = best["cut"]
        curve.extend(trial)
    write("calibration", curve)
    with (REPORT / "third_weights.txt").open("w") as f:
        for seed, m in MODELS.items():
            print(seed, m["shift"], m["bias"], m["cut"], *m["weights"], file=f)
    print("cutoffs", [m["cut"] for m in MODELS.values()], flush=True)


def outcomes():
    metrics = []
    for phase, keys in [("dev", EARLY), ("later", LATER)]:
        y = {w: np.fromfile(WORK / w / "dictionary_label.u8", "u1") for w in keys}
        use = {
            w: np.fromfile(WORK / w / "third_dev.u8", "u1") != 0 if phase == "dev" else slice(None)
            for w in keys
        }
        for seed, m in [(0, TREE), *MODELS.items()]:
            name = "head" if seed else "tree"
            scorefile = f"projection_{seed}.u8" if seed else "tree_score.u8"
            points = {}
            for w in keys:
                s = np.fromfile(WORK / w / scorefile, "u1")
                if seed:
                    (s >= m["cut"]).astype("u1").tofile(WORK / w / f"third_{seed}.u8")
                points[w] = (s[use[w]], y[w][use[w]])
            for scope in [*keys, "all", "nonPR"]:
                group = [
                    p
                    for w, p in points.items()
                    if scope in (w, "all") or (scope == "nonPR" and "_pr_" not in w)
                ]
                x, target = map(np.concatenate, zip(*group))
                metrics.append(
                    dict(
                        phase=phase,
                        scope=scope,
                        model=name,
                        seed=seed,
                        cut=m["cut"],
                        **stats(x, target, m["cut"]),
                    )
                )
    write("metrics", metrics)
    for m in metrics:
        if m["scope"] == "all" and m["phase"] == "later":
            print(m, flush=True)


def main(jobs):
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(jobs, mp_context=ctx) as pool:
        parts = [v for v in pool.map(data, WINDOWS) if v is not None]
    TRAIN["arrays"] = tuple(map(np.concatenate, zip(*parts)))
    print("prefix/dev", list(map(len, TRAIN["arrays"])), flush=True)
    with ProcessPoolExecutor(jobs, mp_context=ctx) as pool:
        records = [
            r
            for batch in pool.map(screen, [(i, lr) for i in SEEDS for lr in CFG["lr"]])
            for r in batch
        ]
    write("search", records)
    MODELS.update(select(records))
    _, _, x, _ = TRAIN["arrays"]
    for m in MODELS.values():
        m["cuts"] = sorted({0, *np.unique(score(x, m)).tolist()})
    with ProcessPoolExecutor(jobs, mp_context=ctx) as pool:
        list(pool.map(project, WINDOWS))
        tune(list(pool.map(calibration, EARLY)))
    outcomes()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=8)
    main(p.parse_args().jobs)
