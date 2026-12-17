"""Teach the local Indicator to favor reachable loads that held up Fast.

Use the same shadow examples as route_fit. The outcome is still an exact
timely match to a Fast plus shadow gap. A second target further requires the
load to have blocked retirement after issue under Fast. Share its observed
pending cycles across matching training queries. No future timestamp, load
identifier or ROB observation is available to the MLP at inference.

Calibration maximizes distinct pending cycles reached as a fraction of those
available, minus the existing admission price times the fraction admitted.
These are recorded exposures, not a prediction of cycles saved. All arms use
the same archived timing labels. Real inference delay is paid in gem5.
"""

import argparse
import hashlib
import itertools
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from address_data import EARLY, LATER, SEEDS
from brain_c_fit import credit, encode
from brain_c_train import pr
from brain_results import means
from route_fit import (
    EPOCHS,
    HIDDEN,
    INPUTS,
    LEARNING,
    MODELS,
    PRICES,
    resources,
    score,
    train,
)
from route_joint import _grad
from route_joint_data import BANK
from route_trials import OUT as ROUTING
from route_trials import ROOT, STUDY, WORK, freeze, load, read, write

OUT = ROOT / "dual/gate"
TEMP = WORK.parent / "dual/gate"
FEATURES = INPUTS["local"]
POLICY = load("policy.json")
PRICE = POLICY["arms"][POLICY["selected"]]["local"]
KEYS = ["label", "features", "hidden", "lr", "epochs"]


def collect(later):
    """Join targets to the reference run using packed window and retired ordinal."""
    runs = read(ROOT / "groups" / ("head.csv" if later else "early_rob.csv"))
    meta = read(ROUTING / ("joint_examples.csv" if later else "examples.csv"))
    splits = (2,) if later else (0, 1)
    batches = {s: [] for s in splits}
    records = []
    for i, w in enumerate(LATER if later else EARLY):
        (run,) = [r for r in runs if r["arm"] == "fast" and r["window"] == w]
        n = int(run["load_commits"])
        m = next(r for r in meta if r["window"] == w)
        assert n == int(run["rob_loads"]) == int(m["loads"])
        boundary = int(m["split_ordinal"])
        assert (boundary == 0) == later
        path = STUDY / run["run"] / "m5out/rob_head.bin"
        rob = np.memmap(path, mode="r", dtype="<u4").reshape(n, 8)
        pending = rob[:, 1].copy()
        assert int(pending.sum()) == int(run["rob_pending"])
        for s in splits:
            if later:
                with np.load(BANK / f"{i}_2.npz") as pack:
                    rows = pack["examples"]
            else:
                rows = np.load(WORK / f"local_{i}_{s}.npy")
            assert np.all(rows["lane"] == 0) and np.all(rows["split"] == min(s, 1))
            lo, hi = (boundary, n) if s else (0, boundary)
            query = rows["query"]
            assert np.all((query >= lo) & (query < hi))
            assert np.all(query[1:] > query[:-1])
            hit = rows["target"] > 0
            packed = rows["target"][hit]
            assert np.all(packed >> 28 == i)
            target = packed & ((1 << 28) - 1)
            assert np.all((target > query[hit]) & (target < hi))
            wt = np.zeros(len(rows), dtype="u4")
            wt[hit] = pending[target]
            unique = np.unique(target)
            batches[s].append((rows, wt, np.full(len(rows), i, "i4")))
            records.append(
                {
                    "window": w,
                    "split": s,
                    "samples": len(rows),
                    "positive": len(target),
                    "pending_positive": int((wt > 0).sum()),
                    "targets": len(unique),
                    "pending_targets": int((pending[unique] > 0).sum()),
                    "pending_cycles": int(pending[unique].sum()),
                    "local_delay": m["local_delay"],
                }
            )
    write(OUT / ("samples_later.csv" if later else "samples_early.csv"), records)
    return [tuple(map(np.concatenate, zip(*batches[s], strict=True))) for s in splits]


def cost(features, hidden):
    inputs = len(FEATURES[features])
    c = resources(inputs, hidden)
    scratch = inputs + 5 * hidden + 4
    return dict(
        **c,
        scratch_bytes=scratch,
        bytes=c["model_bytes"] + scratch,
        parameters=c["macs"] + hidden + 1,
    )


def fit(rows, pending, seed, features, label, hidden, lr):
    """Preserve the old initialization, minibatches, Adam and integer encoding."""
    ix = FEATURES[features]
    if label == "timely":
        yield from train(rows, seed, ix, "target", hidden, lr, EPOCHS)
        return
    assert label == "pending"
    pos = pending > 0
    weights = np.where(pos, credit(rows["target"]) * pending, 1.0).astype("f")
    for mask in (pos, ~pos):
        weights[mask] *= len(rows) / (2 * weights[mask].sum())
    x = np.ascontiguousarray(rows["x"][:, ix], dtype="f") / 32
    y = pos.astype("f")
    rng = np.random.default_rng(seed)
    params = (
        rng.normal(0, np.sqrt(2 / len(ix)), (len(ix), hidden)).astype("f"),
        np.full(hidden, 0.1, "f"),
        rng.normal(0, np.sqrt(2 / hidden), hidden).astype("f"),
        np.zeros(1, "f"),
    )
    m, v = ([np.zeros_like(p) for p in params] for _ in range(2))
    t = 0
    for epoch in range(1, max(EPOCHS) + 1):
        order = rng.permutation(len(rows))
        for start in range(0, len(rows), 1024):
            idx = order[start : start + 1024]
            _, grads = _grad(x[idx], None, None, y[idx], weights[idx], params)
            t += 1
            alpha = lr * np.sqrt(1 - 0.999**t) / (1 - 0.9**t)
            for p, g, mt, vt in zip(params, grads, m, v, strict=True):
                mt *= 0.9
                mt += 0.1 * g
                vt *= 0.999
                vt += 0.001 * g * g
                p -= alpha * mt / (np.sqrt(vt) + 1e-8)
        if epoch in EPOCHS:
            yield epoch, encode(*params)


def calibrate(ids, pending, logits):
    # A distinct target crosses the cutoff at its highest observed query score.
    pos = np.flatnonzero(ids)
    _, first, inv = np.unique(ids[pos], return_index=True, return_inverse=True)
    charge = pending[pos[first]]
    assert charge.sum() and np.array_equal(charge[inv], pending[pos])
    z = logits - logits.min()
    best = np.zeros(len(first), "i4")
    np.maximum.at(best, inv, z[pos])
    size = int(z.max()) + 2  # Includes a cutoff that admits nothing.

    def cumul(index, mass=None):
        return np.bincount(index, weights=mass, minlength=size)[::-1].cumsum()[::-1]

    covered, cycles, admit = cumul(best), cumul(best, charge), cumul(z)
    result = {"ap": float(pr(ids > 0, logits)), "pending_ap": float(pr(pending > 0, logits))}
    for name, price in PRICES.items():
        gain = cycles / charge.sum() - price * admit / len(ids)
        at = size - 1 - np.argmax(gain[::-1])
        result.update(
            {
                name + "_cut": int(at + logits.min()),
                name + "_gain": float(gain[at]),
                name + "_reach": int(covered[at]),
                name + "_cycles": int(cycles[at]),
                name + "_admit": int(admit[at]),
            }
        )
    return result


def init(tr, dev):
    global TRAIN, DEV
    TRAIN, DEV = tr, dev


def sweep(job):
    seed, features = job
    tr, wt, _ = TRAIN
    dev, pending, _ = DEV
    output = []
    for label, hidden, lr in itertools.product(("timely", "pending"), HIDDEN, LEARNING):
        for ep, image in fit(tr, wt, seed, features, label, hidden, lr):
            logits = score(dev, FEATURES[features], image)
            row = dict(
                seed=seed,
                features=features,
                label=label,
                hidden=hidden,
                lr=lr,
                epochs=ep,
                **cost(features, hidden),
                **calibrate(dev["target"], pending, logits),
            )
            output.append((row, image))
    print("local gate", seed, features, len(output), flush=True)
    return output


def serialize(path, row, image):
    w, b, v, d, shift = image
    ix = FEATURES[row["features"]]
    with path.open("w") as f:
        print("route1", len(ix), len(b), shift, row["ii"], row["latency"], row["cut"], file=f)
        print(*ix, file=f)
        np.savetxt(f, np.c_[b, w.T], fmt="%d")
        print(int(d[0]), *v, file=f)


def infer(path, rows):
    result = subprocess.check_output([TEMP / "check", path], input=rows["x"].tobytes())
    scores = np.frombuffer(result, "<i4")
    assert len(scores) == len(rows)
    return scores


def model_path(kind, seed):
    if kind == "original":
        return MODELS / f"local_{seed}.txt"
    if kind == "pending":
        return OUT / f"local_{seed}.txt"
    return TEMP / f"{kind}_{seed}.txt"


def train_all(jobs):
    tr, dev = collect(False)
    work = list(itertools.product(SEEDS, FEATURES))
    with ProcessPoolExecutor(jobs, initializer=init, initargs=(tr, dev)) as pool:
        fitted = [m for part in pool.map(sweep, work) for m in part]
    screen = [r for r, _ in fitted]
    write(OUT / "screen.csv", screen)
    fields = [PRICE + "_" + k for k in ("gain", "reach", "cycles", "admit")]
    fields += ["pending_ap", "ap", "macs", "model_bytes", "latency"]
    ranking = list(means(screen, KEYS, fields))
    assert all(r["seeds"] == len(SEEDS) for r in ranking)
    ranking.sort(key=lambda r: (-r[PRICE + "_gain"], -r["pending_ap"], r["macs"], r["epochs"]))
    write(OUT / "ranking.csv", ranking)
    old = load("architecture.json")["local"]
    selected = next(r for r in ranking if r["label"] == "pending")
    # Hold the architecture and optimizer fixed to isolate each feature removal.
    variants = {
        "timely": next(r for r in ranking if r["label"] == "timely"),
        "pending": selected,
        "same_shape_timely": dict(selected, label="timely"),
        **{"pending_" + f: dict(selected, features=f) for f in FEATURES},
    }
    spec = {kind: {k: cfg[k] for k in KEYS} for kind, cfg in variants.items()}
    freeze(OUT / "choice.json", {"price": PRICE, "variants": spec})
    cuts = load("cuts.json")["local"]
    manifest = []
    for seed in SEEDS:
        original = {k: old[k] for k in KEYS}
        original["label"] = "timely"
        for kind, conf in {"original": original, **spec}.items():
            ((r, image),) = [
                pair
                for pair in fitted
                if pair[0]["seed"] == seed and all(pair[0][k] == v for k, v in conf.items())
            ]
            path = model_path(kind, seed)
            cut = cuts[str(seed)][PRICE] if kind == "original" else r[PRICE + "_cut"]
            row = dict(kind=kind, cut=cut, **r)
            if kind != "original":
                serialize(path, row, image)
            logits = infer(path, dev[0])
            assert np.array_equal(logits, score(dev[0], FEATURES[r["features"]], image))
            manifest.append(dict(**row, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    write(OUT / "manifest.csv", manifest)
    write(OUT / "selected.csv", [r for r in manifest if r["kind"] == "pending"])


def reached(ids, pending, keep):
    pos = np.flatnonzero(keep & (ids > 0))
    _, first = np.unique(ids[pos], return_index=True)
    mass = pending[pos[first]]
    return {"targets": len(mass), "exposed": int((mass > 0).sum()), "cycles": int(mass.sum())}


def evaluate():
    manifest = read(OUT / "manifest.csv")
    ((rows, pending, win),) = collect(True)
    ids = rows["target"]
    scopes = {
        "all": win >= 0,
        "no_pr": np.array(["_pr_" not in w for w in LATER])[win],
        "no_bfs": np.array(["_bfs_" not in w for w in LATER])[win],
        **{w: win == i for i, w in enumerate(LATER)},
    }
    results = []
    for seed in SEEDS:
        group = [r for r in manifest if int(r["seed"]) == seed]
        assert group[0]["kind"] == "original"
        for r in group:
            path = model_path(r["kind"], seed)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
            scores = infer(path, rows)
            take = scores >= int(r["cut"])
            if r["kind"] == "original":
                original = take.copy()
            # Retrospective budget matching only. Sort within a later window,
            # break ties by trigger ordinal, never use this threshold online.
            matched = np.zeros(len(rows), bool)
            for i in range(len(LATER)):
                idx = np.flatnonzero(win == i)
                order = np.argsort(-scores[idx], kind="stable")
                matched[idx[order[: original[idx].sum()]]] = True
            if r["kind"] == "original":
                assert np.array_equal(take, matched)
            for scope, mask in scopes.items():
                assert matched[mask].sum() == original[mask].sum()
                rec = {
                    "kind": r["kind"],
                    "seed": seed,
                    "scope": scope,
                    "samples": int(mask.sum()),
                    "admitted": int(take[mask].sum()),
                    "equal_admitted": int(matched[mask].sum()),
                    "ap": float(pr(ids[mask] > 0, scores[mask])) if ids[mask].any() else "",
                    "pending_ap": float(pr(pending[mask] > 0, scores[mask]))
                    if pending[mask].any()
                    else "",
                }
                for prefix, which in (
                    ("available", mask),
                    ("reached", mask & take),
                    ("equal", mask & matched),
                ):
                    for k, value in reached(ids, pending, which).items():
                        rec[prefix + "_" + k] = value
                rec.update(cost(r["features"], int(r["hidden"])))
                results.append(rec)
    write(OUT / "later_by_seed.csv", results)
    write(OUT / "summary.csv", list(means(results, ["kind", "scope"], list(results[0])[3:])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--later", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    TEMP.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "analysis/route_check.cc",
            "-o",
            TEMP / "check",
        ],
        check=True,
    )
    if args.later:
        evaluate()
    else:
        train_all(args.jobs)


if __name__ == "__main__":
    main()
