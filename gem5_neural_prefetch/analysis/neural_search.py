"""Select the gate using only prefixes and suffixes of the eight early phases."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from time import perf_counter

import numpy as np
from indicator_train import metrics, quantize
from neural_data import CFG, FEATURES, collect, load_window, names, write
from neural_model import Spec, forward, integer, pack, train
from sklearn.tree import DecisionTreeRegressor


def baseline(arch):
    if arch == "tree":
        return Spec("tree", depth=6, hidden=0, lr=0)
    if arch == "flat":
        return Spec("flat", history=8)
    if arch == "tcn":
        return Spec("tcn", history=8, kernel=2, channels=4, depth=3)
    return Spec(arch)


FAMILIES = ("tree", "mlp", "flat", "tcn")
OBJECTIVES = (
    "credit",
    "gap",
    "name",
    "fixed",
    "observed",
    "blend",
    "credit+gap",
    "observed+gap",
    "gap+credit",
)


def candidates():
    for arch in FAMILIES:
        base = baseline(arch)
        for label in OBJECTIVES:
            yield replace(base, label=label)
        for label in ("credit", "gap"):
            b = replace(base, label=label)
            if arch == "tree":
                for d in CFG["tree_depth"]:
                    yield replace(b, depth=d)
                for h in [4, 8, 16]:
                    yield replace(b, history=h)
            else:
                for w in CFG["hidden"]:
                    yield replace(b, hidden=w)
                for lr in CFG["lr"]:
                    yield replace(b, lr=lr)
                if arch == "flat":
                    for h in [4, 16]:
                        yield replace(b, history=h)
                if arch == "tcn":
                    for k in CFG["kernel"]:
                        for d in CFG["tcn_layers"]:
                            if k**d <= 16:
                                for c in CFG["channels"]:
                                    yield replace(b, kernel=k, depth=d, history=k**d, channels=c)


def extras(selected):
    for arch, b in selected.items():
        if arch == "flat":
            b = replace(b, history=8)
        for part in FEATURES:
            if part in ("reversed", "unordered") and not b.history:
                continue
            yield replace(b, inputs=part)
        for tag in CFG["tags"]:
            yield replace(b, tag=tag)


def refine(selected):
    # Extend edge winners and test whether more capacity helps on the best label.
    for arch, b in selected.items():
        for inputs in dict.fromkeys((b.inputs, "core")):
            v = replace(b, inputs=inputs)
            if arch == "tree":
                for d in (8, 10, 12, 14):
                    yield replace(v, depth=d)
                continue
            for width in (*CFG["hidden"], 64):
                yield replace(v, hidden=width)
            for rate in CFG["lr"]:
                yield replace(v, lr=rate)
            if arch == "tcn":
                for k, d in ((2, 2), (2, 3), (2, 4), (3, 2)):
                    for c in CFG["channels"]:
                        yield replace(v, kernel=k, depth=d, history=k**d, channels=c)
            if arch == "flat":
                for h in (4, 8, 16):
                    yield replace(v, history=h)


def tree_x(x, h):
    if h.size:
        x = np.concatenate([x, h.reshape(len(x), -1)], 1)
    return np.clip(np.rint(x * 128), -128, 127).astype(np.int8)


def fit(spec, x, h, y, seed, epochs, checkpoints):
    if spec.arch == "tree":
        t = perf_counter()
        model = DecisionTreeRegressor(
            max_depth=spec.depth, min_samples_leaf=CFG["leaf_min"], random_state=seed
        )
        model.fit(tree_x(x, h), y)
        return {0: (model, perf_counter() - t)}
    return train(spec, x, h, y, seed, epochs, CFG["batch"], checkpoints)


def encode(spec, model, bits):
    return model if spec.arch == "tree" or bits == 32 else pack(model, bits)


def predict(spec, model, bits, x, h):
    if spec.arch == "tree":
        return quantize(model.predict(tree_x(x, h))).reshape(len(x), -1)
    if bits == 32:
        return quantize(forward(spec, model, x, h)[0])
    return integer(spec, model, x, h)


def measures(y, q):
    r = {}
    for key in ("fixed", "observed", "gap", "multi"):
        r[key + "_ap"], r[key + "_brier"] = metrics(y[key], q)
    r["merit"] = (r["fixed_ap"] + r["observed_ap"]) / 2
    return r


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


CACHE = {}


def init_cache():
    # Cache validation examples before forking. The model cannot observe a later phase.
    for split in ("fit", "dev"):
        CACHE[split] = [load_window(w, "32", split) for w in names()]


def trial(job):
    index, phase, spec = job

    def blocks(split):
        return (
            CACHE[split] if spec.tag == "32" else [load_window(w, spec.tag, split) for w in names()]
        )

    x, h, y = collect(spec, blocks("fit"))
    val = blocks("dev")
    vx, vh, _ = collect(spec, val)
    boundaries = np.cumsum([len(r[0]) for r in val])[:-1]
    epoch_list = CFG["epochs"] if phase != "refine" else CFG["longer"]
    trained = fit(spec, x, h, y, CFG["seed"], max(epoch_list), epoch_list)
    result = []
    for epoch, (weights, seconds) in trained.items():
        for bits in [8] if spec.arch == "tree" else CFG["bits"]:
            model = encode(spec, weights, bits)
            q = predict(spec, model, bits, vx, vh)[:, 0]
            stats = [measures(t, s) for (_, _, t), s in zip(val, np.split(q, boundaries))]
            row = dict(
                id=f"{index:03d}e{epoch}q{bits}",
                phase=phase,
                **asdict(spec),
                features=x.shape[1],
                seq_features=h.shape[2],
                heads=y.shape[1],
                nodes=weights.tree_.node_count if spec.arch == "tree" else 0,
                bits=bits,
                epoch=epoch,
                examples=len(x),
                seconds=seconds,
                **average(stats),
            )
            result.append((row, stats))
    print(index, phase, spec.arch, spec.inputs, spec.label, spec.tag, round(seconds, 2), flush=True)
    return result


def config(r):
    return Spec(**{k: r[k] for k in Spec.__dataclass_fields__})


def leaders(rows):
    return {
        a: max((r for r in rows if r["arch"] == a and r["bits"] <= 8), key=lambda r: r["merit"])
        for a in FAMILIES
    }


def screen(jobs):
    init_cache()
    data = []
    rows = []
    done = set()
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork")) as pool:
        for phase in ("structure", "signals", "refine"):
            if phase == "structure":
                specs = candidates()
            else:
                seeds = {k: config(r) for k, r in leaders(rows).items()}
                specs = extras(seeds) if phase == "signals" else refine(seeds)
            tasks = []
            for spec in specs:
                key = (spec, phase == "refine")
                if key in done:
                    continue
                tasks.append((len(done), phase, spec))
                done.add(key)
            data.extend(item for g in pool.map(trial, tasks) for item in g)
            rows = [item[0] for item in data]
            write("search.csv", rows)
            write(
                "search_windows.csv",
                [dict(id=r["id"], window=w, **s) for r, v in data for w, s in zip(names(), v)],
            )
            best = leaders(rows)
            write("selected.csv", list(best.values()))
            print("best", phase, [(a, r["id"], r["merit"]) for a, r in best.items()], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=8)
    screen(p.parse_args().jobs)
