"""Ablate order and refit the five development-selected encoders across algorithms.

Keep the input snapshot, labels and model family choices fixed. Withholding
an algorithm affects only the fit of the address encoder, since the upstream
indicator is already fixed for the study.
"""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import address_temporal as model
import numpy as np
from address_data import samples

DATA = {}


def shuffle(history, span, seed, split):
    """Permute published steps independently in each event's visible suffix."""
    if not span:
        return history
    out = history.copy()
    selected = out[:, -span:]
    rng = np.random.default_rng(np.random.SeedSequence([seed, span, split]))
    weights = rng.random(selected.shape[:2])
    weights[selected[:, :, 0] == 0] = -1
    order = np.argsort(weights, axis=1, kind="stable")
    selected[:] = np.take_along_axis(selected, order[:, :, None], axis=1)
    return out


def arrays(split, shape, seed, shuffled, mask=None):
    data = DATA[split]
    x, h, y = [data[key] for key in ("x", "seq", "y")]
    if shuffled:
        h = shuffle(h, shape.history, seed, ["train", "dev", "test"].index(split))
    if mask is None:
        return x, h, y
    return x[mask], h[mask], y[mask]


def fit(shape, seed, rate, epoch, shuffled, omit):
    if not shuffled and not omit:
        saved = model.checkpoint(shape, seed, rate, epoch)
        arch, layers = model.load_image(saved)
        assert arch == shape
        return layers
    mask = DATA["train"]["algorithm"] != omit if omit else None
    x, h, y = arrays("train", shape, seed, shuffled, mask)
    ((_, params),) = model.train(shape, x, h, y, seed, rate, model.CONFIG["batch"], [epoch])
    return model.pack(params)


def report(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("split", "window", "arch", "shuffled", "omit"))
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        _, window, *_ = key
        if window not in ("all", "nonPR"):
            continue
        c = np.mean([r["credit1"] for r in group])
        h = np.mean([r["top1"] for r in group])
        print(*key, "credit1", round(c, 5), "top1", round(h, 5), flush=True)


def run(task):
    shape, seed, rate, epoch, shuffled, omit = task
    layers = fit(shape, seed, rate, epoch, shuffled, omit)
    rows = []
    for split in ["test"] if omit else ["dev", "test"]:
        data = DATA[split]
        mask = (data["algorithm"] == omit) if omit else np.ones(len(data["x"]), bool)
        if not mask.any():
            continue
        x, h, y = arrays(split, shape, seed, shuffled, mask)
        windows = data["window"][mask]
        logits = model.infer(shape, layers, x, h)
        groups = {w: windows == w for w in np.unique(windows)}
        if not omit:
            groups["all"] = np.ones(len(windows), bool)
            groups["nonPR"] = data["algorithm"][mask] != "pr"
        for name, idx in groups.items():
            rows.append(
                dict(
                    split=split,
                    window=name,
                    arch=shape.arch,
                    history=shape.history,
                    width=shape.width,
                    seed=seed,
                    lr=rate,
                    epoch=epoch,
                    shuffled=int(shuffled),
                    omit=omit,
                    best_credit=float(y[idx].max(1).sum(dtype="d")),
                    **model.metrics(logits[idx], y[idx]),
                )
            )
    return rows


def serialize(shape, seed, rate, epoch):
    path = model.checkpoint(shape, seed, rate, epoch)
    arch, layers = model.load_image(path)
    assert arch == shape
    for i, (weight, bias, exponent) in enumerate(layers):
        yield {
            "arch": shape.arch,
            "history": shape.history,
            "width": shape.width,
            "seed": seed,
            "lr": rate,
            "epoch": epoch,
            "layer": i,
            "inputs": len(weight),
            "outputs": len(bias),
            "exponent": exponent,
            "weight_i8": weight.tobytes().hex(),
            "bias_le_i32": bias.astype("<i4").tobytes().hex(),
        }


def load_image(rows, arch, seed):
    records = [r for r in rows if r["arch"] == arch and int(r["seed"]) == seed]
    shape = model.Shape(arch, int(records[0]["history"]), int(records[0]["width"]))
    layers = []
    for i, r in enumerate(records):
        assert i == int(r["layer"])
        weight = np.frombuffer(bytes.fromhex(r["weight_i8"]), dtype="i1")
        bias = np.frombuffer(bytes.fromhex(r["bias_le_i32"]), dtype="<i4")
        weight = weight.reshape(int(r["inputs"]), int(r["outputs"]))
        layers.append((weight, bias, int(r["exponent"])))
    return shape, layers


def summarize(rows):
    """Pool sample counts and credits before averaging across network seeds."""
    groups = {}
    for row in rows:
        if row["window"] in {"all", "nonPR"}:
            continue
        split = "unseen" if row["omit"] else row["split"]
        for scope in ("all", "nonPR"):
            if scope == "nonPR" and "_pr_" in row["window"]:
                continue
            group = groups.setdefault((split, scope, row["arch"], row["shuffled"]), {})
            group.setdefault(row["seed"], []).append(row)
    for (split, scope, arch, shuffled), fits in groups.items():
        stats = []
        for windows in fits.values():
            points = sum(r["events"] for r in windows)
            credit = sum(r["weight"] for r in windows)
            best = sum(r["best_credit"] for r in windows)
            measures = {
                k: sum(r[k] * r["events"] for r in windows) / points
                for k in ("top1", "top4", "mrr")
            }
            for name in ("credit1", "credit4"):
                measures[name] = sum(r[name] * r["weight"] for r in windows) / credit
            measures["utility"] = measures["credit1"] * credit / best
            stats.append(measures)
        summary = {
            "split": split,
            "scope": scope,
            "arch": arch,
            "shuffled": shuffled,
            "seeds": len(fits),
            "events": points,
            "credit": credit,
            "best_credit": best,
        }
        for name in stats[0]:
            values = [r[name] for r in stats]
            summary[name] = float(np.mean(values))
            summary[name + "_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0
        yield summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    for split in ("train", "dev", "test"):
        data = samples(split)
        data["algorithm"] = np.array([w.split("_")[1] for w in data["window"]])
        DATA[split] = data
    names = np.unique(DATA["train"]["algorithm"])
    chosen = [r for r in model.read("sweep") if int(r["selected"])]
    base = []
    for r in chosen:
        shape = model.Shape(r["arch"], int(r["history"]), int(r["width"]))
        for seed in model.CONFIG["replicas"][: int(r["seeds"])]:
            base.append((shape, seed, float(r["lr"]), int(r["epoch"])))
    model.write("weights", [r for t in base for r in serialize(*t)])
    images = model.read("weights")
    for t in base:
        shape, seed, _lr, _epoch = t
        arch, original = model.load_image(model.checkpoint(*t))
        net, restored = load_image(images, shape.arch, seed)
        assert net == arch
        for left, right in zip(original, restored, strict=True):
            for a, b in zip(left, right, strict=True):
                np.testing.assert_array_equal(a, b)
    tasks = [(*t, False, "") for t in base]
    tasks += [(*t, True, "") for t in base if t[0].arch not in ("mlp", "attention")]
    with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("fork")) as pool:
        ordered = [r for batch in pool.map(run, tasks) for r in batch]
        model.write("order", ordered)
        report(ordered)
        ref = {
            (key, r["arch"], int(r["seed"])): r for key in ("test", "dev") for r in model.read(key)
        }
        for r in ordered:
            if not r["shuffled"] and r["window"] == "all":
                expected = ref[r["split"], r["arch"], r["seed"]]
                assert r["credit1"] == float(expected["credit1"])
        tasks = [(*t, False, omit) for t in base for omit in names]
        transfer = [r for batch in pool.map(run, tasks) for r in batch]
        model.write("transfer", transfer)
        model.write("summary", list(summarize(ordered + transfer)))


if __name__ == "__main__":
    main()
