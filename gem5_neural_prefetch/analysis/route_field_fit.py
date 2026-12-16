"""One future producer element per B edge, with all choices made before it returns."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from brain_c_fit import credit
from brain_results import means
from route_field_data import (
    EARLY,
    LATER,
    LEADS,
    RAW,
    RESULT,
    SEEDS,
    dataset,
    orig,
    select,
)
from route_field_model import HEADS, Model, cost, parse, predict, serialize, train
from route_fit import EPOCHS, LEARNING
from route_trials import OUT, freeze, read, write

# Same measured service and reference dispatch allowance as the B labels.
(BASE,) = {int(r["child_delay"]) for r in read(OUT / "examples.csv")}
# One parallel shift/add for projected addresses and one feature stage.
FEATURE = 2
KINDS = list(HEADS)


@lru_cache(maxsize=2)
def inputs(split):
    return dataset(split)


def spec(kind):
    return cost(Model(kind, ()), k=len(LEADS))


def delay(kind):
    if kind == "fixed":
        return 0
    if kind == "timing":
        return FEATURE + (len(LEADS) - 1).bit_length()
    return FEATURE + spec(kind)["latency"]


def targets(batch, pick, period):
    _, _, labels, wi = batch
    sel = labels[np.arange(len(labels)), pick]
    v = {}
    for typ in ("fast", "residual"):
        chosen = sel[typ].copy()
        chosen[sel[typ + "_slack"] < period] = 0
        ids = np.where(chosen, chosen | (wi.astype("u4") << 28), 0)
        v[typ] = int(np.unique(ids[ids > 0]).size)
        v[typ + "_matches"] = int((ids > 0).sum())
    return v


def train_one(batch, s, typ, kind, lr, epochs):
    x, k, y, wi = batch
    ids = select(y, wi, typ, BASE + delay(kind))
    rewards = credit(ids.ravel()).reshape(ids.shape)
    yield from train(x, k, rewards, s, kind, lr, epochs)


def screen(task):
    kind, seed = task
    training, dev = inputs(0), inputs(1)
    rows = []
    for label, lr in itertools.product(("fast", "residual"), LEARNING):
        for epoch, m in train_one(training, seed, label, kind, lr, EPOCHS):
            pred = predict(m, *dev[:2])
            data = serialize(m)
            assert np.array_equal(pred, predict(parse(data), *dev[:2]))
            path = f"{kind}_{seed}_{label}_{lr}_{epoch}.txt"
            (RAW / path).write_text(data)
            pick = pred.argmax(1)
            rows.append(
                dict(
                    kind=kind,
                    seed=seed,
                    label=label,
                    lr=lr,
                    epoch=epoch,
                    path=path,
                    delay=delay(kind),
                    **spec(kind),
                    **targets(dev, pick, BASE + delay(kind)),
                )
            )
    print(kind, seed, len(rows), flush=True)
    return rows


def constant(batch):
    return [
        dict(lead=int(d), **targets(batch, np.full(len(batch[0]), i), BASE))
        for i, d in enumerate(LEADS)
    ]


def best_fixed(batch):
    return min(constant(batch), key=lambda r: (-r["residual"], -r["fast"], r["lead"]))["lead"]


def calibrate(workers):
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for part in pool.map(screen, itertools.product(KINDS, SEEDS)) for r in part]
    write(RESULT / "screen.csv", rows)
    ranking = list(
        means(rows, ["kind", "label", "lr", "epoch"], ["residual", "fast", "delay", "macs"])
    )
    ranking.sort(
        key=lambda r: (-r["residual"], -r["fast"], r["delay"], r["macs"], r["epoch"], r["lr"])
    )
    write(RESULT / "ranking.csv", ranking)
    dev = inputs(1)
    write(RESULT / "constant.csv", constant(dev))
    conf = {
        "leads": LEADS.tolist(),
        "fixed": best_fixed(dev),
        "winner": ranking[0]["kind"],
        "families": {},
    }
    selected = []
    folder = RESULT / "models"
    folder.mkdir(exist_ok=True)
    for kind in KINDS:
        top = next(r for r in ranking if r["kind"] == kind)
        desc = {k: top[k] for k in ("kind", "label", "lr", "epoch")}
        conf["families"][kind] = desc
        for r in rows:
            if all(r[k] == v for k, v in desc.items()):
                file = folder / f"{kind}_{r['seed']}.txt"
                file.write_text((RAW / r["path"]).read_text())
                selected.append(dict(r, path=str(file.relative_to(RESULT))))
    write(RESULT / "selected.csv", selected)
    freeze(RESULT / "choice.json", conf)


def sub(batch, mask):
    return tuple(x[mask] for x in batch)


def report(batch, group, method, seed, pick, latency):
    n = len(pick)
    count = targets(batch, pick, BASE + latency)
    raw = targets(batch, pick, BASE)
    return dict(
        scope=group,
        method=method,
        seed=seed,
        offers=n,
        extra_cycles=latency,
        **count,
        free_fast=raw["fast"],
        free_residual=raw["residual"],
        **{f"d{d}": int((pick == i).sum()) for i, d in enumerate(LEADS)},
    )


def at(d, n):
    return np.full(n, int(np.flatnonzero(LEADS == d)[0]))


def groups(batch):
    win = batch[3]
    yield "all", np.ones(len(win), bool)
    yield "no_pr", ~np.isin(win, [i for i, w in enumerate(LATER) if "_pr_" in w])
    for i, w in enumerate(LATER):
        yield w, win == i


def later():
    conf = json.loads((RESULT / "choice.json").read_text())
    batch = inputs(2)
    x, k, _, wi = batch
    n = len(wi)
    cases = [
        ("previous", 0, at(orig, n), 0),
        ("fixed", 0, at(conf["fixed"], n), 0),
        ("timing", 0, np.abs(k[:, :, 6]).argmin(1), delay("timing")),
    ]
    for kind, seed in itertools.product(KINDS, SEEDS):
        model = parse((RESULT / "models" / f"{kind}_{seed}.txt").read_text())
        pick = predict(model, x, k).argmax(1)
        cases.append((kind, seed, pick, delay(kind)))
    out = []
    for scope, mask in groups(batch):
        data = sub(batch, mask)
        for method, s, pick, cycles in cases:
            out.append(report(data, scope, method, s, pick[mask], cycles))
    write(RESULT / "later_by_seed.csv", out)
    write(RESULT / "summary.csv", list(means(out, ["scope", "method"], list(out[0])[3:])))


def fold(task):
    program, s = task
    choice = json.loads((RESULT / "choice.json").read_text())
    kind = choice["winner"]
    cfg = choice["families"][kind]
    mask = np.isin(inputs(2)[3], [i for i, w in enumerate(LATER) if w.split("_")[1] == program])
    later = sub(inputs(2), mask)
    tr = dataset(0, program)
    _, model = next(train_one(tr, s, cfg["label"], kind, cfg["lr"], [cfg["epoch"]]))
    fixed = best_fixed(dataset(1, program))
    p = predict(model, *later[:2]).argmax(1)
    n = len(p)
    print(program, s, n, flush=True)
    return [
        report(later, program, "refit", s, p, delay(kind)),
        report(later, program, "retuned_fixed", s, at(fixed, n), 0),
    ]


def transfer(workers):
    programs = sorted({w.split("_")[1] for w in EARLY})
    with ProcessPoolExecutor(workers) as pool:
        out = [r for part in pool.map(fold, itertools.product(programs, SEEDS)) for r in part]
    write(RESULT / "omit_by_seed.csv", out)
    write(RESULT / "omit.csv", list(means(out, ["scope", "method"], list(out[0])[3:])))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["fit", "evaluate", "transfer"])
    cli.add_argument("--jobs", type=int, default=2)
    opt = cli.parse_args()
    if opt.stage == "fit":
        calibrate(opt.jobs)
    elif opt.stage == "transfer":
        transfer(opt.jobs)
    else:
        later()


if __name__ == "__main__":
    main()
