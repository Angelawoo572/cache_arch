"""Which local queries need a learned reader of recent producer offers?"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np
from address_data import EARLY, LATER, SEEDS
from brain_c_train import pr
from brain_results import means
from route_fit import EPOCHS, INPUTS, LEARNING, metrics
from route_joint import HEADS, Model, cost, predict, train
from route_joint_data import BANK, RESULT
from route_trials import freeze, load, read, write


def sample(split):
    parts = []
    for i, w in enumerate(LATER if split == 2 else EARLY):
        path = BANK / f"{i}_{split}.npz"
        if path.exists():
            with np.load(path) as f:
                a = f["examples"]
                parts.append(
                    (
                        a["x"][:, INPUTS["local"]["no_time"]],
                        f["hist"],
                        f["valid"],
                        a["target"],
                        np.full(len(a), i),
                    )
                )
    return tuple(map(np.concatenate, zip(*parts, strict=True)))


def image(model):
    return json.dumps(asdict(model), default=lambda x: x.tolist(), separators=(",", ":")) + "\n"


def restore(path):
    m = json.loads(path.read_text())

    def unpack(group):
        return tuple(np.array(x, "i4") if isinstance(x, list) else int(x) for x in group)

    return Model(m["kind"], unpack(m["readout"]), tuple(map(unpack, m["readers"])))


def fit(job):
    kind, s = job
    a = sample(0)
    dev = sample(1)
    results = []
    for lr in LEARNING:
        for ep, m in train(*a[:4], s, kind, lr, EPOCHS):
            pred = predict(m, *dev[:3])
            fit = metrics({"target": dev[3]}, pred)
            results.append(dict(kind=kind, seed=s, lr=lr, epochs=ep, **cost(m), **fit))
            path = BANK / f"{kind}_{s}_{lr}_{ep}.json"
            path.write_text(image(m))
            assert np.array_equal(pred, predict(restore(path), *dev[:3]))
    print(kind, s, flush=True)
    return results


def calibrate(jobs):
    targets = [(kind, s) for kind in HEADS for s in SEEDS]
    with ProcessPoolExecutor(jobs) as pool:
        rows = [r for part in pool.map(fit, targets) for r in part]
    write(RESULT / "screen.csv", rows)
    ranking = list(
        means(rows, ["kind", "lr", "epochs"], ["middle_gain", "ap", "middle_admit", "middle_reach"])
    )
    ranking.sort(key=lambda r: (-r["middle_gain"], -r["ap"], r["epochs"], r["lr"]))
    write(RESULT / "ranking.csv", ranking)
    export = RESULT / "models"
    export.mkdir(exist_ok=True)
    out = []
    for kind in HEADS:
        best = next(x for x in ranking if x["kind"] == kind)
        for seed in SEEDS:
            r = next(
                r
                for r in rows
                if r["seed"] == seed and all(r[k] == best[k] for k in ("kind", "lr", "epochs"))
            )
            out.append(r)
            path = BANK / f"{kind}_{seed}_{r['lr']}_{r['epochs']}.json"
            (export / f"{kind}_{seed}.json").write_text(path.read_text())
    write(RESULT / "selected.csv", out)
    freeze(RESULT / "choice.json", {r["kind"]: [r["lr"], r["epochs"]] for r in out})


def evaluate():
    x, h, v, y, window = sample(2)
    reports = []
    gates = load("policy.json")["arms"]["pooled_root"]
    records = read(RESULT / "selected.csv")
    for seed in SEEDS:
        control = None
        for kind in HEADS:
            model = restore(RESULT / "models" / f"{kind}_{seed}.json")
            s = predict(model, x, h, v)
            choice = next(r for r in records if r["kind"] == kind and int(r["seed"]) == seed)
            grant = s >= int(choice[gates["local"] + "_cut"])
            if kind == "local":
                control = grant
            empty = predict(model, x, h, np.zeros_like(v))
            pooled = (
                predict(model, x, h, v)
                if not model.readers
                else predict(
                    Model(
                        kind,
                        model.readout,
                        tuple((q * 0, k, rq, rk, shift) for q, k, rq, rk, shift in model.readers),
                    ),
                    x,
                    h,
                    v,
                )
            )
            assert np.array_equal(s[v.sum(1) <= 1], pooled[v.sum(1) <= 1])
            loc = np.zeros(len(s), bool)
            for i, w in enumerate(LATER):
                ix = np.flatnonzero(window == i)
                order = np.argsort(-s[ix], kind="stable")
                loc[ix[order[: control[ix].sum()]]] = True
            masks = {
                "all": window >= 0,
                "no_pr": ~np.isin(window, [i for i, w in enumerate(LATER) if "_pr_" in w]),
                "no_tokens": ~v.any(1),
                "one_token": v.sum(1) == 1,
                "multiple_tokens": v.sum(1) > 1,
                **{w: window == i for i, w in enumerate(LATER)},
            }
            for name, mask in masks.items():
                pos = mask & (y > 0)
                cut = int(choice[gates["local"] + "_cut"])

                def reach(take):
                    return len(np.unique(y[pos & take]))

                reports.append(
                    dict(
                        kind=kind,
                        seed=seed,
                        scope=name,
                        samples=int(mask.sum()),
                        positive=int(pos.sum()),
                        targets=reach(mask),
                        ap=float(pr(y[mask] > 0, s[mask])) if pos.any() else "",
                        admitted=int(grant[mask].sum()),
                        reached=reach(grant),
                        equal_count=reach(loc),
                        without_history=reach(empty >= cut),
                        uniform=reach(pooled >= cut),
                        uniform_admit=int((pooled[mask] >= cut).sum()),
                        **cost(model),
                    )
                )
    write(RESULT / "later_by_seed.csv", reports)
    write(RESULT / "summary.csv", list(means(reports, ["kind", "scope"], list(reports[0])[3:])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["fit", "evaluate"])
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if args.phase == "fit":
        calibrate(args.jobs)
    else:
        evaluate()


if __name__ == "__main__":
    main()
