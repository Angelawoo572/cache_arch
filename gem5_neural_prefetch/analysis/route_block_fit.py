"""Can current features choose a producer lead with less exposed retirement wait?"""

import argparse
import hashlib
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from statistics import geometric_mean

import numpy as np
from brain_results import means
from route_block_data import ACTIONS, EARLY, LENGTHS, REF, RESULT, ROOT, SEEDS
from route_field_data import features
from route_field_model import HEADS, cost, parse, predict, serialize, train
from route_fit import EPOCHS, INPUTS, LEARNING
from route_position_export import CHECK, RECORD
from route_trials import freeze, write


@lru_cache(maxsize=2)
def dataset(part):
    sample = []
    for i, _ in enumerate(EARLY):
        with np.load(ROOT / f"{i}_{part}.npz") as f:
            sample.append((f["x"], f["wait"], np.full(len(f["x"]), i, "i4")))
    data, wt, wi = map(np.concatenate, zip(*sample, strict=True))
    x, k = features(data, ACTIONS)
    return data, x, k, wt, wi


def reward(wait, windows, label):
    # Every window carries the same total mass. Avoid training mainly on
    # frequent producer offers from one application.
    v = wait.mean(1, keepdims=True) - wait
    adv = np.maximum(v, 0)
    if label == "best":
        adv *= wait == wait.min(1, keepdims=True)
    for w in np.unique(windows):
        ix = windows == w
        total = adv[ix].sum()
        if total > 0:
            adv[ix] /= total
    return adv


def score(wait, wi, pick):
    # Evaluate all training targets on the same shortest label interval.
    ref = int(np.flatnonzero(ACTIONS == REF)[0])
    chosen = wait[np.arange(len(wait)), pick]
    rows = []
    for w in np.unique(wi):
        mask = wi == w
        base = wait[mask, ref].sum()
        assert base > 0
        y = chosen[mask].sum()
        rows.append(
            dict(
                window=EARLY[w],
                samples=int(mask.sum()),
                baseline=base,
                chosen=y,
                ratio=y / base,
                mean_lead=ACTIONS[pick[mask]].mean(),
                **{f"d{d}": int((pick[mask] == j).sum()) for j, d in enumerate(ACTIONS)},
            )
        )
    return {
        "ratio": geometric_mean(r["ratio"] for r in rows),
        "worst": max(r["ratio"] for r in rows),
        "wins": sum(r["ratio"] < 1 for r in rows),
        "mean_lead": ACTIONS[pick].mean(),
    }, rows


def screen(task):
    kind, seed = task
    _, x, k, wt, wi = dataset(0)
    _, a, b, w, v = dataset(1)
    out = []
    for j, label, lr in product(range(len(LENGTHS)), ("best", "advantage"), LEARNING):
        target = reward(wt[:, j], wi, label)
        for epoch, net in train(x, k, target, seed, kind, lr, EPOCHS):
            text = serialize(net)
            pick = predict(parse(text), a, b).argmax(1)
            result, _ = score(w[:, 0], v, pick)
            file = f"{kind}_{seed}_{j}_{label}_{lr}_{epoch}.txt"
            (ROOT / file).write_text(text + "\n")
            out.append(
                dict(
                    kind=kind,
                    seed=seed,
                    length=LENGTHS[j],
                    label=label,
                    lr=lr,
                    epoch=epoch,
                    file=file,
                    **cost(net, k=len(ACTIONS)),
                    **result,
                )
            )
    print(kind, seed, len(out), flush=True)
    return out


def verify(rows):
    data, a, b, w, v = dataset(1)
    records = np.empty(len(data), RECORD)
    for field in records.dtype.names:
        records[field] = data[field]
    body = records.tobytes()
    checks = []
    by_window = []
    sensitivity = []
    for r in rows:
        seed = r["seed"]
        payload = (ROOT / r["file"]).read_text()
        net = parse(payload)
        prefix = ["positions1", len(ACTIONS), REF, *ACTIONS, r["macs"], r["ii"], r["latency"]]
        path = RESULT / f"{seed}.txt"
        path.write_text(" ".join(map(str, prefix)) + "\n" + payload)
        actual = np.frombuffer(subprocess.check_output([CHECK, path], input=body), dtype="u1")
        pick = predict(net, a, b).argmax(1)
        np.testing.assert_array_equal(actual, ACTIONS[pick])
        _, detail = score(w[:, 0], v, pick)
        by_window.extend(dict(seed=seed, **d) for d in detail)
        checks.append(
            {
                "seed": seed,
                "rows": len(a),
                "macs": r["macs"],
                "ii": r["ii"],
                "latency": r["latency"],
                "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "mismatches": 0,
            }
        )
        # Perturb a whole input group, including its derived timing feature.
        for tag, idx in INPUTS["child"].items():
            copied = data.copy()
            missing = list(set(range(16)) - set(idx))
            copied["x"][:, missing] = 0
            take = predict(net, *features(copied, ACTIONS)).argmax(1)
            result, _ = score(w[:, 0], v, take)
            sensitivity.append(
                dict(seed=seed, kept=tag, changed=int((take != pick).sum()), **result)
            )
    write(RESULT / "check.csv", checks)
    write(RESULT / "windows.csv", by_window)
    write(RESULT / "sensitivity.csv", sensitivity)


def main(jobs):
    with ProcessPoolExecutor(jobs) as pool:
        rows = [r for a in pool.map(screen, product(HEADS, SEEDS)) for r in a]
    write(RESULT / "screen.csv", rows)
    keys = ["kind", "length", "label", "lr", "epoch"]
    ranks = list(means(rows, keys, ["ratio", "worst", "wins", "mean_lead", "macs", "latency"]))
    ranks.sort(key=lambda r: (r["ratio"], r["worst"], r["latency"], r["epoch"]))
    write(RESULT / "ranking.csv", ranks)
    picked = {k: ranks[0][k] for k in keys}
    selected = [r for r in rows if all(r[k] == x for k, x in picked.items())]
    assert len(selected) == len(SEEDS)
    _, _, _, w, v = dataset(1)
    fixed = []
    for j, d in enumerate(ACTIONS):
        res, win = score(w[:, 0], v, np.full(len(w), j))
        fixed.append(dict(lead=int(d), **res))
    fixed.sort(key=lambda x: x["ratio"])
    write(RESULT / "fixed.csv", fixed)
    verify(selected)
    freeze(
        RESULT / "choice.json",
        {
            "model": picked,
            "fixed": fixed[0]["lead"],
            "actions": ACTIONS.tolist(),
            "beats_fixed": bool(ranks[0]["ratio"] < fixed[0]["ratio"]),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=2)
    main(cli.parse_args().jobs)
