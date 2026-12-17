"""Separate the number of heads from a change in optimizer, task or workload mix."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from brain_results import means
from dual_data import LATER, LEADS, OUT, RAW, SEEDS
from dual_fit import FAMILY, check, evaluate, fit, policy, samples
from dual_model import export, score
from route_trials import write


def trial(item):
    # The already chosen simple scorer fixes every other training choice.
    seed, h = item
    spec = json.loads((OUT / "policy.json").read_text())["shared"]
    spec.update(heads=h, family=FAMILY[h])
    ((_, image),) = fit(spec, seed)
    path = RAW / f"same_{h}_{seed}.txt"
    export(path, image)
    data = samples(2)
    y = check(data, path)
    assert np.array_equal(y, score(data["x"], data["mask"], image))
    result = []
    for i, w in [(-1, "all"), *enumerate(LATER)]:
        mask = data["mask"][:, 1].copy()
        if i >= 0:
            mask &= data["window"] == i
        if not mask.any():
            continue
        pair = {k: v[mask] for k, v in data.items()}
        logits = y[mask]
        # Pair-only ranking under its native delay, equal delay, and
        # first-query readout with all numerical computation retained.
        # Rerun each lane alone with the SAME trained weights, but retain
        # the pair delay and aggregation. This removes only the interaction
        # between rows inside attention. Zero heads must be identical.
        solo = np.empty_like(logits)
        only = pair["mask"].copy()
        only[:, 1] = False
        for j in range(2):
            solo[:, j] = score(pair["x"][:, [j, 1 - j]], only, image)[:, 0]
        if not h:
            assert np.array_equal(solo, logits)
        baseline, _ = policy(pair, logits, spec)
        for kind in ("native", "equal", "first", "split", "independent"):
            p = logits
            rule = spec.copy()
            if kind == "independent":
                p = solo
            if kind == "equal":
                rule.update(heads=len(FAMILY) - 1)
            if kind == "first":
                p = logits.copy()
                p[:, 1] = p[:, 0]
            if kind == "split":
                rule.update(mode="split")
            a, _ = policy(pair, p, rule)
            choices = np.bincount(a[:, 0], minlength=len(LEADS))
            result.append(
                dict(
                    seed=seed,
                    heads=h,
                    kind=kind,
                    scope=w,
                    position_changes=int((a != baseline).any(axis=1).sum()),
                    **evaluate(pair, p, rule),
                    **{f"d{d}": int(n) for d, n in zip(LEADS, choices, strict=True)},
                )
            )
    print(seed, h, flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [
            r
            for part in pool.map(trial, [(s, h) for s in SEEDS for h in range(len(FAMILY))])
            for r in part
        ]
    write(OUT / "matched_by_seed.csv", rows)
    write(OUT / "matched.csv", list(means(rows, ["heads", "kind", "scope"], list(rows[0])[4:])))


if __name__ == "__main__":
    main()
