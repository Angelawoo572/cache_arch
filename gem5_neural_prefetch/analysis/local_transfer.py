"""Break down A by workload and refit it with one algorithm held out."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from address_data import EARLY, LATER, SEEDS
from bitmap_a_fit import cap, rewards
from brain_results import group, means
from list_trials import RESULT, read
from local_design import BASE, K, evaluate, sample, scores, train
from online_runs import write


def program(w):
    return w.split("_")[1]


def fixed_count(test, mode, weights, budget, degree, reverse=False):
    """Offline rank diagnostic, using a complete window only for sorting."""
    x, _, edges, _, valid = test
    logits = scores(x, mode, weights)
    order = np.argsort(-logits, axis=1, kind="stable")[:, :degree]
    allowed = np.zeros_like(valid)
    np.put_along_axis(allowed, order, True, axis=1)
    choices = np.flatnonzero(allowed & valid)
    assert len(choices) >= budget
    # Reverse the time component of ties, preserving the near-first bin order.
    event = choices // logits.shape[1]
    key = np.lexsort((-event if reverse else event, -logits.ravel()[choices]))
    chosen = choices[key[:budget]]
    mask = np.zeros_like(valid)
    mask.ravel()[chosen] = True
    obs, k, tags, _ = edges.T
    return len(np.unique(tags[mask[obs, k]]))


def stats(arm, settings, test, seed, w, weights, cut, policy_budget):
    label, mode = settings
    # The same number of proposals in every variant, including the holdout.
    degree = int(BASE["degree"])
    budget = int(cap() * len(test[0]))
    counts = np.zeros(K + 3, "i4")
    counts[K // 2] = 1
    return dict(
        training=arm,
        label=label,
        mode=mode,
        window=w,
        seed=seed,
        weights=" ".join(map(str, weights)),
        **evaluate(test, mode, weights, degree, cut),
        fixed_proposals=budget,
        fixed_targets=fixed_count(test, mode, weights, budget, degree),
        count_only_targets=fixed_count(test, "shared", counts, budget, degree),
        fixed_reverse=fixed_count(test, mode, weights, budget, degree, True),
        count_only_reverse=fixed_count(test, "shared", counts, budget, degree, True),
        policy_proposals=policy_budget,
        policy_targets=fixed_count(test, mode, weights, policy_budget, degree),
        policy_reverse=fixed_count(test, mode, weights, policy_budget, degree, True),
        policy_count_only=fixed_count(test, "shared", counts, policy_budget, degree),
        policy_count_reverse=fixed_count(test, "shared", counts, policy_budget, degree, True),
    )


def holdout(task):
    seed, omit = task
    windows = [w for w in LATER if program(w) == omit]
    include = [w for w in EARLY if program(w) != omit]
    dev = sample(1, seed, "residual", include)
    test = {w: sample(2, seed, "residual", [w]) for w in windows}
    out = []
    # Second diagnostic preserves the allocation across windows made by
    # the locked model. The calibration set alone chose that model.
    selected = json.loads((RESULT / "local_choice.json").read_text())
    reports = read(RESULT / "local_by_seed.csv")
    (early,) = [
        r
        for r in reports
        if r["setting"] == "calibrated"
        and int(r["seed"]) == seed
        and all(r[k] == str(v) for k, v in selected.items())
    ]
    budget = {
        w: evaluate(
            test[w],
            early["mode"],
            np.fromstring(early["weights"], sep=" ", dtype="i4"),
            int(early["degree"]),
            int(early["cut"]),
        )["proposals"]
        for w in windows
    }
    for r in reports:
        if r["setting"] != "matched" or int(r["seed"]) != seed:
            continue
        label, mode = r["label"], r["mode"]
        x, y, *_ = sample(0, seed, label, include)
        weights = next(
            v for t, v in train(x, rewards(y, BASE["label"]), mode, seed) if t == int(BASE["epoch"])
        )
        result = evaluate(dev, mode, weights, int(BASE["degree"]))
        full = np.fromstring(r["weights"], sep=" ", dtype="i4")
        for w in windows:
            for arm, coef, cut in (("full", full, int(r["cut"])), ("omit", weights, result["cut"])):
                out.append(stats(arm, (label, mode), test[w], seed, w, coef, cut, budget[w]))
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=4)
    opt = cli.parse_args()
    jobs = [(s, p) for p in sorted({program(w) for w in LATER}) for s in SEEDS]
    with ProcessPoolExecutor(opt.jobs) as pool:
        detail = [item for batch in pool.map(holdout, jobs) for item in batch]
    metrics = list(detail[0])[7:]
    control = {
        (r["seed"], r["label"], r["mode"]): r
        for r in read(RESULT / "local_by_seed.csv")
        if r["setting"] == "matched"
    }
    keys = ["training", "label", "mode"]
    for (arm, label, mode, seed), items in group(detail, *keys, "seed").items():
        assert len(items) == len(LATER)
        for scope in ("all", "no_pr", "no_bfs"):
            subset = [r for r in items if scope != "no_" + program(r["window"])]
            values = {k: sum(r[k] for r in subset) for k in metrics}
            if scope == "all" and arm == "full":
                row = control[str(seed), label, mode]
                assert all(int(row[k]) == v for k, v in values.items() if k in row)
            detail.append(
                dict(training=arm, label=label, mode=mode, window=scope, seed=seed, **values)
            )
    write(RESULT / "local_windows_by_seed.csv", detail)
    write(RESULT / "local_windows.csv", list(means(detail, keys + ["window"], metrics)))


if __name__ == "__main__":
    main()
