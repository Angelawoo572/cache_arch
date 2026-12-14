"""Offline probes for advance warnings. Never use a test-set rank as a live gate."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import chain

import numpy as np
from warning_extract import FEATURES, GROUPS, HORIZONS, OUT, ROOT, write_rows
from warning_metrics import count, event, known, precision_area, priority_order, sum_stats
from sklearn.ensemble import HistGradientBoostingClassifier

PRIMARY = 8
BUDGETS = (0.01, 0.05, 0.10, 0.20, 0.50, 1.0)
SEED = 410
NAMES = list(GROUPS)
SETS = {f"E{i}": NAMES[: i + 1] for i in range(len(NAMES))}
SETS.update({"drop_" + g: [k for k in NAMES if k != g] for g in NAMES})
SETS["joint"] = NAMES


def split(ledger):
    train, test = [], []
    for w in ledger:
        _name, offset = w.split("__o")
        (train if int(offset) == 0 else test).append(w)
    if {w.split("__")[0] for w in train} != {w.split("__")[0] for w in test}:
        raise ValueError("expected paired windows")
    return sorted(train), sorted(test)


def features(name):
    chosen = SETS.get(name, NAMES)
    return [FEATURES.index(k) for g in chosen for k in GROUPS[g]]


def load(win, h, training=False):
    with np.load(ROOT / win / "native.npz") as data:
        mask = known(data, h)
        ids = np.flatnonzero(mask)
        if training:
            # Draw uniformly within each input. A seed fixes the sample across
            # feature comparisons. All later test windows remain intact.
            rng = np.random.default_rng(SEED)
            ids = np.sort(rng.choice(ids, min(40000, len(ids)), replace=False))
        return {k: data[k][ids] for k in data.files}


def outcome(data, h, objective):
    y = event(data, h) & (data["lead"] > 0)
    return y & data["gap"] if objective == "joint" else y


def fit(train, name, h, leaves):
    cols = features(name)
    x = np.concatenate([d["X"][:, cols] for d in train])
    y = np.concatenate([outcome(d, h, name) for d in train])
    if name == "random":
        return lambda z: np.zeros(len(z))
    if name == "confidence":
        return lambda z: -z[:, FEATURES.index("confidence")]
    if len(np.unique(y)) < 2:
        return lambda z: np.full(len(z), y.mean())
    model = HistGradientBoostingClassifier(
        max_iter=32,
        max_leaf_nodes=leaves,
        learning_rate=0.12,
        early_stopping=False,
        random_state=SEED,
        max_bins=128,
    )
    model.fit(x, y)
    return lambda z: model.predict_proba(z[:, cols])[:, 1]


def threshold(scores, rate):
    cutoff = np.quantile(scores, 1.0 - rate, method="higher")
    ties = (len(scores) * rate - (scores > cutoff).sum()) / (scores == cutoff).sum()
    return cutoff, float(np.clip(ties, 0, 1))


def evaluate(task):
    name, h, leaves, transfer = task
    with (OUT / "native.csv").open() as f:
        ledger = {r["window"]: r for r in csv.DictReader(f)}
    early, late = split(ledger)
    train = {w: load(w, h, True) for w in early}
    per_window, groups, leads, gates, timelines = [], {}, {}, [], []
    tag = {"model": name, "horizon": h, "leaves": leaves, "transfer": transfer}
    folds = sorted({w.split("_")[1] for w in late}) if transfer == "kernel" else ["all"]
    for fold in folds:
        sets = [d for w, d in train.items() if w.split("_")[1] != fold]
        scorer = fit(sets, name, h, leaves)
        # A frozen cutpoint from fit windows, not the held-out score CDF.
        cutoff, coin = threshold(np.concatenate([scorer(d["X"]) for d in sets]), 0.10)
        gates.append(
            dict(
                **tag,
                fold=fold,
                threshold=float(cutoff),
                tie_probability=coin,
                examples=sum(len(d["X"]) for d in sets),
                train_positive=sum(int(outcome(d, h, name).sum()) for d in sets),
            )
        )
        for index, win in enumerate(late):
            if fold != "all" and win.split("_")[1] != fold:
                continue
            data = load(win, h)
            period = json.loads((ROOT / win / "m5out/run_info.json").read_text())["clock_period_ticks"]
            meta = ledger[win]
            score = scorer(data["X"])
            tie = np.random.default_rng(SEED + index).random(len(score))
            truth = outcome(data, h, "E7")
            order = priority_order(score, tie)
            ap = precision_area(truth, score, order)
            joint_ap = precision_area(truth & data["gap"], score, order)
            choices = [("frozen", 0.1, (score > cutoff) | ((score == cutoff) & (tie < coin)))]
            sweep = (
                BUDGETS if name in ("E7", "E3", "joint", "random") and transfer == "time" else (0.10,)
            )
            for budget in sweep:
                mask = np.zeros(len(order), bool)
                mask[order[: round(budget * len(order))]] = True
                choices.append(("rank", budget, mask))
            for policy, budget, selected in choices:
                stats, gaps = count(data, h, selected, period)
                stats.update(
                    loads=int(meta["loads"]),
                    breaks=int(meta["native_breaks"]),
                    fast_stall=float(meta["fast_stall"]),
                    fast_gaps=int(meta["fast_gaps"]),
                    ap_sum=ap,
                    joint_ap_sum=joint_ap,
                )
                group = (policy, budget)
                groups.setdefault(group, []).append(stats)
                leads.setdefault(group, []).append(data["lead"][gaps])
                if budget == 0.1:
                    per_window.append(
                        dict(**tag, window=win, policy=policy, budget=budget, **sum_stats([stats]))
                    )
                if (
                    policy == "frozen"
                    and name == "E7"
                    and transfer == "time"
                    and h == PRIMARY
                    and leaves == 7
                    and len(gaps)
                ):
                    # Keep one deterministic example per window, close to the
                    # window's median positive lead. Never use it as training data.
                    times = data["lead"][gaps]
                    i = gaps[np.argmin(abs(times - np.median(times)))]
                    timelines.append(
                        {
                            "window": win,
                            "target": int(data["target_id"][i]),
                            "tick": int(data["tick"][i]),
                            "issue": int(data["issue"][i]),
                            "period": period,
                            "lead": times[np.argmin(abs(times - np.median(times)))],
                            "steps": data["steps"][i],
                            "probability": score[i],
                            "historical_run": data["X"][i, FEATURES.index("run")],
                            "confidence": data["X"][i, FEATURES.index("confidence")],
                            "stall": data["stall"][i],
                            "service": data["service"][i],
                        }
                    )
    totals = []
    for (policy, budget), records in groups.items():
        times = np.concatenate(leads[(policy, budget)])
        qs = np.percentile(times, [10, 50, 90]) if len(times) else (0, 0, 0)
        totals.append(
            dict(
                **tag,
                policy=policy,
                budget=budget,
                **sum_stats(records),
                p10=qs[0],
                p50=qs[1],
                p90=qs[2],
            )
        )
    print("scored", tag, flush=True)
    return totals, per_window, gates, timelines


def experiments():
    for h in HORIZONS:
        names = ["random", "confidence", "E0", "E3", "E7", "joint"]
        if h == PRIMARY:
            names += [k for k in SETS if k not in names]
        for k in names:
            yield k, h, 7, "time"
    for k in ["E3", "E7"]:
        for leaves in (3, 15):
            yield k, PRIMARY, leaves, "time"
        yield k, PRIMARY, 7, "kernel"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        outputs = list(pool.map(evaluate, experiments()))
    for filename, result in zip(("probes", "by_window", "thresholds", "examples"), zip(*outputs)):
        rows = list(chain.from_iterable(result))
        if rows:
            write_rows(OUT / (filename + ".csv"), rows)
