"""Forecast the first future Fast gap's time and service, conditional on a gap.

Scores concern the first issue at the visible consumer PC. Address feasibility
is a separate outcome. Extracted delay/label files never enter the predictors.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from indicator_data import M11, RAW, arrays, save, windows
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import average_precision_score

SEED = 811
CLOCK = [15, 16, 17, 18, 19, 20, 21, 22, 31]
FEATURES = {
    "clock": [0, *CLOCK],
    "without_clock": [j for j in range(32) if j not in CLOCK],
    "without_pc": [j for j in range(32) if j not in (1, 2)],
    "all": list(range(32)),
}


def kernel(win):
    return win.split("_")[1]


def folds(wins):
    early = [w for w in wins if w.endswith("__o0")]
    later = [w for w in wins if w not in early]
    yield "time", early, later
    for k in sorted({kernel(w) for w in later}):
        yield "kernel", [w for w in early if kernel(w) != k], [w for w in later if kernel(w) == k]


def eligible(a, end, period, horizon):
    return (a["tick"] <= end - period * horizon) & (a["stream"] != 0)


def load_sample(row, count, design):
    win = row["window"]
    a = arrays(win)
    valid = np.flatnonzero(
        eligible(a, int(row["finish_tick"]), int(row["period"]), design["horizon"])
    )
    rng = np.random.default_rng(SEED)
    ids = np.sort(rng.choice(valid, min(count, len(valid)), replace=False))
    d = RAW / win
    x = np.memmap(d / "x32.bin", mode="r", dtype="<u2").reshape(len(a), 32)[ids]
    assert np.array_equal(x[:, 0], a["tap"][ids])
    y = np.memmap(d / "risk.bin", mode="r", dtype="<u4").reshape(len(a), 2)[ids].astype(np.int64)
    actionable = np.memmap(d / "labels.bin", mode="r", dtype="<u4").reshape(len(a), 8)[ids, 2] > 0
    assert np.all((y[:, 0] > 0) == (y[:, 1] > 0))
    return x, y, actionable


def overhead(taps, cfg):
    # M11 lookup, decision, address, translation, handoff. No service yet.
    return 2 + cfg["decision"] + np.choose(taps, [1, 2, 12]) + cfg["translation"] + 1


def timing_score(y, tap, cfg):
    return y[:, 0] - y[:, 1] - overhead(tap, cfg)


def baseline(train_tap, train_y, test_x, latest=False):
    medians = np.array([np.median(train_y[train_tap == t], axis=0) for t in range(3)])
    pred = medians[test_x[:, 0]]
    if latest:
        pred[:, 1] = np.where(test_x[:, 22] > 0, test_x[:, 22], pred[:, 1])
    return pred


@dataclass
class Result:
    window: str
    split: str
    model: str
    tap: np.ndarray
    truth: np.ndarray
    pred: np.ndarray
    actionable: np.ndarray
    direct: np.ndarray


def fit_fold(job):
    split, tr, te, cfg = job
    x, y, _ = (np.concatenate(part) for part in zip(*tr))
    valid = y[:, 0] > 0
    x, y = x[valid], y[valid]
    y_slack = timing_score(y, x[:, 0], cfg)
    z = np.concatenate([q[0] for q in te.values()])
    cfg_model = {
        "max_iter": 24,
        "max_leaf_nodes": 7,
        "learning_rate": 0.12,
        "max_bins": 128,
        "early_stopping": False,
        "random_state": SEED,
    }
    direct = HistGradientBoostingClassifier(**cfg_model).fit(x, y_slack >= 0).predict_proba(z)[:, 1]
    preds = {"tap_median": baseline(x[:, 0], y, z), "tap_latest": baseline(x[:, 0], y, z, True)}
    for name, cols in FEATURES.items():
        if split == "kernel" and name not in ("all", "clock"):
            continue
        pred = []
        for target in y.T:
            reg = HistGradientBoostingRegressor(loss="absolute_error", **cfg_model)
            reg.fit(x[:, cols], target)
            pred.append(reg.predict(z[:, cols]))
        preds[name] = np.column_stack(pred)
    preds["fixed_service"] = preds["all"].copy()
    preds["fixed_service"][:, 1] = cfg["service"]
    rows = []
    i = 0
    for w, (xt, yt, act) in te.items():
        j = i + len(yt)
        for name, a in preds.items():
            rows.append(Result(w, split, name, xt[:, 0], yt, a[i:j], act, direct[i:j]))
        i = j
    print(split, len(y), list(te), flush=True)
    return rows


def ap(positive, score):
    return float(average_precision_score(positive, score)) if np.any(positive) else 0.0


def report(group, tap, cfg):
    r = group[0]
    fields = ("tap", "truth", "pred", "actionable", "direct")
    data = [np.concatenate([getattr(g, k) for g in group]) for k in fields]
    sel = data[0] == tap if tap < 3 else np.ones(len(data[0]), bool)
    q = int(sel.sum())
    idx = sel & (data[1][:, 0] > 0)
    if not idx.any():
        return None
    taps, y, p, actionable, score = [a[idx] for a in data]
    slack = timing_score(y, taps, cfg)
    estimated = timing_score(p, taps, cfg)
    valid = slack >= 0
    out = {
        "window": r.window if len(group) == 1 else "pooled",
        "split": r.split,
        "model": r.model,
        "tap": ("C", "P", "F", "all")[tap],
        "queries": q,
        "gaps": len(y),
        "feasible": int(valid.sum()),
        "borderline": int((np.abs(slack) <= 1).sum()),
        "feasible_no_action": int((valid & ~actionable).sum()),
        "infeasible_with_action": int((~valid & actionable).sum()),
        "fraction_feasible": float(valid.mean()),
        "slack_ap": ap(valid, estimated),
        "direct_ap": ap(valid, score),
        "predicted_feasible": int((estimated >= 0).sum()),
        "correct_feasible": int((valid & (estimated >= 0)).sum()),
    }
    for label, a, b in (
        ("lead", y[:, 0], p[:, 0]),
        ("service", y[:, 1], p[:, 1]),
        ("slack", slack, estimated),
    ):
        error = np.abs(a - b)
        out[label + "_median"] = float(np.median(a))
        out[label + "_mae"] = float(error.mean())
        out[label + "_p90_error"] = float(np.quantile(error, 0.9))
    return out


def main(args):
    design = json.loads((M11 / "design.json").read_text())
    cfg = design["reference"]
    sample = {r["window"]: load_sample(r, args.queries, design) for r in windows()}
    jobs = [
        (split, [sample[w] for w in tr], {w: sample[w] for w in te}, cfg)
        for split, tr, te in folds(sample)
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for block in pool.map(fit_fold, jobs) for r in block]
    detail = []
    summary = []
    for split, name in sorted({(r.split, r.model) for r in rows}):
        group = [r for r in rows if (r.split, r.model) == (split, name)]
        for tap in range(4):
            summary.append(report(group, tap, cfg))
            for item in group:
                result = report([item], tap, cfg)
                if result:
                    detail.append(result)
    save("timing.csv", summary)
    save("timing_windows.csv", detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--queries", type=int, default=60000)
    main(parser.parse_args())
