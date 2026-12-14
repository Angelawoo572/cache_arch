"""Can published information anticipate a gap in the *combined* Fast path?"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from warning_extract import OUT, ROOT, write_rows
from warning_metrics import precision_area, priority_order
from warning_probe import SEED, split, threshold
from sklearn.ensemble import HistGradientBoostingClassifier

# First 26 columns are the original commit control. The following columns
# are the Fast feedback and replay features, followed by S10 occupancy.
LOCAL = list(range(11))
LEVEL2 = LOCAL + list(range(26, 36)) + list(range(46, 50))
SEMANTICS = list(range(11, 15))
RELATIONS = list(range(36, 46))
SETS = {
    "random": [],
    "L1": [26],
    "local": LOCAL,
    "L2": LEVEL2,
    "L2_sem": LEVEL2 + SEMANTICS,
    "L2_rel": LEVEL2 + RELATIONS,
    "L3": LEVEL2 + SEMANTICS + RELATIONS,
    "L3_full": LEVEL2 + list(range(11, 26)) + RELATIONS,
}


def sample(win, task, h, cols, training):
    with np.load(ROOT / win / "fast_history.npz") as d:
        state = d["history"]
        valid = d[f"valid{h}"]
        if task == "first":
            # Skip open tails uniformly, including when a gap is observed.
            valid &= state[:, 0] == 0
        ids = np.flatnonzero(valid)
        if training:
            ids = np.sort(np.random.default_rng(SEED).choice(ids, min(len(ids), 40000), replace=False))
        if task == "first":
            steps = d["first_steps"][ids]
            gap = (steps > 0) & (steps <= h)
            lead = d["first_lead"][ids]
            target = d["first_id"][ids]
            weight = d["first_weight"][ids]
        else:
            gap = d[f"gap{h}"][ids]
            lead = d[f"lead{h}"][ids]
            target = ids
            weight = d[f"stall{h}"][ids]
        # Exact future owners and weights are label-side data only.
        with np.load(ROOT / win / "control.npz") as base:
            x = np.column_stack((base["X"][ids], state[ids], d["occ"][ids]))
        return x[:, cols], gap, lead, target, weight


def train(wins, task, h, name):
    if name == "random":
        return lambda x: np.zeros(len(x)), 0.0, 0.1
    if name == "L1":
        # A purely reactive enable signal. It cannot lead the current miss.
        return lambda x: x[:, 0], 0.5, 0.0
    parts = [sample(w, task, h, SETS[name], True) for w in wins]
    x = np.concatenate([r[0] for r in parts])
    y = np.concatenate([r[1] & (r[2] > 0) for r in parts])
    model = HistGradientBoostingClassifier(
        max_iter=32,
        max_leaf_nodes=7,
        learning_rate=0.12,
        early_stopping=False,
        random_state=SEED,
        max_bins=128,
    )
    model.fit(x, y)
    score = lambda z: model.predict_proba(z)[:, 1]
    tau, coin = threshold(score(x), 0.10)
    return score, tau, coin


def credit(selected, target):
    i = np.flatnonzero(selected)
    return i[np.unique(target[i], return_index=True)[1]]


def evaluate(job):
    task, h, name, transfer = job
    with (OUT / "captures.csv").open() as f:
        early, late = split([r["window"] for r in csv.DictReader(f)])
    folds = sorted({w.split("_")[1] for w in late}) if transfer == "kernel" else ["all"]
    result = []
    for fold in folds:
        score, tau, coin = train([w for w in early if w.split("_")[1] != fold], task, h, name)
        for i, w in enumerate(late):
            if fold != "all" and w.split("_")[1] != fold:
                continue
            x, gap, lead, target, weight = sample(w, task, h, SETS[name], False)
            y = gap & (lead > 0)
            p = score(x)
            tie = np.random.default_rng(SEED + i).random(len(y))
            order = priority_order(p, tie)
            ap = precision_area(y, p, order)
            all_gaps = credit(gap, target)
            possible = credit(y & (lead >= 144), target)
            if name == "L1":
                choices = [("react", p > 0.5)]
                if task == "future":
                    # Only fire on a real observation. For the budgeted control
                    # downsample positives within each window, never pad with hits.
                    cap = np.zeros(len(y), bool)
                    cap[order[:round(.10*len(y))]] = True
                    choices.append(("capped", cap & (p > 0.5)))
            else:
                rank = np.zeros(len(y), bool)
                rank[order[: round(0.10 * len(y))]] = True
                fixed = (p > tau) | ((p == tau) & (tie < coin))
                choices = [("rank", rank), ("frozen", fixed)]
            for policy, sel in choices:
                hit = credit(y & sel, target)
                ready = hit[lead[hit] >= 144]
                result.append(
                    {
                        "task": task,
                        "horizon": h,
                        "inputs": name,
                        "features": len(SETS[name]),
                        "transfer": transfer,
                        "policy": policy,
                        "window": w,
                        "queries": len(y),
                        "alerts": int(sel.sum()),
                        "gap_queries": int(gap.sum()),
                        "early_queries": int(y.sum()),
                        "correct_alerts": int((sel & y).sum()),
                        "distinct_gaps": len(all_gaps),
                        "possible": len(possible),
                        "warned": len(hit),
                        "ready": len(ready),
                        "weight": float(weight[all_gaps].sum()),
                        "warned_weight": float(weight[hit].sum()),
                        "ready_weight": float(weight[ready].sum()),
                        "ap": ap,
                    }
                )
    print(job, flush=True)
    return result


def summarize(rows):
    names = ("task", "horizon", "inputs", "features", "transfer", "policy")
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in names), []).append(r)
    for key, group in groups.items():
        total = dict(zip(names, key))
        for k in group[0]:
            if k not in names and k not in ("window", "ap"):
                total[k] = sum(r[k] for r in group)
        total["activation"] = total["alerts"] / total["queries"]
        total["precision"] = total["correct_alerts"] / max(1, total["alerts"])
        total["lead_share"] = total["ready_weight"] / max(1, total["weight"])
        total["mean_ap"] = np.mean([r["ap"] for r in group])
        yield total


def jobs():
    for task in ("first", "future"):
        for h in (8, 32):
            for model in SETS:
                yield task, h, model, "time"
            if task == "first" or h == 32:
                for m in ("L2", "L3", "L2_rel"):
                    yield task, h, m, "kernel"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for group in pool.map(evaluate, jobs()) for r in group]
    write_rows(OUT / "fast_windows.csv", rows)
    write_rows(OUT / "fast_levels.csv", list(summarize(rows)))
