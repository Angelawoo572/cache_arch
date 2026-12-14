"""Refit the two historical single-output trees. Check exact demand counts at seed 811."""

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from indicator_data import OUT as PRIOR
from indicator_data import RAW, read, windows
from indicator_train import PORTABLE, later, metrics, quantize, sampled, tree_data
from neural_data import CFG, WORK, names, write
from neural_issuer import BASE_DELAY, SERVICES, controls, replay, verify_controls
from sklearn.tree import DecisionTreeRegressor


def fit(job):
    label, seed = job
    tree = DecisionTreeRegressor(max_depth=6, min_samples_leaf=CFG["leaf_min"], random_state=seed)
    tree.fit(X, Y[label])
    if seed == CFG["seed"]:
        assert tree_data(tree, PORTABLE) == json.loads((PRIOR / "gates.json").read_text())[label]
    return job, tree


def run(row):
    w = row["window"]
    d = WORK / w
    raw = np.memmap(RAW / w / "x32.bin", dtype="<u2", mode="r").reshape(-1, 32)
    ids = np.fromfile(RAW / w / "sample.bin", "<u4")
    _, y = sampled(w, "32")
    scores = {k: np.empty(len(raw), "u1") for k in TREES}
    for i in range(0, len(raw), 131072):
        chunk = raw[i : i + 131072, PORTABLE].astype("f", order="C")
        for k, m in TREES.items():
            scores[k][i : i + len(chunk)] = quantize(m.predict(chunk))
    ranks = []
    for (label, seed), q in scores.items():
        np.column_stack((q, np.full_like(q, 255))).tofile(d / f"{label}_{seed}.u8")
        r = {"window": w, "gate": label, "seed": seed, "nodes": TREES[label, seed].tree_.node_count}
        for key in ["gap", "fixed", "observed"]:
            r[key + "_ap"], r[key + "_brier"] = metrics(y[key], q[ids])
        ranks.append(r)
    cuts = {
        r["gate"]: int(r["cutoff"])
        for r in read(PRIOR / "compact_cutoffs.csv")
        if r["width"] == "1"
    }
    profiles = []
    for service in SERVICES:
        profiles.extend(controls("matched", BASE_DELAY, service, 1))
        profiles.extend(
            ("original", "matched", k, seed, cuts[k], 0, BASE_DELAY, service, 1)
            for k, seed in TREES
        )
    rows = replay(row, profiles, True)
    verify_controls(rows)
    ref = {
        (r["gate"], r["service"], r["choice"]): r
        for r in read(PRIOR / "same_paired_windows.csv")
        if r["window"] == w and int(r["decision"]) == BASE_DELAY
    }
    for r in rows:
        if r["seed"] != CFG["seed"]:
            continue
        previous = ref[r["gate"], str(r["service"]), r["choice"]]
        for key in previous.keys() & r.keys():
            assert str(r[key]) == previous[key], (w, r["gate"], key)
        assert int(previous["cutoff"]) == r["utility_cutoff"]
    return ranks, [r for r in rows if r["policy"] == "original"]


if __name__ == "__main__":
    blocks = [sampled(w, "32") for w in names()]
    X = np.vstack([x[:, PORTABLE] for x, t in blocks])
    Y = {key: np.concatenate([t[key] for _, t in blocks]) for key in ("gap", "credit")}
    with ProcessPoolExecutor(5, mp_context=mp.get_context("fork")) as pool:
        TREES = dict(pool.map(fit, [(k, s) for k in Y for s in CFG["replicas"]]))
    with ProcessPoolExecutor(8, mp_context=mp.get_context("fork")) as pool:
        results = list(pool.map(run, [w for w in windows() if later(w["window"])]))
    write("reference.csv", [r for ranks, _ in results for r in ranks])
    write("reference_windows.csv", [r for _, rows in results for r in rows])
