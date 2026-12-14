"""Exploratory refusal to propose an address. The original gate always owns its slot.

Training asks if any address in the saved vocabulary can win the observed-service
race. Refusing a line never frees a slot and never enters the recent-address FIFO.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from address_data import (
    CFG,
    EARLY,
    FROZEN,
    LATER,
    OUT,
    SEEDS,
    WINDOWS,
    boundary,
    labels,
    write,
)
from address_experiment import load
from address_history import NAMES, read_history
from address_infer import score_tree
from address_model import save
from address_replay import Window
from address_runtime import build, choose
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier

CONFIG = {}
DEPTHS = (2, 4, 6)


def train_data(w):
    r, e, _, a = labels(w)
    meta, x, _ = read_history(w)
    positions = np.flatnonzero(
        meta["tick"] + WINDOWS[w]["period"] * FROZEN["horizon"] < boundary(w)
    )
    rng = np.random.default_rng(CFG["seed"] + EARLY.index(w))
    ids = np.sort(
        rng.choice(positions, min(CFG["screen_per_window"], len(positions)), replace=False)
    )
    y = np.zeros(len(r), "u1")
    z = ((e["flags"] & 1) != 0) & np.isin(e["delta"], CONFIG["delta"])
    y[a[z]] = 1
    return x[ids][:, CONFIG["cols"]], y[ids]


def tree(x, y, depth):
    clf = DecisionTreeClassifier(
        max_depth=depth, min_samples_leaf=CFG["leaf_min"], random_state=CFG["seed"]
    )
    clf.fit(x, y)
    t = clf.tree_
    nodes = []
    for i in range(t.node_count):
        v = t.value[i][0]
        nodes.append(
            [
                int(t.feature[i]),
                int(np.floor(t.threshold[i])),
                int(t.children_left[i]),
                int(t.children_right[i]),
                int(np.rint(255 * v[1] / v.sum())),
            ]
        )
    assert np.array_equal(score_tree(x, nodes), np.rint(clf.predict_proba(x)[:, 1] * 255))
    return nodes


def evaluate(w):
    t = Window(w)
    data = []
    audit = []
    x = t.x[:, CONFIG["cols"]]
    rule = CONFIG["policy"]
    info = CONFIG["cost"]
    valid = t.ready(info["ii"], info["latency"] + rule["extra"])
    label = np.zeros(t.count, "u1")
    s = t.outcomes[0]
    label[s.a[np.isin(s.delta, CONFIG["delta"])]] = 1
    controls = [
        (
            "frequency",
            0,
            np.broadcast_to(np.asarray(CONFIG["delta"], "i1"), (t.count, len(CONFIG["delta"]))),
        )
    ]
    for seed in SEEDS:
        q = t.predict(load(CONFIG["key"], seed), k=rule["k"])
        controls.append(("neural", seed, q))
    trees = CONFIG["trees"]
    for depth, nodes in trees.items():
        v = score_tree(x, nodes)
        dev = w in EARLY
        thresholds = CONFIG["cuts"][depth] if dev else [CONFIG["cut"]]
        audit.append(
            {
                "window": w,
                "depth": depth,
                "rows": t.keep.sum(),
                "positive": label[t.keep].sum(),
                "ap": average_precision_score(label[t.keep], v[t.keep]),
            }
        )
        for cut in thresholds:
            ready = (v >= cut) & valid
            for name, seed, q in controls:
                pred = choose(t.line, q[:, : rule["k"]], ready, rule["depth"])
                sent = (pred != 0) & t.keep
                for outcome in t.outcomes:
                    match = pred[outcome.a] == outcome.delta
                    data.append(
                        dict(
                            window=w,
                            depth=depth,
                            cut=cut,
                            name=name,
                            seed=seed,
                            events=t.keep.sum(),
                            proposals=sent.sum(),
                            **outcome.measure(match, True),
                        )
                    )
    print(w, len(data), flush=True)
    return data, audit


def combine(results, phase):
    rows = [r for batch, extra in results for r in batch]
    write("confidence_" + phase, rows)
    write("confidence_" + phase + "_ap", [r for batch, extra in results for r in extra])
    return rows


def main(jobs):
    build()
    setup = json.loads((OUT / "predictor.json").read_text())
    key = json.loads((OUT / "chosen.json").read_text())["network"]
    CONFIG.update(
        key=key,
        cols=[NAMES.index(k) for k in setup["model"]["names"]],
        delta=setup["model"]["delta"],
        cost=setup["cost"],
        policy=setup["decision"]["neural"],
    )
    assert CONFIG["cost"]["latency"] + CONFIG["policy"]["extra"] <= FROZEN["gate"]["decision"]
    with ProcessPoolExecutor(jobs) as pool:
        x, y = map(np.concatenate, zip(*pool.map(train_data, EARLY)))
    CONFIG["trees"] = {d: tree(x, y, d) for d in DEPTHS if d <= FROZEN["gate"]["decision"]}
    # Zero is the unfiltered control. A node stores an integer 0..255 probability.
    CONFIG["cuts"] = {
        d: sorted({0, *[n[4] for n in nodes if n[0] < 0]}) for d, nodes in CONFIG["trees"].items()
    }
    with ProcessPoolExecutor(jobs) as pool:
        rows = combine(list(pool.map(evaluate, EARLY)), "dev")
    frontier = []
    for depth, cuts in CONFIG["cuts"].items():
        for cut in cuts:
            group = [
                r for r in rows if r["name"] == "neural" and r["depth"] == depth and r["cut"] == cut
            ]
            n = len(SEEDS) * 2
            prop, net, ticks = (
                sum(r[k] for r in group) / n for k in ["proposals", "net", "net_ticks"]
            )
            if not cut:
                all_prop, all_net, all_ticks = prop, net, ticks
            wr = prop / all_prop
            wrk = ticks / all_ticks
            frontier.append(
                {
                    "depth": depth,
                    "cut": cut,
                    "nodes": len(CONFIG["trees"][depth]),
                    "proposals": prop,
                    "net": net,
                    "net_ticks": ticks,
                    "line_fraction": wr,
                    "retained": net / all_net,
                    "stall_retained": wrk,
                    "separation": wrk - wr,
                    "selected": 0,
                }
            )
    winner = max(frontier, key=lambda r: (r["separation"], -r["nodes"]))
    winner["selected"] = 1
    print("early choice", winner, flush=True)
    write("confidence_curve", frontier)
    d = winner["depth"]
    CONFIG.update(cut=winner["cut"], trees={d: CONFIG["trees"][d]})
    save(
        OUT / "confidence.json",
        {
            "names": setup["model"]["names"],
            "depth": d,
            "nodes": CONFIG["trees"][d],
            "cut": CONFIG["cut"],
        },
    )
    with ProcessPoolExecutor(jobs) as pool:
        combine(list(pool.map(evaluate, LATER)), "later")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=8)
    main(p.parse_args().jobs)
