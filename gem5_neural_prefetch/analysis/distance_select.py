"""Dense early validation. The decision line is specified before looking at later results."""

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from math import ceil, log2
from pathlib import Path

import numpy as np
from address_data import CFG, EARLY, FROZEN, LATER, SEEDS
from distance_train import MODELS, bankof, inputs
from rebook import OUT, G, compile_unit, submit, write
from sklearn.tree import DecisionTreeClassifier

PROTOCOL = {"net_min": 30000, "proposals_max": 1500000, "at_least": 6, "sd_multiplier": 2}


def records(file):
    with (OUT / (file + ".csv")).open() as f:
        return list(csv.DictReader(f))


def encode(path, layers):
    with path.open("w") as f:
        print(len(layers[0]["b"]), file=f)
        for v in layers:
            print(v["scale"], *np.array(v["w"]).ravel(), *v["b"], file=f)


def perf(bank, h, lanes=32):
    # One 8-wide dot per group. Compute the A job after the gate.
    groups = lanes // 8
    ii = ceil((bank.bins + 3) / 8) * ceil(h / groups) + ceil(h / 8) * ceil((bank.bins + 1) / groups)
    return ii + 2 + ceil(log2(bank.bins + 1) / 3), ii


def profile(key, family, path, s, cut, latency, ii, shared=True, both=False, trace="-"):
    return [
        key,
        family,
        str(path),
        *s.params(),
        FROZEN["state"]["slots"],
        FROZEN["horizon"],
        cut,
        latency,
        ii,
        G["query_ii"] if shared else 0,
        int(both),
        trace,
    ]


def run_set(unit, tag, brief, tasks, early=True, jobs=8):
    work = tasks if callable(tasks) else list(tasks)
    wins = EARLY if early else LATER

    def run(w):
        rs = submit(unit, w, work(w) if callable(work) else work, dev=early)
        print(tag, w, len(rs), flush=True)
        return [dict(**r, **brief[r["key"]]) for r in rs]

    with ThreadPoolExecutor(jobs) as pool:
        rows = [r for batch in pool.map(run, wins) for r in batch]
    write(tag, rows)
    return rows


def stats(rows):
    grouped = defaultdict(list)
    for r in rows:
        if str(r["service"]) == "-1":
            grouped[r["model"], r["variant"]].append(r)
    for (m, v), part in grouped.items():
        seeds = sorted({int(r["seed"]) for r in part})

        def mean_sum(k, part=part, seeds=seeds):
            return sum(int(r[k]) for r in part) / len(seeds)

        yield {
            "model": m,
            "variant": v,
            "net": mean_sum("net"),
            "proposals": mean_sum("proposals"),
            "issued": mean_sum("issued"),
            "ticks": mean_sum("net_ticks"),
            "events": mean_sum("candidates"),
            "gain": mean_sum("gained"),
            "loss": mean_sum("lost"),
        }


def choose(rows):
    # Scale the absolute cap by the share of early accepted commitments in this suffix.
    early_total = sum(int(r["rows"]) for r in records_from_prior() if r["window"] in EARLY)
    result = list(stats(rows))
    winners = {}
    for m in sorted({r["model"] for r in result}):
        items = [r for r in result if r["model"] == m]
        for r in items:
            r.update(
                feasible=int(
                    r["proposals"] * early_total <= PROTOCOL["proposals_max"] * r["events"]
                ),
                selected=0,
            )
        feasible = [r for r in items if r["feasible"]]
        winner = max(feasible or items, key=lambda r: (r["net"], r["ticks"], -r["proposals"]))
        winner["selected"] = 1
        winners[m] = winner["variant"]
        print(m, winner, flush=True)
    return result, winners


def records_from_prior():
    with (OUT.parent / "address" / "targets.csv").open() as f:
        return [r for r in csv.DictReader(f) if r["service"] == "-1" and r["choice"] == "preset"]


def shortlist():
    rows = records("hidden")
    keep = {}

    def pick(batch):
        r = max(batch, key=lambda v: float(v["criterion"]))
        keep[r["key"]] = r

    for attr in ("bank", "hidden", "width", "depth", "bins", "step", "decay"):
        for value in sorted({r[attr] for r in rows}):
            pick([r for r in rows if r[attr] == value])
    # Also include the best compact networks at each hidden width.
    for w in CFG["hidden"][:3]:
        pick([r for r in rows if int(r["hidden"]) == w and int(r["depth"]) <= 16])
    return keep


def validate():
    chosen = shortlist()
    cuts = {(r["key"], int(r["seed"])): r for r in records("hidden_seeds")}
    tasks = []
    brief = {}
    for name, r in chosen.items():
        s = bankof(r)
        for seed in SEEDS:
            saved = MODELS / f"{name}_{seed}"
            encode(saved, json.loads(Path(str(saved) + ".json").read_text()))
            for method in ["cutoff", "p25", "p37"]:
                key = f"n{len(tasks)}"
                margin = int(cuts[name, seed][method])
                tasks.append(profile(key, "mlp", saved, s, margin, *perf(s, int(r["hidden"]))))
                brief[key] = {
                    "model": "mlp",
                    "variant": name + "@" + method,
                    "seed": seed,
                    "cut": margin,
                }
    print("dense", len(tasks), flush=True)
    rows = run_set("distance_replay", "mlp_dev", brief, tasks)
    result, winners = choose(rows)
    write("mlp_choice", result)
    key, method = winners["mlp"].split("@")
    best = chosen[key]
    bankof(best)
    settings = {
        "spec": best,
        "method": method,
        "cut": {str(seed): int(cuts[key, seed][method]) for seed in SEEDS},
    }
    (OUT / "bank_choice.json").write_text(json.dumps(settings, indent=2) + "\n")
    return settings


def tree_fit(spec, omit=None):
    bank = bankof(spec)
    x, y = inputs(bank, "train", omit)
    yids, classes = np.nonzero(y > 0)
    # 32 packed bits per node. Internal nodes store feature, cut and two child pointers.
    nodes = int(spec["weights_bits"]) // 32
    clf = DecisionTreeClassifier(max_leaf_nodes=(nodes + 1) // 2, random_state=CFG["seed"])
    raw = np.rint(127 * x).astype("i2")
    clf.fit(raw[yids], classes, sample_weight=y[yids, classes])
    t = clf.tree_
    table = []
    for j in range(t.node_count):
        v = np.zeros(bank.bins + 1)
        v[clf.classes_] = t.value[j, 0]
        v /= max(1e-12, v.sum())
        idx = int(np.argmax(v[:-1]))
        table.append(
            [
                int(t.feature[j]),
                int(np.floor(t.threshold[j])),
                int(t.children_left[j]),
                int(t.children_right[j]),
                idx,
                int(np.rint(127 * (v[idx] - v[-1]))),
            ]
        )
    return table, t.max_depth


def tree_file(nodes, path):
    path.write_text(str(len(nodes)) + "\n" + "\n".join(" ".join(map(str, x)) for x in nodes) + "\n")


def controls(settings):
    s = bankof(settings["spec"])
    nodes, lat = tree_fit(settings["spec"])
    tree_file(nodes, MODELS / "tree")
    tasks = []
    brief = {}
    for name, limits in [
        ("rule", [0, 1, 4, 8, 16, 32, 64, 96, 127]),
        ("tree", sorted({n[-1] for n in nodes if n[0] < 0})),
    ]:
        for cut in limits:
            key = f"b{len(tasks)}"
            tasks.append(
                profile(
                    key,
                    name,
                    MODELS / "tree",
                    s,
                    cut,
                    (lat if name == "tree" else ceil(log2(s.bins) / 3)) + 1,
                    0,
                )
            )
            brief[key] = {"model": name, "variant": str(cut), "seed": 0, "cut": cut}
    rows = run_set("distance_replay", "controls_dev", brief, tasks)
    scores, best = choose(rows)
    write("controls_choice", scores)
    settings.update(
        tree=nodes, tree_depth=lat, tree_cut=int(best["tree"]), rule_cut=int(best["rule"])
    )
    return settings


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    (OUT / "criteria.json").write_text(json.dumps(PROTOCOL, indent=2) + "\n")
    if not args.resume:
        compile_unit("distance_replay")
    selection = json.loads((OUT / "bank_choice.json").read_text()) if args.resume else validate()
    params = controls(selection)
    (OUT / "policy.json").write_text(json.dumps(params, indent=2) + "\n")


if __name__ == "__main__":
    main()
