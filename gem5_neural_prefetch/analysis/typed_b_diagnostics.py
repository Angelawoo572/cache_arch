"""Diagnostics after exporting. This script never writes a deployable image."""

import csv
import json
from itertools import product
from statistics import mean, stdev

from address_data import LATER, SEEDS
from typed_b_data import MODELS, OUT, WORK, dump
from typed_b_eval import run
from typed_b_fit import evaluate, fit, samples

GROUPS = {
    "intact": ([], []),
    "width_offset": ([1, 2], [1]),
    "timing": ([3], [6, 7]),
    "consumer_gap": ([4], []),
    "stride": ([5], [4]),
    "pair_delta": ([6, 7], []),
    "transform": ([], [2, 3]),
    "lag": ([], [5]),
    "all_query": ([1, 2, 3, 4, 5, 6, 7], []),
    "all_key": ([], [1, 2, 3, 4, 5, 6, 7]),
}


def ablate(group, seed, cfg):
    def reduced(stage):
        f = samples(stage).copy()
        q, k = GROUPS[group]
        f["q"][:, q] = 0
        f["key"][:, :, k] = 0
        return f

    for _, p in fit(
        reduced("train"), seed, cfg["h"], cfg["d"], cfg["rate"], cfg["epoch"], cfg["label"]
    ):
        pass
    cal = evaluate(reduced("eval"), p)
    return dict(
        removed=group, seed=seed, development=cal["f1"], **evaluate(reduced("test"), p, cal["cut"])
    )


def read(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def common(rows):
    for w in LATER:
        algo = w.split("_")[1]
        same = True
        for seed in SEEDS:
            lines = (MODELS / f"{algo}_{seed}.txt").read_text().splitlines()
            setting = (MODELS / f"full_{seed}.txt").read_text().splitlines()[0].split()[4:]
            same &= lines[0].split()[4:] == setting
            lines[0] = " ".join(lines[0].split()[:4] + setting)
            (WORK / f"shared_{seed}.txt").write_text("\n".join(lines) + "\n")
        if same:
            for row in rows:
                if row["window"] == w and row["image"].startswith(algo + "_"):
                    yield dict(row, image=row["image"].replace(algo + "_", "shared_"))
        else:
            yield from run(w, shared=True)


def aggregate(rows):
    metrics = ["timely", "exact", "plans", "mac", "queries", "cached", "rejected", "dropped"]
    stats = {}
    for row in rows:
        img = row["image"]
        if img.startswith("full_"):
            name = ["attention", "geometric", "pointer_attention", "charged_geometric"][
                int(row["mode"])
            ]
        else:
            name = "omitted_shared_lead" if img.startswith("shared_") else "omitted"
        seed = int(img.split("_")[-1])
        for subset in ["all", "no_pr", row["window"]]:
            if subset == "no_pr" and "_pr_" in row["window"]:
                continue
            r = stats.setdefault((name, subset), {}).setdefault(seed, {k: 0 for k in metrics})
            for k in metrics:
                if int(row["form"]) == 0 or k in ["timely", "exact", "plans"]:
                    r[k] += int(row[k])
    for (mode, subset), seeds in stats.items():
        result = {"mode": mode, "windows": subset, "seeds": len(seeds)}
        for k in metrics:
            val = [r[k] for r in seeds.values()]
            result[k] = round(mean(val), 2)
            result[k + "_sd"] = round(stdev(val), 2) if len(val) > 1 else ""
        yield result


if __name__ == "__main__":
    rows = read("later")
    shared = list(common(rows))
    dump("common", shared)
    dump("aggregate", aggregate(rows + shared))
    cfg = json.loads((OUT / "architecture.json").read_text())
    dump("features", (ablate(g, s, cfg) for g, s in product(GROUPS, SEEDS)))
