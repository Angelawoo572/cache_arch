"""Score locked plan indicators on later offers using the exported C++ integer model."""

import argparse
import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, stdev

import numpy as np
from address_data import LATER, ROOT, SEEDS
from route_model import PATHS, metrics
from route_train import batches, build_check, inference, table, write


def predict(windows, scopes):
    def score_one(item):
        (name, seed), images = item
        slices = []
        accepted = []
        for w, r in zip(LATER, windows, strict=True):
            label = w.split("_")[1] if name.endswith("omit") else "none"
            row = images[label]
            pred = inference(ROOT / row["file"], r["x"])
            cuts = np.array([int(row["risk"]), int(row["utility"])])
            accepted.append((pred >= cuts).all(1))
            slices.append(pred)
        pred = np.concatenate(slices)
        take = np.concatenate(accepted)
        digest = {
            "policy": name,
            "seed": seed,
            "rows": len(pred),
            "sha256": hashlib.sha256(pred).hexdigest(),
        }
        result = [
            evaluation(name, seed, labels, pred[index], take[index], label)
            for label, (index, labels) in scopes.items()
        ]
        return digest, result

    return score_one


def evaluation(name, seed, r, z, take, scope):
    # Holdout models differ across algorithms. Pool thresholded decisions for
    # credit, but compute ranking only within one fitted model.
    values = metrics(r, z, (-512, -512))
    u = r["utility"]
    den = float(np.maximum(u, 0).sum(dtype="d"))
    net = float(u[take].sum(dtype="d"))
    permits = float(take.mean())
    if name.endswith("omit") and scope not in LATER:
        values.update(risk_ap="", utility_ap="")
    share = net / den if den else 0.0
    values.update(
        permitted=int(take.sum()),
        permits=permits,
        retained=share,
        credit=net,
        objective=share - permits,
    )
    return dict(policy=name, seed=seed, scope=scope, **values)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["policy"], row["scope"]].append(row)
    for (tag, scope), group in groups.items():
        assert len(group) == len(SEEDS)
        rec = {"policy": tag, "scope": scope, "fits": len(group)}
        for field in (
            "rows",
            "positive",
            "negative",
            "risk_ap",
            "utility_ap",
            "permits",
            "credit",
            "retained",
            "objective",
        ):
            values = [r[field] for r in group if r[field] != ""]
            rec[field] = mean(values) if values else ""
            if field not in ("rows", "positive", "negative"):
                rec[field + "_sd"] = stdev(values) if len(values) > 1 else ""
        yield rec


def main(jobs):
    build_check()
    policies = defaultdict(dict)
    for tag in (
        "selected",
        "omit",
        "controls",
        "heads",
        "compact",
        "small",
        "compact_omit",
        "small_omit",
    ):
        for row in table(tag):
            name = tag if tag.endswith("omit") else row["policy"]
            policies[name, int(row["seed"])][row["omitted"]] = row
    windows, samples = batches(LATER, 2)
    write("later_samples", samples)
    records = np.concatenate(windows)
    which = np.repeat(np.arange(len(windows)), list(map(len, windows)))
    # Reuse compact label views across policies. No model sees these bytes.
    compact = np.empty(len(records), dtype=[("risk", "u1"), ("utility", "<f4")])
    compact["risk"] = records["risk"]
    compact["utility"] = records["utility"]
    scopes = {"all": (slice(None), compact)}
    at = 0
    for w, r in zip(LATER, windows, strict=True):
        index = slice(at, at + len(r))
        if len(r):
            scopes[w] = index, compact[index]
        at += len(r)
    extra = {"no_pr": np.isin(which, [i for i, w in enumerate(LATER) if w.split("_")[1] != "pr"])}
    extra.update({k: records["kind"] == i for i, k in enumerate(PATHS)})
    for label, mask in extra.items():
        index = np.flatnonzero(mask)
        if len(index):
            scopes[label] = index, compact[index]
    del records, which, extra
    result = []
    digests = []
    with ThreadPoolExecutor(jobs) as pool:
        for digest, points in pool.map(predict(windows, scopes), policies.items()):
            digests.append(digest)
            result.extend(points)
    write("later", result)
    write("streams", digests)
    write("summary", summarize(result))
    for row in table("summary"):
        if row["scope"] == "all":
            print(row["policy"], row["risk_ap"], row["utility_ap"], row["permits"], row["retained"])
    print("PASS")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    main(p.parse_args().jobs)
