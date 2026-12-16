"""Leave one algorithm out of local and consumer fitting and calibration.

Reuse the architecture, price choices, A, B and root policy of neural_child.
This tests transfer of the two small classifiers conditional on that design.
The other components and the original architecture search saw all algorithms.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np
from address_data import EARLY
from brain_c_train import pr
from list_trials import freeze
from route_fit import INPUTS, MODELS, PRICES, export, metrics, score, train
from route_trials import (
    BASE,
    OUT,
    SEEDS,
    STUDY,
    WORK,
    load,
    model,
    read,
    request,
    run,
    windows,
    write,
)


def program(window):
    return window.split("_")[1]


def image(omit, head, seed):
    return MODELS / f"omit_{omit}_{head}_{seed}.txt"


def fold(head, omit):
    """Split by the algorithm, keeping both graphs together if present."""
    parts = {"train": [], "calibrate": [], "test": []}
    for r in read(OUT / "sample.csv"):
        if r["head"] != head:
            continue
        held = program(r["window"]) == omit
        split = int(r["split"])
        if held and not split:
            continue
        n = EARLY.index(r["window"])
        values = np.load(WORK / f"{head}_{n}_{split}.npy")
        assert len(values) == int(r["rows"]) and (values["split"] == split).all()
        dest = "test" if held else "calibrate" if split else "train"
        parts[dest].append(values)
    tr = np.concatenate(parts["train"])
    if not parts["calibrate"] or not any(x["target"].any() for x in parts["calibrate"]):
        raise ValueError(f"{head} without {omit} has no calibration targets. Cut is unidentified.")
    dev = np.concatenate(parts["calibrate"])
    test = np.concatenate(parts["test"]) if parts["test"] else dev[:0]
    return tr, dev, test


def held_metrics(ids, logits, cuts):
    # Keep the retained algorithms' thresholds even in folds with zero hits.
    pos = ids > 0
    total = np.unique(ids[pos]).size
    out = {
        "held_rows": len(ids),
        "held_positive": int(pos.sum()),
        "held_targets": total,
        "held_ap": float(pr(pos, logits)) if total else "",
    }
    for key, cut in cuts.items():
        take = logits >= cut
        reach = np.unique(ids[pos & take]).size
        out[f"held_{key}_admit"] = int(take.sum())
        out[f"held_{key}_reach"] = reach
        out[f"held_{key}_recall"] = reach / total if total else ""
    return out


def fit_one(job):
    omit, head, seed, conf = job
    tr, dev, test = fold(head, omit)
    ix = INPUTS[head][conf["features"]]
    label = conf["label"]
    ((_, q),) = train(tr, seed, ix, label, conf["hidden"], conf["lr"], [conf["epochs"]])
    logits = score(dev, ix, q)
    calibration = metrics(dev, logits)
    cuts = {p: calibration[p + "_cut"] for p in PRICES}
    export(image(omit, head, seed), ix, q, cuts["middle"], dev, logits)
    held = held_metrics(test["target"], score(test, ix, q), cuts)
    return {
        "omit": omit,
        "seed": seed,
        **conf,
        "train_rows": len(tr),
        "train_positive": int(np.count_nonzero(tr[label])),
        **calibration,
        **held,
    }


def fit(jobs):
    conf = load("architecture.json")
    programs = sorted({program(w) for w in EARLY})
    assert set(programs) == {program(w) for w in windows()}
    tasks = [(p, h, s, conf[h]) for p in programs for h in INPUTS for s in SEEDS]
    with ProcessPoolExecutor(jobs) as pool:
        results = list(pool.map(fit_one, tasks))
    cuts = {p: {h: {} for h in INPUTS} for p in programs}
    for r in results:
        by_seed = cuts[r["omit"]][r["head"]]
        by_seed[str(r["seed"])] = {k: r[k + "_cut"] for k in PRICES}
    freeze(OUT / "transfer_cuts.json", cuts)
    write(OUT / "transfer_fit.csv", results)
    print(len(results), "transfer models checked", flush=True)


def substitute(tokens, layers):
    # Keep the complete reference descriptor except for the two gate images and cuts.
    start = tokens.index("route1") + 5
    assert tokens[start - 1] == "2" and len(layers) == 4
    return tokens[:start] + list(map(str, layers)) + tokens[start + 4 :]


def trials():
    p = load("policy.json")["arms"]["neural_child"]
    cuts = load("transfer_cuts.json")
    for seed in SEEDS:
        for w in windows():
            omit = program(w)
            folder = model(seed, w, "transfer_reference", p)
            tokens = (folder / "transfer_reference.txt").read_text().split()
            layers = []
            for head in ("local", "child"):
                file = image(omit, head, seed)
                cut = cuts[omit][head][str(seed)][p[head]]
                layers.extend([file.relative_to(STUDY), cut])
            path = folder / "transfer.txt"
            path.write_text(" ".join(substitute(tokens, layers)) + "\n")
            job = request(w, "transfer", BASE["warmup"], BASE["measure"], folder)
            job["args"] += ["--ml-dest", "L2"]
            job["outcomes"] = "head_wait_and_private"
            yield seed, job


def evaluate(jobs, summary_only):
    os.environ["NP_LOG_OUTCOMES"] = "1"
    rows = []
    with ThreadPoolExecutor(jobs) as pool:
        futures = {
            pool.submit(run, job, "routing_transfer", summary_only): s for s, job in trials()
        }
        for f in as_completed(futures):
            r = f.result()
            r.update(seed=futures[f], placement="L2")
            rows.append(r)
            print(len(rows), len(futures), r["seed"], r["window"], round(r["ipc"], 5), flush=True)
    rows.sort(key=lambda r: (r["seed"], r["window"]))
    write(OUT / "transfer.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("fit", "run"))
    cli.add_argument("--jobs", type=int, default=len(SEEDS))
    cli.add_argument("--summary-only", action="store_true")
    args = cli.parse_args()
    if args.phase == "fit":
        fit(args.jobs)
    else:
        evaluate(args.jobs, args.summary_only)
