"""Fit matched raw-history MLPs and screen a smaller version before the dense replay."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import product

from indicator_data import read
from indicator_train import kernel
from neural_data import CFG, OUT, WORK, load_window, names, write
from neural_search import average, config
from neural_select import BLOCKS, cadence
from neural_select import run as screen
from neural_train import prepare, run, selected

DEST = OUT / "flat"
RAW = WORK / "flat"


def candidates():
    base = config(selected()["mlp"])
    for style, span in [("core", k) for k in (1, 2, 4, 8, 16)] + [("tiny", 4)]:
        for width, rate in product(CFG["hidden"][:3], CFG["lr"]):
            yield replace(base, arch="flat", inputs=style, history=span, hidden=width, lr=rate)


def choose(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["id"], []).append(r)
    summary = []
    spacing = cadence()
    for group in groups.values():
        assert {r["seed"] for r in group} == set(CFG["replicas"])
        row = {k: v for k, v in group[0].items() if k not in ("seed", "seconds")}
        row.update(
            average(
                [
                    {
                        k: v
                        for k, v in r.items()
                        if k.endswith(("_ap", "_brier", "_mse"))
                        or k in ("utility", "nonpr_utility", "nonpr_gap")
                    }
                    for r in group
                ]
            )
        )
        summary.append(dict(row, spacing=spacing, feasible=int(row["ii"] <= spacing)))
    baseline = selected()["mlp"]
    choices = {"mlp": baseline}
    for h in (4, 8, 16):
        choices[f"flat{h}"] = next(
            r
            for r in summary
            if r["history"] == h
            and all(r[k] == baseline[k] for k in ("inputs", "hidden", "epoch", "bits", "lr", "tag"))
        )
    choices["compact"] = max(
        (r for r in summary if r["feasible"]), key=lambda r: (r["utility"], r["gap_ap"], -r["ii"])
    )
    # The throughput-constrained flat network can be narrower. Remove its
    # history without widening the hidden layer to isolate the benefit of order.
    short = choices["compact"]
    if short["hidden"] != baseline["hidden"]:
        ref = next(
            r
            for r in read(OUT / "stream_search.csv")
            if r["arch"] == "mlp"
            and all(
                r[k] == str(short[k]) for k in ("inputs", "hidden", "lr", "tag", "bits", "epoch")
            )
        )
        choices["narrow"] = {k: type(baseline[k])(v) for k, v in ref.items()}
    return summary, {k: dict(v, name=k) for k, v in choices.items()}


def search(jobs):
    tag = selected()["mlp"]["tag"]
    BLOCKS[tag] = [[load_window(w, tag, split) for w in names()] for split in ("fit", "dev")]
    tasks = [(i, s, seed) for i, s in enumerate(candidates()) for seed in CFG["replicas"]]
    data = []
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork")) as pool:
        for i, batch in enumerate(pool.map(screen, tasks)):
            data.extend(batch)
            if i % 15 == 0:
                print("screen", i, len(tasks), flush=True)
    summary, choices = choose(data)
    write("flat/search_seeds.csv", data)
    write("flat/search.csv", summary)
    (DEST / "settings.json").write_text(json.dumps(choices, indent=2) + "\n")
    print("compact", choices["compact"], flush=True)


def train(jobs, mode):
    choices = json.loads((DEST / "settings.json").read_text())
    (DEST / "models").mkdir(exist_ok=True)
    for w in names() + names(True):
        (RAW / w).mkdir(parents=True, exist_ok=True)
    prepare(choices["mlp"]["tag"], max(r["history"] for r in choices.values()))
    runner = partial(run, work=RAW, modeldir=DEST / "models")
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork")) as pool:
        for phase in ["later", "unseen"]:
            if mode not in ("both", phase):
                continue
            folds = [None] if phase == "later" else sorted({kernel(w) for w in names()})
            tasks = [
                (r["arch"], r, seed, omit)
                for omit in folds
                for seed in CFG["replicas"]
                for r in choices.values()
            ]
            tests = []
            models = []
            for task, (info, rows) in zip(tasks, pool.map(runner, tasks), strict=True):
                name = task[1]["name"]
                models.append(dict(name=name, **info))
                tests.extend(dict(name=name, **r) for r in rows)
            prior = [r for r in read(OUT / f"{phase}_windows.csv") if r["family"] == "mlp"]
            ref = {(r["seed"], r["window"], r["group"]): r for r in prior}
            for r in tests:
                if r["name"] == "mlp":
                    old = ref[str(r["seed"]), r["window"], r["group"]]
                    for key in ("fixed_ap", "observed_ap", "gap_ap", "credit_mse"):
                        assert float(old[key]) == r[key]
            write(f"flat/{phase}.csv", tests)
            if phase == "later":
                for seed in CFG["replicas"]:
                    path = f"models/mlp_{seed}.txt"
                    assert (OUT / path).read_bytes() == (DEST / path).read_bytes()
                write("flat/fitted.csv", models)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("search", "later", "unseen", "both"), default="both")
    p.add_argument("--jobs", type=int, default=10)
    args = p.parse_args()
    DEST.mkdir(exist_ok=True)
    if args.phase in ("both", "search"):
        search(args.jobs)
    if args.phase != "search":
        train(args.jobs, args.phase)
