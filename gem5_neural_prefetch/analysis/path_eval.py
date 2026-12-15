"""Choose a genuine producer gate under a shared compute budget."""

import argparse
import csv
import json
from functools import lru_cache
from itertools import product

from plan_io import EARLY, FROZEN, LATER, ROOT, SEEDS, compile_source
from plan_io import OUT as PRIOR
from plan_run import execute, task, weights

OUT = PRIOR.parent / "routing"
OUT.mkdir(exist_ok=True, parents=True)
ORIGINAL = FROZEN["gate"]
LOCK = json.loads((PRIOR / "lock.json").read_text())["joint"]["options"]


def rows(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def cost():
    with (ROOT / "measurement/neural/flat/cost.csv").open() as f:
        selected = next(x for x in csv.DictReader(f) if x["name"] == "narrow")
    assert int(selected["cycles_32"]) == ORIGINAL["decision"]
    assert int(selected["ii_32"]) == ORIGINAL["query_ii"]
    return [int(selected[k]) for k in ("query_macs", "ii_32", "cycles_32")]


def build(
    w,
    name,
    seed,
    a=LOCK["a"],
    b="query",
    d=LOCK["d"],
    screen=True,
    u=ORIGINAL["utility"],
    r=ORIGINAL["risk"],
    holdout=False,
    dense=False,
    **params,
):
    lead = a.startswith("lead")
    spec = task(
        w, name, seed, a="selected" if lead else a, b=b, c="off", d=d, holdout=holdout, **params
    )
    if holdout and b == "query":
        spec[2] = f"qomit_{seed}"
    if lead:
        key = a.removeprefix("lead_")
        if holdout:
            key = "omit" if key == "selected" else key + "_omit"
        x = weights("../routing/a/" + key, seed, w.split("_")[1] if holdout else "")
        spec[3:8] = [
            x["file"],
            x["cut"],
            x["latency"],
            x["ii"],
            int(x["read_mac"]) + int(x["update_mac"]),
        ]
        if dense:
            from stream_a_fit import BANKS, Arch

            index = next(i for i, z in enumerate(BANKS) if z.bins == int(x["bins"]))
            quote = Arch(index, 0, 0, 0, x["features"]).cost()
            spec[5:8] = [quote["latency"], quote["ii"], quote["read_mac"]]
        spec[18:23] = [x[k] for k in ("bins", "width", "step", "depth", "decay")]
    return [*spec, int(screen), u, r, *cost()]


def replay(name, cases, dev=True, seeds=SEEDS, workers=12):
    (OUT / (name + "_cases.json")).write_text(json.dumps(cases, indent=2) + "\n")
    return execute(
        "../routing/" + name,
        cases,
        EARLY if dev else LATER,
        seeds,
        workers,
        dev,
        make_task=build,
        binary="path_replay",
    )


def pilot():
    cases = {
        f"u{u}_r{r}": {"u": u, "r": r} for u, r in product([0, 1, 2, 4], [8, 32, 96, 160, 224])
    }
    cases.update(
        old={"b": "joint", "screen": False},
        unfiltered={"screen": False},
        charged={"u": 0, "r": 0},
        denied={"u": 256, "r": 256},
        minimum={"b": "minimum"},
    )
    replay("screen", cases, True, SEEDS[:1], 8)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    args = p.parse_args()
    if args.build:
        compile_source("path_replay")
    pilot()
