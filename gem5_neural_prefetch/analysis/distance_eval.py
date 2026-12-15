"""Compare causal feedback policies. Never update learned weights during replay."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from math import ceil, log2

from address_data import EARLY, LATER, SEEDS
from distance_data import CONTROL
from distance_select import (
    OUT,
    WORK,
    encode,
    perf,
    profile,
    records,
    submit,
    tree_file,
    tree_fit,
    write,
)
from distance_train import MODELS, bankof, learned, pack


def construct(omit, params):
    d = OUT / "models"
    d.mkdir(exist_ok=True)
    spec = params["spec"]
    name = spec["key"]
    s = bankof(spec)
    h = int(spec["hidden"])
    for seed in SEEDS:
        epochs = int(spec["epoch"])
        layers = pack(list(learned(s, h, float(spec["lr"]), seed, omit, epochs))[-1][1])
        if not omit:
            assert layers == json.loads((MODELS / f"{name}_{seed}.json").read_text())
            (d / f"feedback_{seed}.json").write_text(json.dumps(layers, indent=2) + "\n")
        encode(MODELS / f"feedback_{omit}_{seed}", layers)
    nodes, depth = tree_fit(spec, omit)
    if not omit:
        assert nodes == params["tree"]
    tree_file(nodes, MODELS / f"feedback_tree_{omit}")
    return {"omitted": omit or "none", "depth": depth, "nodes": len(nodes), "bits": 32 * len(nodes)}


def configs(w, settings, tree_info, retry=False):
    spec = settings["spec"]
    s = bankof(spec)
    h = int(spec["hidden"])
    for seed in SEEDS:
        margin = settings["cut"][str(seed)]
        # The main replay gives the frozen indicator strict priority on one array.
        for name, lanes, shared, omit in [
            ("mlp", 32, True, None),
            ("omit", 32, True, w.split("_")[1]),
            ("uncontended", 32, False, None),
            ("share8", 8, True, None),
            ("share16", 16, True, None),
        ]:
            if retry and name != "mlp":
                continue
            tag = f"{name}_{seed}"
            dest = f"run_{seed}.bin" if name == "mlp" and not retry else "-"
            yield (
                profile(
                    tag,
                    "mlp",
                    MODELS / f"feedback_{omit}_{seed}",
                    s,
                    margin,
                    *perf(s, h, lanes),
                    shared,
                    not retry,
                    dest,
                ),
                name,
                seed,
            )
    for omit in [None, w.split("_")[1]]:
        if retry and omit:
            continue
        name = "tree_omit" if omit else "tree"
        yield (
            profile(
                name,
                "tree",
                MODELS / f"feedback_tree_{omit}",
                s,
                settings["tree_cut"],
                tree_info[omit or "none"] + 1,
                0,
                False,
                True,
            ),
            name,
            0,
        )
    yield (
        profile(
            "rule", "rule", "-", s, settings["rule_cut"], ceil(log2(s.bins) / 3) + 1, 0, False, True
        ),
        "rule",
        0,
    )


def evaluate(n):
    params = json.loads((OUT / "policy.json").read_text())
    with ThreadPoolExecutor(n) as pool:
        groups = [None] + sorted({w.split("_")[1] for w in LATER})
        cap = list(pool.map(lambda k: construct(k, params), groups))
    write("refits", cap)
    tree = {r["omitted"]: r["depth"] for r in cap}

    def execute(w):
        results = []
        for retry in (False, True):
            batch = list(configs(w, params, tree, retry))
            info = {p[0]: (m, seed) for p, m, seed in batch}
            rows = submit("distance_replay", w, [p for p, m, s in batch], False, retry)
            for r in rows:
                m, seed = info[r["key"]]
                results.append(dict(model=m, seed=seed, retry=int(retry), **r))
        print(w, flush=True)
        return results

    with ThreadPoolExecutor(n) as pool:
        result = [r for batch in pool.map(execute, LATER) for r in batch]
    write("later", result)


def alternatives(n):
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DDISTANCE_ENCODERS",
            "analysis/distance_replay.cc",
            "-o",
            WORK / "enc_replay",
        ],
        check=True,
    )
    batch = []
    info = {}
    for m in records("encoders_replay"):
        k = m["kind"]
        seed = m["seed"]
        for mode in ["shared", "uncontended"]:
            key = k + "_" + seed + "_" + mode
            info[key] = {"model": k, "seed": seed, "mode": mode}
            batch.append(
                profile(
                    key,
                    "encoder",
                    WORK / f"enc_{k}_{seed}.txt",
                    CONTROL,
                    int(m["cut"]),
                    int(m["latency"]),
                    int(m["ii"]),
                    mode == "shared",
                )
            )

    def replay(w):
        result = submit("enc_replay", w, batch, w in EARLY)
        print(w, len(result), flush=True)
        return [dict(phase="dev" if w in EARLY else "later", **info[r["key"]], **r) for r in result]

    with ThreadPoolExecutor(n) as pool:
        result = [r for batch in pool.map(replay, LATER + EARLY) for r in batch]
    write("encoders_dense", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--encoders", action="store_true")
    a = p.parse_args()
    if a.encoders:
        alternatives(a.jobs)
    else:
        evaluate(a.jobs)
