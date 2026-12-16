"""Paired fixed-work trials. Select on early IPC, then seal the later matrix."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import geometric_mean

from brain_runs import LOCK, ROOT, SEEDS
from list_trials import POLICY, freeze, read
from list_trials import RESULT as LISTS
from online_runs import CONTROLS, STUDY, request, run, windows, write

OUT = ROOT / "routing"
WORK = STUDY / "raw/brain/routing"
BASE = json.loads(LOCK.read_text())
CONFIG = BASE["settings"]
PAIR = json.loads(POLICY.read_text())
# Head comparisons hold ML compute and launch resources fixed. The full
# comparison later uses fresh seeds with the same selected architecture.
BANK = {
    "original": {},
    "source": {"separate": True},
    "pool": {"separate": True, "pool": True},
    "fast_cnn": {"separate": True, "a": "fast"},
    "residual": {"separate": True, "a": "residual"},
    "position": {"separate": True, "a": "position"},
    "position_mixed": {"a": "position"},
    "service": {"separate": True, "a": "service"},
}
PRICES = ("low", "middle", "high")


def load(name):
    return json.loads((OUT / name).read_text())


def model(seed, w, arm, p):
    program = w.split("_")[1]
    folder = WORK / ("observation" if p.get("observe") else "configs") / str(seed) / w
    folder.mkdir(parents=True, exist_ok=True)

    def store(name, content):
        path = folder / (name + ".txt")
        if not path.exists() or path.read_text() != content:
            path.write_text(content)
        return str(path.relative_to(STUDY))

    def prior(key):
        return ROOT / key / "models" / f"full_{seed}.txt"

    slots, width, witness, order = PAIR["config"]
    (threshold,) = [
        r
        for r in read(LISTS / "thresholds.csv")
        if r["split"] == "early"
        and int(r["seed"]) == seed
        and r["price"] == PAIR["price"]
        and int(r["witness"]) == witness
    ]
    lines = prior("c").read_text().splitlines()
    control = lines[0].split()
    control[4] = str(CONFIG["cycles"])
    lines[0] = " ".join(control)
    cuts = lines[1].split()
    cuts[4:6] = [threshold["cut_a"], threshold["cut_b"]]
    lines[1] = " ".join(cuts)
    c = store("root", "\n".join(lines) + "\n")
    a = p.get("a", "original")
    file = prior("a")
    if arm == "probe":
        file = file.with_name(f"omit_{program}_{seed}.txt")
    afile = str(file.relative_to(STUDY))
    if a == "off":
        afile = "off"
        witness = 0
    elif a != "original":
        mode = a if a in ("position", "service") else "shared"
        label = "fast" if a == "fast" else "residual"
        (row,) = [
            r
            for r in read(LISTS / "local_by_seed.csv")
            if r["setting"] == "calibrated"
            and r["mode"] == mode
            and r["label"] == label
            and int(r["seed"]) == seed
        ]
        hdr = file.read_text().splitlines()[0].split()
        k = int(hdr[8])
        weights = row["weights"].split()
        slope = weights[k + 3 :]
        hdr[0] = "A2"
        hdr[9:11] = row["degree"], row["macs"]
        hdr[12] = str(int(hdr[12]) + 1)
        hdr[13] = row["cut"]
        payload = [
            hdr,
            weights[:k],
            weights[k : k + 3],
            [slope[-1] if slope else "0", slope[0] if len(slope) > 1 else "0"],
        ]
        afile = store("cnn_" + a, "".join(" ".join(row) + "\n" for row in payload))
    layers = []
    for name in ("local", "child"):
        setting = p.get(name)
        if not setting:
            layers += ["off", 0]
        else:
            path = OUT / "models" / f"{name}_{seed}.txt"
            cut = load("cuts.json")[name][str(seed)][setting]
            if name == "local" and p.get("lean"):
                path = OUT / "attention" / "models" / f"lean_{seed}.txt"
                cut = load("attention/lean.json")[str(seed)][setting]
            layers += [str(path.relative_to(STUDY)), cut]
    mode = p.get("mask", 2 if p.get("child") else 0)
    if mode == 1:
        layers[-1] = load("cuts.json")["rule"][str(seed)][p["child"]]
    fields = [
        CONFIG[k]
        for k in ("router", "ttl", "mode", "depth", "degree", "distance", "passive", "spacing")
    ]
    if "observe" in p:
        fields[-2] = p["observe"]
    meta = [int(p.get(k, False)) for k in ("separate", "suppress", "pool")]
    trace = [str((WORK / w).relative_to(STUDY)), 1] if arm == "probe" else ["off", 0]
    tokens = [
        "joint1",
        afile,
        prior("b").relative_to(STUDY),
        c,
        *fields,
        "list1",
        slots,
        width,
        witness,
        order,
        "route1",
        *meta,
        mode,
        *layers,
        *trace,
    ]
    if p.get("temporal"):
        family = p["temporal"]
        (row,) = [
            r
            for r in read(OUT / "attention" / "selected.csv")
            if r["family"] == family and int(r["seed"]) == seed
        ]

        def image(name):
            return (OUT / "attention" / "models" / f"{name}_{seed}.txt").relative_to(STUDY)

        tokens += [
            "temporal1",
            image(family),
            row["degree"],
            row["cut"],
            image(p["charge"]) if p.get("charge") else "self",
        ]
    store(arm, " ".join(map(str, tokens)) + "\n")
    return folder


def choices(phase):
    if phase == "probe":
        return {"probe": {"separate": True, "suppress": True}}
    if phase == "bank":
        return BANK
    if phase == "control":
        return {
            "fast": {},
            "conventional": {},
            "original": {},
            "b_only": {"a": "off"},
            "shadow": {"suppress": True},
            "source": {"separate": True},
        }
    a = load("address.json")["settings"]
    if phase == "gate":
        # Compare both root policies with A's weights and feedback fixed.
        return {
            root + "_" + tag: {**a, "pool": pool, **({"local": tag} if tag != "legacy" else {})}
            for root, pool in (("first", False), ("max", True))
            for tag in ("legacy", *PRICES)
        }
    g = load("gate.json")["settings"]
    if phase == "watch":
        return {
            **{
                name + "_" + price: dict(g, observe=mode, local=price)
                for name, mode in (("always", 2), ("empty", 3))
                for price in PRICES
            },
            "fifo": dict(g, observe=4),
            "regression": {},
        }
    if phase == "edges":
        g = load("observation.json")["settings"]
    if phase in ("child", "edges"):
        return {
            **{"child_" + p: dict(g, child=p) for p in PRICES},
            "history": dict(g, child="middle", mask=1),
            "charged": dict(g, child="middle", mask=3),
        }
    state = load("policy.json")
    if phase == "attention":
        return load("attention/live.json")["arms"]
    if phase == "attention_early":
        rule = state["arms"]["neural_child"]
        return {
            "repeat": rule,
            "cnn": dict(rule, temporal="cnn"),
            "one_head": dict(rule, temporal="attention1"),
            "two_heads": dict(rule, temporal="attention2"),
            "lean_cnn": dict(rule, temporal="cnn", lean=True),
            "lean_one": dict(rule, temporal="attention1", lean=True),
            "lean_two": dict(rule, temporal="attention2", lean=True),
            "static_mean": dict(rule, temporal="mean"),
            "static_age": dict(rule, temporal="relative"),
        }
    if phase == "paired":
        # Fix B including both gates. Separate the cost of running A from
        # enabling its packets and from the source of its positive feedback.
        rule = state["arms"]["neural_child"]
        return {
            "new_b": {k: v for k, v in dict(rule, a="off").items() if k != "local"},
            "new_shadow": dict(rule, suppress=True),
            "other_credit": dict(rule, separate=not rule.get("separate", False)),
        }
    return state["arms"]


def jobs(phase):
    grid = choices(phase)
    held = phase in ("control", "held", "paired", "attention")
    for seed in SEEDS if held else [SEEDS[0]]:
        for arm, p in grid.items():
            if arm in CONTROLS and seed != SEEDS[0]:
                continue
            for w in windows():
                if not held:
                    w = w.split("__")[0] + "__o0"
                path = None if arm in CONTROLS else model(seed, w, arm, p)
                job = request(w, arm, BASE["warmup"], BASE["measure"], path)
                job["args"] += ["--ml-dest", "L2"]
                job["outcomes"] = "head_wait_and_private"
                yield (0 if arm in CONTROLS else seed), job


def rank(grid, rows):
    result = []
    for arm in grid:
        runs = [r for r in rows if r["arm"] == arm]
        assert len(runs) == len(windows()) == len({r["window"] for r in runs})
        result.append(
            {
                "arm": arm,
                "ipc": geometric_mean(float(r["ipc"]) for r in runs),
                "dram": geometric_mean(float(r["dram_bytes_per_ki"]) for r in runs),
                "macs": sum(int(r["learned_macs"]) for r in runs),
            }
        )
    return sorted(result, key=lambda r: (-r["ipc"], r["dram"], r["macs"], r["arm"]))


def choose(phase, rows):
    grid = choices(phase)
    if phase in ("child", "edges"):
        g = load("gate.json" if phase == "child" else "observation.json")
        parent = "gate" if phase == "child" else "watch"
        rows = rows + [
            {**r, "arm": "all_children"}
            for r in read(OUT / (parent + ".csv"))
            if r["arm"] == g["arm"]
        ]
        grid["all_children"] = g["settings"]
    ranking = rank(grid, rows)
    write(OUT / (phase + "_ranking.csv"), ranking)
    best = ranking[0]["arm"]
    if phase == "attention_early":
        name = next(r["arm"] for r in ranking if r["arm"] in ("one_head", "two_heads"))
        lean = "lean_one" if name == "one_head" else "lean_two"
        conf = grid[name]
        arms = {
            # Pooling alone is a strong low-cost alternative. Change only
            # the root input of the old model on each matched seed.
            "pool_legacy": {"pool": True},
            "cnn": grid["cnn"],
            "attention": conf,
            "same_cost": dict(grid["cnn"], charge=conf["temporal"]),
            "lean_cnn": grid["lean_cnn"],
            "lean_attention": grid[lean],
            # Diagnostic only. Transfer the attention choice, without any
            # further fitting, to the earlier winning root-only gate.
            "attention_pool": dict(choices("held")["pooled_root"], temporal=conf["temporal"]),
        }
        candidates = {
            "repeat": "neural_child",
            name: "attention",
            lean: "lean_attention",
            "cnn": "cnn",
            "lean_cnn": "lean_cnn",
        }
        if best not in candidates:
            arms["best_early"] = grid[best]
        freeze(
            OUT / "attention" / "live.json",
            {
                "early": best,
                "selected": candidates.get(best, "best_early"),
                "attention": name,
                "arms": arms,
            },
        )
    if phase == "bank":
        # Pool is a root ablation. Select A among single-context policies only.
        pick = next(x["arm"] for x in ranking if x["arm"] != "pool")
        freeze(OUT / "address.json", {"arm": pick, "settings": grid[pick], "overall": best})
    if phase == "gate":
        # Always measure an explicitly retrained gate, even when the original wins.
        pick = next(x["arm"] for x in ranking if grid[x["arm"]].get("local"))
        freeze(OUT / "gate.json", {"arm": pick, "settings": grid[pick], "overall": best})
    if phase == "watch":
        # Select a policy that actually evaluates the CNN in at least one window.
        # Keep unconditional IPC rank, including the all-decline control.
        pick = next(
            x["arm"]
            for x in ranking
            if grid[x["arm"]].get("observe") in (2, 3)
            and any(
                int(row.get("learned_a_evaluated") or 0) for row in rows if row["arm"] == x["arm"]
            )
        )
        freeze(OUT / "observation.json", {"arm": pick, "settings": grid[pick], "overall": best})
    if phase in ("child", "edges"):
        learned = next(x["arm"] for x in ranking if x["arm"].startswith("child_"))
        a = load("address.json")["settings"]
        g = grid["all_children"]
        arms = {
            "local_gate": dict(g, pool=False),
            "pooled_root": dict(g, pool=True),
            "neural_child": grid[learned],
            "history": grid["history"],
            "charged": dict(grid[learned], mask=3),
        }
        if a and a != {"separate": True}:
            arms["address"] = a
        # One explicit comparison with the new B separating root and child.
        if not g["pool"]:
            arms["pooled_child"] = dict(grid[learned], pool=True)
        # The best policy can retain the old gate or the ungated child readout.
        options = {**BANK, **choices("gate"), **grid}
        observed = rows + read(OUT / "bank.csv") + read(OUT / "gate.csv")
        if phase == "edges":
            # Report the failed initial screen separately. The correction is
            # selected using early data only. Keep the old gate as a contender.
            options = {
                **BANK,
                **{k: v for k, v in choices("gate").items() if k.endswith("_legacy")},
                **{k: v for k, v in choices("watch").items() if v.get("observe") in (2, 3)},
                **grid,
            }
            observed += read(OUT / "watch.csv")
            # The charged control never applies the child cutoff.
            arms["charged"] = grid["charged"]
            arms["cold"] = dict(grid[learned], observe=4)
        comparison = rank(options, observed)
        write(
            OUT / ("overall_ranking.csv" if phase == "child" else "final_ranking.csv"), comparison
        )
        winner = comparison[0]["arm"]
        conf = options[winner]
        alias = next(
            (
                k
                for k, v in {**choices("control"), **arms}.items()
                if k not in CONTROLS and v == conf
            ),
            None,
        )
        if not alias:
            alias = "selected"
            arms[alias] = conf
        freeze(
            OUT / ("deployment.json" if phase == "child" else "policy.json"),
            {"arms": arms, "early": winner, "selected": alias, "neural_child": learned},
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "phase",
        choices=[
            "probe",
            "bank",
            "gate",
            "child",
            "watch",
            "edges",
            "control",
            "held",
            "paired",
            "attention_early",
            "attention",
        ],
    )
    cli.add_argument("--jobs", type=int, default=8)
    cli.add_argument("--summary-only", action="store_true")
    cli.add_argument("--only", help="comma-separated arm names for partial launches")
    args = cli.parse_args()
    os.environ["NP_LOG_OUTCOMES"] = "1"
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [
        (s, j) for s, j in jobs(args.phase) if not args.only or j["arm"] in args.only.split(",")
    ]
    print(args.phase, len(todo), flush=True)
    rows = []
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = {
            pool.submit(run, j, "routing_" + args.phase, args.summary_only): s for s, j in todo
        }
        for f in as_completed(futures):
            r = f.result()
            r.update(seed=futures[f], placement="L2")
            rows.append(r)
            print(
                len(rows),
                len(todo),
                r["arm"],
                r["seed"],
                r["window"],
                round(r["ipc"], 5),
                flush=True,
            )
    if not args.only:
        rows.sort(key=lambda r: (r["arm"], r["seed"], r["window"]))
        write(OUT / (args.phase + ".csv"), rows)
        if args.phase in ("bank", "gate", "child", "watch", "edges", "attention_early"):
            choose(args.phase, rows)


if __name__ == "__main__":
    main()
