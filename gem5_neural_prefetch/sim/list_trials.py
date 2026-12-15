"""Fixed work for shared roots, selective A and alternative ML destinations."""

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import geometric_mean

from brain_runs import LOCK, ROOT, SEEDS, model
from online_runs import STUDY, request, run, windows, write

RESULT = ROOT / "lists"
SELECTED = RESULT / "selection.json"
# Each tuple is relation slots, address limit, minimum spatial witnesses
# (-1 disables A), and ranking (0 support, 1 recent consumer need).
GRID = {
    "single": (1, 1, -1, 0),
    "pair": (2, 2, -1, 0),
    "four": (4, 4, -1, 0),
    "one_out": (2, 1, -1, 0),
    "need": (2, 2, -1, 1),
    "all_a": (2, 2, 0, 0),
    "local1": (2, 2, 1, 0),
    "local2": (2, 2, 2, 0),
}


PRICES = {"broad": "0.25", "relaxed": "0.5", "balanced": "1.0", "strict": "2.0"}
POLICY = RESULT / "policy.json"
PLACES = ("L2", "LLC", "LEAF")
HELD = ("later", "check", "ablation")


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def descriptors(name, config, seed, w, phase, price=None):
    slots, width, witness, order = config
    base = json.loads(LOCK.read_text())["settings"]
    base.update(a=witness >= 0)
    # Reuse the exact same three exported images as the original design.
    folder = model("source_list_" + name, seed, w, base, "full" if phase in HELD else "tune")
    source = (folder / ("source_list_" + name + ".txt")).read_text().strip()
    if price:
        # Keep weights, lifetime and joint threshold unchanged. Refit the two
        # scalar cuts on the archived early samples with one spatial witness.
        (row,) = [
            r
            for r in read(RESULT / "thresholds.csv")
            if r["split"] == "early"
            and r["witness"] == "1"
            and int(r["seed"]) == seed
            and r["price"] == price
        ]
        fields = source.split()
        lines = (STUDY / fields[3]).read_text().splitlines()
        control = lines[1].split()
        control[4:6] = [row["cut_a"], row["cut_b"]]
        lines[1] = " ".join(control)
        indicator = folder / ("cut_" + name + ".txt")
        revised = "\n".join(lines) + "\n"
        if not indicator.exists() or indicator.read_text() != revised:
            indicator.write_text(revised)
        fields[3] = str(indicator.relative_to(STUDY))
        source = " ".join(fields)
    dest = folder / (name + ".txt")
    suffix = f"list1 {slots} {width} {max(0, witness)} {order}"
    text = f"{source} {suffix}\n"
    if not dest.exists() or dest.read_text() != text:
        dest.write_text(text)
    return folder


def schedule(phase):
    if phase == "early":
        return [(name, x, SEEDS[0], "L2", None) for name, x in GRID.items()]
    if phase == "price":
        return [(name, GRID["local1"], SEEDS[0], "L2", p) for name, p in PRICES.items()]
    lock = json.loads(POLICY.read_text())
    pick, price = lock["config"], lock["price"]
    if phase == "labels":
        # Early closed-loop reference for a future local training target.
        # Keep the newly selected B and its cutoff, remove A completely.
        linked = list(pick)
        linked[2] = -1
        return [("linked", linked, seed, "L2", price) for seed in SEEDS]
    if phase == "ablation":
        # Starting with the published B-only baseline, change its cutoff,
        # then the table capacity. The later toggle and one_line arms complete
        # the two-by-two comparison of enabling A and allowing a second child.
        retained = [pick[0], 1, -1, pick[3]]
        return [
            (name, cfg, seed, "L2", price)
            for seed in SEEDS
            for name, cfg in (("recut", GRID["single"]), ("retained", retained))
        ]
    if phase == "check":
        return [("legacy", GRID["single"], SEEDS[0], "L2", None)]
    if phase == "placement":
        return [(place.lower(), pick, SEEDS[0], place, price) for place in PLACES]
    todo = []
    for s in SEEDS:
        todo.extend((place.lower(), pick, s, place, price) for place in PLACES)
        # Change only the local eligibility bit and resulting resource demand.
        alt = pick.copy()
        alt[2] = lock["alternate_witness"]
        todo.append(("toggle_a", alt, s, "L2", price))
    limited = pick.copy()
    limited[1] = 1
    todo.extend(("one_line", limited, s, "L2", price) for s in SEEDS)
    todo.append(("legacy", GRID["single"], SEEDS[0], "L2", None))
    return todo


def tasks(phase):
    for name, conf, seed, placement, price in schedule(phase):
        for later in windows():
            w = later if phase in HELD else later.split("__")[0] + "__o0"
            p = descriptors(name, conf, seed, w, phase, price)
            job = request(w, name, 5_000_000, 20_000_000, p)
            if phase in ("placement", "labels") or phase in HELD:
                job["args"] += ["--ml-dest", placement]
            if phase in HELD or phase == "labels":
                job["outcomes"] = "inclusive_l1_l2"
            yield seed, placement, job


def rank(data, configs=GRID):
    ordered = []
    for name, config in configs.items():
        items = [r for r in data if r["arm"] == name]
        assert len(items) == len(windows()) and {r["window"] for r in items} == {
            w.split("__")[0] + "__o0" for w in windows()
        }
        ordered.append(
            {
                "arm": name,
                "slots": config[0],
                "width": config[1],
                "witness": config[2],
                "need_first": config[3],
                "ipc": geometric_mean(float(r["ipc"]) for r in items),
                "dram": geometric_mean(float(r["dram_bytes_per_ki"]) for r in items),
                "macs": sum(int(r.get("learned_macs") or 0) for r in items),
            }
        )
    return sorted(ordered, key=lambda r: (-r["ipc"], r["dram"], r["macs"], r["arm"]))


def freeze(path, data):
    if path.exists() and json.loads(path.read_text()) != data:
        raise ValueError(f"early selection changed at {path}")
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(data, flush=True)


def decide():
    configs = {**GRID, **{name: GRID["local1"] for name in PRICES}}
    ranking = rank(read(RESULT / "early.csv") + read(RESULT / "price.csv"), configs)
    write(RESULT / "policies.csv", ranking)
    # Require a real address-list design for the placement study. Retain the
    # unrestricted winner separately, even if it uses only one output.
    top = next(r for r in ranking if r["width"] > 1)
    chosen = top["arm"]
    alt = (
        -1
        if top["witness"] >= 0
        else next(r["witness"] for r in ranking if r["witness"] > 0 and r["arm"] in GRID)
    )
    freeze(
        POLICY,
        {
            "arm": chosen,
            "config": list(configs[chosen]),
            "price": PRICES.get(chosen),
            "unrestricted": ranking[0]["arm"],
            "alternate_witness": alt,
            "seed": SEEDS[0],
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["early", "price", "placement", "labels", *HELD])
    cli.add_argument("--jobs", type=int, default=8)
    cli.add_argument("--summary-only", action="store_true")
    opt = cli.parse_args()
    RESULT.mkdir(exist_ok=True, parents=True)
    if opt.phase in HELD or opt.phase == "labels":
        os.environ["NP_LOG_OUTCOMES"] = "1"
    else:
        os.environ.pop("NP_LOG_OUTCOMES", None)
    todo = list(tasks(opt.phase))
    data = []
    print(opt.phase, len(todo), flush=True)
    with ThreadPoolExecutor(opt.jobs) as pool:
        pending = {
            pool.submit(
                run,
                job,
                "lists_" + ("later" if opt.phase == "check" else opt.phase),
                opt.summary_only,
            ): (s, d)
            for s, d, job in todo
        }
        for f in as_completed(pending):
            r = f.result()
            r["seed"], r["placement"] = pending[f]
            data.append(r)
            print(
                len(data),
                len(todo),
                r["arm"],
                r["window"],
                r["seed"],
                round(r["ipc"], 5),
                r.get("learned_list_children", 0),
                flush=True,
            )
    data.sort(key=lambda r: (r["arm"], r["seed"], r["window"]))
    write(RESULT / (opt.phase + ".csv"), data)
    if opt.phase == "early":
        ranking = rank(data)
        write(RESULT / "ranking.csv", ranking)
        arm = ranking[0]["arm"]
        chosen = {"arm": arm, "config": GRID[arm], "seed": SEEDS[0]}
        content = json.dumps(chosen, indent=2) + "\n"
        if SELECTED.exists() and json.loads(SELECTED.read_text()) != json.loads(content):
            raise ValueError("early rerun disagrees with the locked settings")
        SELECTED.write_text(content)
        print(content)
    elif opt.phase == "price":
        decide()
    elif opt.phase == "placement":
        pick = json.loads(POLICY.read_text())["config"]
        ranking = rank(data, {name.lower(): pick for name in PLACES})
        write(RESULT / "destinations.csv", ranking)
        freeze(RESULT / "destination.json", {"arm": ranking[0]["arm"], "seed": SEEDS[0]})


if __name__ == "__main__":
    main()
