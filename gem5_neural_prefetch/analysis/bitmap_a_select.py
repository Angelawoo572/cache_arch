"""Select a model on the dense early suffix, then freeze the full-run images."""

import argparse
import csv
import io
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from statistics import mean, stdev

from address_data import EARLY, FROZEN, LATER
from bitmap_a_data import OUT, WORK, build, read, save
from bitmap_a_fit import DEGREES, cap, export, screen
from rebook import args


def replay(rows, early, jobs):
    def evaluate(w):
        specs = [r for r in rows if r["omitted"] in ("full", w.split("_")[1])]
        tasks = []
        for i, r in enumerate(specs):
            path = (WORK / r["model"]) if early else r["model"]
            tasks.append(
                " ".join(
                    map(
                        str,
                        [
                            i,
                            path,
                            FROZEN["gate"]["query_ii"],
                            int(r["tag"] == "counts"),
                            int(r["tag"] in ("counts", "clamp", "paced")),
                            int(r["tag"] == "rerank"),
                            int(r["tag"] == "paced"),
                        ],
                    )
                )
            )
        result = subprocess.run(
            [WORK / "replay", *map(str, args(w, early))],
            input="\n".join(tasks) + "\n",
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
        values = []
        for m in csv.DictReader(io.StringIO(result.stdout)):
            row = specs[int(m.pop("key"))]
            values.append(
                dict(
                    window=w,
                    tag=row["tag"],
                    seed=row["seed"],
                    omitted=row["omitted"],
                    **{k: int(v) for k, v in m.items()},
                )
            )
        assert len(values) == len(tasks)
        print(w, len(tasks), flush=True)
        return values

    with ThreadPoolExecutor(jobs) as pool:
        return [r for ww in pool.map(evaluate, EARLY if early else LATER) for r in ww]


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["tag"]].append(r)
    for tag, rr in groups.items():
        seeds = {r["seed"] for r in rr}
        for scope in ("all", "no_pr"):
            part = [r for r in rr if scope == "all" or r["window"].split("_")[1] != "pr"]
            numbers = {
                k: [sum(r[k] for r in part if r["seed"] == seed) for seed in seeds]
                for k in part[0]
                if k not in ("tag", "window", "seed", "omitted")
            }
            avg = {k: mean(v) for k, v in numbers.items()}
            yield dict(
                tag=tag,
                scope=scope,
                seeds=len(seeds),
                **avg,
                net_sd=stdev(numbers["net"]) if len(seeds) > 1 else 0,
                proposal_fraction=avg["proposals"] / avg["candidates"],
                feasible=int(avg["proposals"] <= cap() * avg["candidates"]),
            )


def qualify(jobs):
    build("bitmap_a_replay", "replay")
    entries = read("shortlist")
    dev = replay(entries, True, jobs)
    save("dev", dev)
    results = list(summary(dev))
    save("calibration", results)
    eligible = [r for r in results if r["scope"] == "all" and r["feasible"]]

    def best(degrees):
        wins = [r for r in eligible if int(r["tag"][1]) in degrees]
        return max(wins, key=lambda r: (r["net"], r["net_ticks"], -r["proposals"]))["tag"]

    selected = best(DEGREES)
    print("early winner", selected, flush=True)
    selected_rows = []
    by_degree = []
    for d in DEGREES:
        tag = best((d,))
        for r in entries:
            if r["tag"] != tag:
                continue
            path = OUT / "models" / f"degree{d}_{r['seed']}.txt"
            export(r, path)
            by_degree.append({**r, "tag": f"degree{d}", "model": path})
            if tag == selected:
                full = OUT / "models" / f"full_{r['seed']}.txt"
                export(r, full)
                selected_rows.append({**r, "model": full})
    save("selected", selected_rows)
    save("degrees", by_degree)


def transfer(jobs):
    locked = read("selected")
    programs = sorted({w.split("_")[1] for w in EARLY})
    tasks = [
        (
            int(r["width"]),
            int(r["kernel"]),
            r["inputs"],
            r["label"],
            int(r["seed"]),
            program,
            [int(r["epoch"])],
            float(r["lr"]),
        )
        for r in locked
        for program in programs
    ]
    winners = []
    with ProcessPoolExecutor(jobs) as pool:
        for results in pool.map(screen, tasks):
            (r,) = [
                q
                for q in results
                if q["degree"] == int(locked[0]["degree"])
                and q["budget"] == float(locked[0]["budget"])
            ]
            path = OUT / "models" / f"omit_{r['omitted']}_{r['seed']}.txt"
            export(r, path)
            winners.append({**r, "tag": "omit", "model": path})
    save("omit", winners)


def report(jobs):
    build("bitmap_a_replay", "replay")
    locked = read("selected")
    tasks = read("degrees") + read("omit") + [{**locked[0], "tag": "counts", "seed": "0"}]
    tasks.append({**locked[0], "tag": "paced", "seed": "0"})
    tasks.extend([{**r, "tag": "rerank"} for r in locked])
    if int(locked[0]["degree"]) > 1:
        tasks.extend([{**r, "tag": "clamp"} for r in locked])
    late = replay(tasks, False, jobs)
    save("later", late)
    save("summary", list(summary(late)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("qualify", "transfer", "report"))
    ap.add_argument("--jobs", type=int, default=2)
    opt = ap.parse_args()
    {"qualify": qualify, "transfer": transfer, "report": report}[opt.phase](opt.jobs)
