"""Issue both legs of a pointer plan alongside the frozen gate and the compact A rule."""

import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from statistics import mean

from address_data import EARLY, FROZEN, LATER
from distance_report import data, split
from rebook import submit
from root_probe import DATA, OUT, TASKS, program, write


def settings():
    p = json.loads((OUT.parent / "feedback/policy.json").read_text())
    chosen = next(
        r for r in data("capacity_choice") if r["model"] == "delay_2" and int(r["selected"])
    )
    with (OUT / "root_distance.csv").open() as f:
        d = next(int(r["distance"]) for r in csv.DictReader(f) if int(r["selected"]))
    z = p["spec"]
    return [
        z["bins"],
        z["width"],
        z["step"],
        chosen["variant"],
        z["decay"],
        FROZEN["state"]["slots"],
        FROZEN["horizon"],
        p["rule_cut"],
        2,
        d,
    ]


def scenarios(d, selected=None):
    options = [("sweep", d, step, n, 0) for step, n in product((1, 2, 4, 8), (0, 1, 4, 8))]
    if selected:
        options = [
            ("return", 0, 1, 0, 0),
            ("gated", d, 1, 0, 1),
            ("unmerged", d, 1, 0, 0),
            ("chosen", d, selected["stride"], selected["entries"], 0),
        ]
    for name, distance, step, n, gate in options:
        for service in (0, 128) if distance else (0,):
            for latency in (2, 8, 16, 32):
                yield {
                    "mode": name,
                    "distance": distance,
                    "stride": step,
                    "entries": n,
                    "gate": gate,
                    "latency": latency,
                    "service": service,
                }


def run(stage, wins, selected=None):
    params = settings()
    jobs = {f"p{i}": v for i, v in enumerate(scenarios(params[-1], selected))}
    jobs["base"] = {
        "mode": "base",
        "distance": 0,
        "stride": 0,
        "entries": 0,
        "gate": 0,
        "latency": 0,
        "service": 0,
    }
    commands = [params + ["rule", "-", 0, 0, 1]] + [
        [key, *list(case.values())[1:], 3] for key, case in jobs.items() if key != "base"
    ]
    refs = {
        r["window"]: r
        for r in data("capacity_" + stage)
        if r["model"] == "delay_2" and r["variant"] == params[3]
    }

    def window(w):
        out = submit("../relation/root_replay", w, commands, dev=stage == "dev")
        assert len(out) == len(jobs)
        for r in out:
            assert int(r["base"]) == int(refs[w]["hit"]), (w, r["base"], refs[w]["hit"])
            assert (
                int(r["net"]) == int(r["hit"]) - int(r["base"]) == int(r["gained"]) - int(r["lost"])
            )
            assert int(r["matches"]) >= int(r["unique_b"]) >= int(r["fresh_b"])
        print(w, len(jobs), flush=True)
        return [dict(**jobs[r["key"]], **r) for r in out]

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [
            r for part in pool.map(window, [w for w in wins if program(w) in TASKS]) for r in part
        ]
    write("shared_" + stage, rows)
    sums = []
    for key, part in split(rows, lambda r: r["key"]).items():
        record = dict(**jobs[key])
        for k in part[0]:
            if k in record or k in ("key", "window"):
                continue
            f = max if k == "peak" else sum
            record[k] = f(int(r[k]) for r in part)
        sums.append(record)
    write("totals_" + stage, sums)
    return sums


def choose(rows):
    groups = split([r for r in rows if r["mode"] == "sweep"], lambda r: (r["stride"], r["entries"]))
    choices = []
    for (step, n), part in groups.items():
        assert len(part) == 8
        choices.append(
            {
                "stride": step,
                "entries": n,
                "net": mean(r["net"] for r in part),
                "ticks": mean(r["ticks"] for r in part),
                "requests": mean(r["roots"] + r["children"] for r in part),
                "minimum": min(r["net"] for r in part),
                "selected": 0,
            }
        )
    best = max(choices, key=lambda r: (r["net"], r["ticks"], -r["requests"], -r["entries"]))
    best["selected"] = 1
    write("shared_choice", choices)
    print("Best active plan on early suffix", best, flush=True)
    return best


if __name__ == "__main__":
    subprocess.run(
        [
            "c++",
            "-O3",
            "-std=c++17",
            "-march=native",
            "-Wall",
            "-Werror",
            "-Wextra",
            "analysis/root_replay.cc",
            "-o",
            DATA / "root_replay",
        ],
        check=True,
    )
    selection = choose(run("dev", EARLY))
    run("later", LATER, selection)
    print("PASS")
