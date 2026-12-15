"""Refit cheaper proposals from the same early grid for shared-lane replay."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

from route_train import EARLY, SEEDS, Spec, fit, inputs, table, write


def main(jobs):
    inputs()
    previous = table("fits")
    names = sorted({w.split("_")[1] for w in EARLY})
    # Choose by validation score under a tighter initiation interval budget.
    frontier = {}
    for name, limit in [("compact", 3), ("small", 4)]:
        options = [r for r in table("search") if int(r["ii"]) <= limit]
        r = max(options, key=lambda r: float(r["objective"]))
        spec = Spec(r["layout"], int(r["hidden"]), float(r["rate"]))
        frontier[name] = spec, [int(r["epoch"])]
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("fork")) as pool:
        for name, (spec, epochs) in frontier.items():
            tasks = [(spec, seed, epochs, name, "") for seed in SEEDS]
            rows = [r for run in pool.map(fit, tasks) for r in run]
            for result in rows:
                assert any(all(str(result[k]) == v for k, v in orig.items()) for orig in previous)
            write(name, rows)
            print(name, "ready", flush=True)
        for name, (spec, epochs) in frontier.items():
            tasks = [
                (spec, seed, epochs, name + "_omit_" + program, program)
                for program in names
                for seed in SEEDS
            ]
            write(name + "_omit", (r for run in pool.map(fit, tasks) for r in run))
            print(name, "omission ready", flush=True)
    print("PASS", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=5)
    main(p.parse_args().jobs)
