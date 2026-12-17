"""Keep the one-line step and change work per load after the original stride pilot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import np_runs
import online_runs
from transfer_trials import ROOT, length

ROUNDS = (1, 4, 16, 64)
WINDOWS = {f"micro_mix_{n}__o0": n for n in ROUNDS}
CONTROLS = ("fast", "conventional")


def register():
    for w, rounds in WINDOWS.items():
        spec = {
            "binary": str(Path(ROOT.name) / "raw/workloads/micro/stream_mix"),
            "kind": "validation",
            "offsets": [0],
            "args": f"524288 {rounds}",
        }
        name = w.split("__")[0]
        np_runs.REGISTRY[name] = online_runs.REGISTRY[name] = spec


def reference(w):
    name = w.split("__")[0]
    if np_runs.report([np_runs.take_checkpoints(name, False)]):
        raise RuntimeError(name + " checkpoint")
    if np_runs.report([np_runs.run_arm(name, 0, "nopf", *length(w), True, False)]):
        raise RuntimeError(name + " NoPF")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    o = p.parse_args()
    register()
    with ThreadPoolExecutor(o.jobs) as pool:
        list(pool.map(reference, WINDOWS))


if __name__ == "__main__":
    main()
