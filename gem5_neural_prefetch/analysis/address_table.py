"""Run causal per-PC displacement controls on the frozen commit schedule.

H counts changes of virtual line, ignoring same-line repeats. Each packed
row holds H signed byte changes, a ceil(log2(H+1))-bit count, a signed sum
in [-64H,64H], an 8-bit prediction and a two-bit hysteresis counter. The
distance learns only when a commit reporting a conventional gap publishes.

Reuse the indicator's tags, FIFO, step logic and update timing. A shift row
with a forwarded rolling sum accepts one update each cycle. Read its learned
distance with the tag and allow a single cycle after gate decision for line
addition (II 1). Charge a pending row per update stage and one output byte
per query in flight. Logical storage and schedule estimates assume concurrent
state reads and forwarding. No MACs. No physical synthesis.
"""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from frozen_indicator import CACHE, RAW, SOURCE, inputs, load, verify

WORK = RAW / "address"


def cost(params, depth):
    state = params["state"]
    gate = params["gate"]
    row = 8 * depth + depth.bit_length() + 1 + (64 * depth).bit_length() + 8 + 2
    held = (gate["decision"] + gate["query_ii"] - 1) // gate["query_ii"]
    return {
        "bits": row * (state["slots"] + state["delay"]) + 8 * held,
        "cycles": 1,
        "ii": 1,
        "macs": 0,
    }


def run(row, *, key, state, depths):
    win = row["window"]
    for name, path in inputs(win).items():
        if name in ("anchors.bin", "signals.bin"):
            verify(path, row["input_sha256"][name])
    mask = CACHE / key / win / "gate.u8"
    verify(mask, row["output_sha256"]["gate.u8"])
    directory = WORK / win
    directory.mkdir(exist_ok=True)
    args = [
        WORK / "table",
        RAW / "m12" / win,
        mask,
        row["period"],
        state["slots"],
        state["shift"],
        state["delay"],
        state["fifo"],
        directory,
        *depths,
    ]
    size = int(subprocess.check_output(list(map(str, args)), text=True))
    assert all((directory / f"table{d}.bin").stat().st_size == size for d in depths)
    print(win, size, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--depth", type=int, nargs="+", default=[4, 16, 32])
    args = p.parse_args()
    params, key = load()
    for d in args.depth:
        print(d, cost(params, d))
    WORK.mkdir(exist_ok=True)
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(SOURCE / "address_table.cc"),
            "-o",
            str(WORK / "table"),
        ],
        check=True,
    )
    process = partial(run, key=key, state=params["state"], depths=args.depth)
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(process, params["windows"]))


if __name__ == "__main__":
    main()
