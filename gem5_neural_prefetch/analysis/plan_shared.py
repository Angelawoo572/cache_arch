"""Recompute discovery with the original admission gate holding first priority."""

import csv
import io
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

from plan_io import (
    EARLY,
    FROZEN,
    LATER,
    OUT,
    RAW,
    SEEDS,
    WINDOWS,
    compile_source,
    write,
)


def shared():
    compile_source("discover_replay")
    d = OUT / "b"
    p = json.loads((d / "policy.json").read_text())
    h = json.loads((d / "encoder.json").read_text())["history"]
    beta, n = p["beta_code"], p["support"]

    def jobs(w):
        for s in SEEDS:
            head = d / f"full_{s}.txt"
            yield (f"joint_{s}", head, h, beta, n, 32, 1)
            yield (f"blind_{s}", d / f"omit_{w.split('_')[1]}_{s}.txt", h, beta, n, 32, 1)
            yield (f"query_{s}", head, h, 0, n, 32, 1)
        yield ("memory", "-", h, beta, n, 32, 1)

    def run(w):
        c = WINDOWS[w]
        cmd = [
            RAW / "discover_replay",
            w,
            c["period"],
            c["enable_tick"],
            0,
            FROZEN["gate"]["query_ii"],
        ]
        config = "".join(" ".join(map(str, j)) + "\n" for j in jobs(w))
        res = subprocess.run(
            list(map(str, cmd)), input=config, capture_output=True, text=True, check=True
        )
        print(w, flush=True)
        return [dict(window=w, **r) for r in csv.DictReader(io.StringIO(res.stdout))]

    with ThreadPoolExecutor(8) as pool:
        write("share", [r for a in pool.map(run, EARLY + LATER) for r in a])


if __name__ == "__main__":
    shared()
