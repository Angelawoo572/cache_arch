"""Collect signed labels without a fitted policy in the loop."""

import json
from concurrent.futures import ThreadPoolExecutor

from plan_io import EARLY, FROZEN, LATER, ROOT, compile_source, read, write
from rebook import submit


def collect():
    compile_source("plan_teach")
    a = json.loads((ROOT / "measurement/feedback/bank_choice.json").read_text())["spec"]
    task = [
        int(read("logging")[0]["index"]),
        FROZEN["state"]["slots"],
        FROZEN["horizon"],
        *[a[key] for key in ("bins", "width", "step", "depth", "decay")],
    ]

    def run(w):
        row = submit("../plan/plan_teach", w, [task], dev=w in EARLY)[0]
        print(row, flush=True)
        return row

    with ThreadPoolExecutor(8) as pool:
        write("routing_samples", pool.map(run, EARLY + LATER))


if __name__ == "__main__":
    collect()
