"""Paired schedules and a direct minimum-displacement control."""

import csv
import json

from plan_io import LATER, OUT, RAW, SEEDS, compile_source, write
from plan_run import execute
from plan_test import tests


def main():
    lock = json.loads((OUT / "lock.json").read_text())
    tasks = tests(lock)
    controls = {k: tasks[k] for k in ("pf", "joint", "A_only", "B_only", "routed")}
    controls["minimum"] = dict(**tasks["joint"], b="minimum")
    compile_source("plan_audit")
    execute("paired", controls, LATER, SEEDS, 10, False, True)
    rows = []
    for w in LATER:
        for s in SEEDS:
            with (RAW / w / f"attribution_{s}.csv").open() as f:
                rows.extend(dict(window=w, seed=s, **r) for r in csv.DictReader(f))
    write("load_pairs", rows)


if __name__ == "__main__":
    main()
