"""Measure peak plan staging, including serial waiting and outstanding arithmetic."""

import json

from plan_io import LATER, OUT, SEEDS, compile_source, read
from plan_run import execute
from plan_test import tests


def main():
    cases = tests(json.loads((OUT / "lock.json").read_text()))
    keys = ["joint", "full", "routed", "B_query", "A_compact"]
    compile_source("plan_peak")
    execute("occupancy", {k: cases[k] for k in keys}, LATER, SEEDS, 10, False, peak=True)
    orig = {(r["window"], r["variant"], r["seed"]): r for r in read("later")}
    for r in read("occupancy"):
        del r["staged"]
        assert r == orig[r["window"], r["variant"], r["seed"]]


if __name__ == "__main__":
    main()
