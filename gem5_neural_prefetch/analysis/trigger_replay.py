"""Run M11 replay on Sacramento after trigger_extract and trigger_issuer."""

import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
REPORT = STUDY / "measurement/triggers"
RAW = STUDY / "raw/m11"


def read(name):
    with (REPORT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def run(args, row):
    win = row["window"]
    cfg = json.loads((REPORT / "design.json").read_text())
    params = [str(RAW / win), row["period"], row["enable_tick"]]
    if args.stage == "events":
        params += [cfg["horizon"], max(cfg["page_entries"]), max(cfg["outputs"]), *cfg["distances"]]
    else:
        params += [str(RAW / "options.txt")]
    subprocess.run([str(RAW / args.stage), *map(str, params)], check=True)
    print(args.stage, win, (RAW / win / "events.bin").stat().st_size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["events", "score"])
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--window", action="append")
    a = p.parse_args()
    rows = [r for r in read("extraction") if not a.window or r["window"] in a.window]
    if not rows:
        p.error("No matching window")
    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(lambda r: run(a, r), rows))
