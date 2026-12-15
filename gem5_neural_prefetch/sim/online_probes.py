"""Follow-ups on the two algorithms where root reach dominated offline."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from online_runs import CONFIGS, RAW, REPORT, request, run, windows, write

SEEDS = json.loads((REPORT.parent / "routing/selection.json").read_text())["seeds"]


def tasks():
    for i, seed in enumerate(SEEDS):
        base = CONFIGS if i == 0 else CONFIGS / str(seed)
        for name in windows():
            if name.split("_")[1] not in ("bfs", "cc"):
                continue
            for arm in ("b_delta", "b_open", "block_a"):
                yield seed, request(name, arm, 250000, 1000000, base / "probe")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    rows = []
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = {
            pool.submit(run, job, "probe_" + str(s), args.summary_only): s for s, job in tasks()
        }
        for f in as_completed(futures):
            r = f.result()
            print(futures[f], r["window"], r["arm"], r["ipc"], flush=True)
            rows.append({"seed": futures[f], **r})
    rows.sort(key=lambda r: (r["seed"], r["window"], r["arm"]))
    write(RAW / "online/probes.csv", rows)


if __name__ == "__main__":
    main()
