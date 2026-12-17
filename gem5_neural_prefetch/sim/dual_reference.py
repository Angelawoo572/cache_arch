"""Capture early Fast ROB supervision without any learned requests."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from brain_coverage import DATA, source
from group_audit import verify
from group_rob import observe
from group_trials import OUT, prepare, run, windows, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    os.environ.update(NP_LOG_ROB="1", NP_LOG_OUTCOMES="1")
    outputs = []
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = [
            pool.submit(
                run, prepare("early_rob", "fast", 0, w.split("__")[0] + "__o0"), "groups_early_rob"
            )
            for w in windows()
        ]
        for f in as_completed(jobs):
            r = f.result()
            r.update(seed=0, placement="L2")
            print(r["window"], r["cycles"], r["rob_pending"], flush=True)
            outputs.append(r)
    outputs.sort(key=lambda r: r["window"])
    stamps = []
    for row in outputs:
        record = {k: str(v) for k, v in row.items()}
        stamp = verify(record)
        w = row["window"]
        item = observe(record, source(w, int(row["load_commits"])))
        expected = np.fromfile(DATA / (w + ".u8"), "u1") & 3
        mismatches = np.flatnonzero(item["y"] != expected)
        stamp["archived_outcome_differences"] = len(mismatches)
        stamp["last_difference"] = int(mismatches.max()) if len(mismatches) else ""
        stamps.append(stamp)
        print("checked", w, len(mismatches), flush=True)
    write(OUT / "early_rob.csv", outputs)
    write(OUT / "early_rob_audit.csv", stamps)


if __name__ == "__main__":
    main()
