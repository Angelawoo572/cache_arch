"""Run both held-window matrices without leaving cores idle at the long-run tail."""

import argparse
import csv
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

from brain_runs import ROOT, SEEDS, tasks
from online_runs import run, write


def assignments():
    for phase, arms, seeds in [
        ("full", "joint", SEEDS),
        ("full", "closest,transfer,b_only", SEEDS),
        ("short", None, SEEDS),
    ]:
        for seed, job in tasks(phase, arms, seeds, None):
            yield phase, seed, job


def one(phase, seed, job, summary):
    if phase == "full":
        os.environ["NP_LOG_OUTCOMES"] = "1"
    else:
        os.environ.pop("NP_LOG_OUTCOMES", None)
    result = run(job, "brain_" + phase, summary)
    result["seed"] = seed
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--summary-only", action="store_true")
    opt = p.parse_args()
    if not (ROOT / "finalists.csv").exists() and not opt.summary_only:
        subprocess.run(
            [sys.executable, "sim/brain_runs.py", "tune", "--jobs", str(opt.jobs)], check=True
        )
    todo = list(assignments())
    counts = Counter(t[0] for t in todo)
    print(counts, flush=True)
    data = {k: [] for k in counts}
    with ProcessPoolExecutor(max_workers=opt.jobs) as pool:
        jobs = {pool.submit(one, *item, opt.summary_only): item[0] for item in todo}
        for f in as_completed(jobs):
            phase = jobs[f]
            result = f.result()
            rows = data[phase]
            rows.append(result)
            print(
                phase,
                len(rows),
                counts[phase],
                result["window"],
                result["arm"],
                result["seed"],
                round(result["ipc"], 6),
                flush=True,
            )
            if len(rows) == counts[phase]:
                rows.sort(key=lambda r: (r["arm"], r["seed"], r["window"]))
                if phase == "full":
                    with (ROOT / "audit.csv").open() as stream:
                        audit = list(csv.DictReader(stream))
                    assert len(audit) == 8 and all(r["arm"] == "fast" for r in audit)
                    rows += audit
                write(ROOT / (phase + ".csv"), rows)


if __name__ == "__main__":
    main()
