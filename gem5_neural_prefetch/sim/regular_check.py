"""Compare Fast, D32 and the frozen network on four regular streams."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import online_runs
from batch_slots import paced
from stream_trials import CONTROLS, WINDOWS, register
from transfer_results import check_window, observation
from transfer_trials import OUT, RAW, SEEDS, length, read, verify_design


def job(window, arm, seed):
    folder = RAW / "frozen" / str(seed) if seed else None
    j = online_runs.request(window, arm, *length(window), folder)
    if folder:
        (sig,) = [
            r["sha256"]
            for r in read(OUT / "descriptors.csv")
            if r["arm"] == arm and int(r["seed"]) == seed
        ]
        assert j["sha256"][str(folder / (arm + ".txt"))] == sig
        j["args"] += ["--ml-dest", "L2"]
    j.update(outcomes="head_wait_and_private", rob_and_fills=True, log_codec="zstd")
    return j


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--expand", nargs=2, metavar=("DONE_LOG", "WORKERS"))
    o = p.parse_args()
    verify_design()
    register()
    os.environ.update(NP_LOG_ROB="1", NP_LOG_OUTCOMES="1")
    # Obtain one fixed-policy comparison for every rate before repeating fits.
    keys = [
        (w, a, 0 if a in CONTROLS else SEEDS[0]) for w in WINDOWS for a in (*CONTROLS, "root_broad")
    ]
    keys.extend((w, "root_broad", s) for s in SEEDS[1:] for w in WINDOWS)
    rows = []

    def run(w, a, s):
        return online_runs.run(job(w, a, s), "stream_mix", o.summary_only)

    expand = (Path(o.expand[0]), int(o.expand[1])) if o.expand else None
    with ThreadPoolExecutor(max(o.jobs, expand[1] if expand else 0)) as pool:
        for (w, a, s), r in paced(pool, run, keys, o.jobs, priority=True, expand=expand):
            r.update(seed=s, placement="L2")
            rows.append(r)
            print(len(rows), len(keys), w, a, s, r["ipc"], flush=True)
    rows.sort(key=lambda r: (r["window"], r["arm"], r["seed"]))
    online_runs.write(OUT / "regular_runs.csv", rows)
    rows = read(OUT / "regular_runs.csv")
    audits = []
    results = []
    for w, rounds in WINDOWS.items():
        batch = [r for r in rows if r["window"] == w]
        checks = check_window(batch)
        audits.extend(checks)
        for r, c in zip(batch, checks, strict=True):
            assert r["run"].endswith(c["manifest"][:16])
            r.update(c)
        base = {r["arm"]: r for r in batch if r["arm"] in CONTROLS}
        for r in batch:
            m = observation(r, base["fast"], base["conventional"])
            results.append(dict(rounds=rounds, arm=r["arm"], seed=r["seed"], **m))
    assert len({r["manifest"] for r in audits}) == len(keys)
    online_runs.write(OUT / "regular_audit.csv", audits)
    online_runs.write(OUT / "regular_results.csv", results)


if __name__ == "__main__":
    main()
