"""Validate the broader neural root cutoff on intact early graph windows."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

from batch_slots import paced
from dual_data import EARLY, SEEDS
from dual_trials import OUT as DUAL
from dual_trials import build
from group_trials import read, run, write

OUT = DUAL.parent / "admission"

ARM = "root_broad"


def trial(window, summary=False):
    prices = json.loads((DUAL / "root_prices.json").read_text())
    seed = SEEDS[0]
    job = build("early", window, seed, ARM, {"price": prices["broad"]})
    job["log_codec"] = "zstd"
    row = run(job, "admission_early", summary)
    row.update(seed=seed, placement="L2")
    return row


def audit_early():
    """Replay the decoder study's per-load audits without launching simulations."""
    from dual_results import audit

    records = read(OUT / "early.csv")
    assert len(records) == len(EARLY)
    assert {(r["arm"], r["window"], int(r["seed"])) for r in records} == {
        (ARM, w, SEEDS[0]) for w in EARLY
    }
    checked = {}
    for r in sorted(records, key=lambda r: r["window"]):
        stamp, metrics = audit(r)
        assert r["run"].endswith(stamp["manifest"][:16])
        checked[r["run"]] = {**stamp, **metrics}
    assert len(checked) == len(records)
    write(OUT / "early_audit.csv", [checked[r["run"]] for r in records])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--audit", action="store_true")
    o = p.parse_args()
    if o.audit:
        return audit_early()
    os.environ.update(NP_LOG_ROB="1", NP_LOG_OUTCOMES="1")
    keys = [(w, o.summary_only) for w in EARLY]
    rows = []
    print("early", len(keys), flush=True)
    with ThreadPoolExecutor(o.jobs) as pool:
        for (w, _), r in paced(pool, trial, keys, o.jobs):
            rows.append(r)
            print(len(rows), len(keys), w, r["ipc"], flush=True)
    rows.sort(key=lambda r: (r["arm"], r["seed"], r["window"]))
    write(OUT / "early.csv", rows)


if __name__ == "__main__":
    main()
