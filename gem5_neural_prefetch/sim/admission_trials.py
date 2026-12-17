"""Compare neural root cutoffs against rules on intact early graph windows."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from statistics import geometric_mean

from batch_slots import paced
from dual_data import EARLY, SEEDS
from dual_trials import OUT as DUAL
from dual_trials import build
from group_trials import read, run, write

OUT = DUAL.parent / "admission"


def options():
    prices = json.loads((DUAL / "root_prices.json").read_text())
    return {
        "root_broad": {"price": prices["broad"]},
        "rules": {"rules": True},
    }


def trial(phase, window, arm, seed, summary=False):
    job = build(phase, window, seed, arm, options()[arm])
    job["log_codec"] = "zstd"
    row = run(job, "admission_" + phase, summary)
    row.update(seed=seed, placement="L2")
    return row


def compare(rows):
    db = {(r["arm"], r["window"]): r for r in rows}
    assert len(db) == len(options()) * len(EARLY)
    for r in read(DUAL / "early.csv"):
        if r["arm"] in ("control", "exposed_gate"):
            db[r["arm"], r["window"]] = r
    rows = []
    for arm in sorted({a for a, w in db}):
        pairs = [(db[arm, w], db["rules", w]) for w in EARLY]

        def ratio(k):
            return geometric_mean(float(a[k]) / float(b[k]) for a, b in pairs)

        rows.append(
            {
                "arm": arm,
                "windows": len(pairs),
                "wins": sum(float(a["ipc"]) > float(b["ipc"]) for a, b in pairs),
                "ipc_vs_rules": 100 * (ratio("ipc") - 1),
                "dram_vs_rules": 100 * (ratio("dram_bytes_per_ki") - 1),
                "macs": sum(int(a.get("learned_macs") or 0) for a, b in pairs),
            }
        )
    rows.sort(key=lambda r: (-r["ipc_vs_rules"], r["dram_vs_rules"]))
    write(OUT / "early_rank.csv", rows)
    print(*rows, sep="\n", flush=True)


def audit_early():
    """Replay the decoder study's per-load audits without launching simulations."""
    from dual_results import audit

    records = read(OUT / "early.csv")
    assert len(records) == len(options()) * len(EARLY)
    assert {(r["arm"], r["window"], int(r["seed"])) for r in records} == {
        (a, w, SEEDS[0]) for a in options() for w in EARLY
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
    keys = [("early", w, a, SEEDS[0], o.summary_only) for a in options() for w in EARLY]
    rows = []
    print("early", len(keys), flush=True)
    with ThreadPoolExecutor(o.jobs) as pool:
        for (_, w, a, s, _), r in paced(pool, trial, keys, o.jobs):
            rows.append(r)
            print(len(rows), len(keys), w, s, a, r["ipc"], flush=True)
    rows.sort(key=lambda r: (r["arm"], r["seed"], r["window"]))
    write(OUT / "early.csv", rows)
    compare(rows)


if __name__ == "__main__":
    main()
