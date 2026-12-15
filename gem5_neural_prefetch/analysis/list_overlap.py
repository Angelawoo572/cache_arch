"""Compare four matched L2 configurations on the same committed loads.

The fixed weight is Fast's observed wait for data at the head of the ROB.
This is an offline measure of exposure. It is never an input to the model.
"""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from brain_coverage import DATA, OUT, rows, source, write
from brain_overlap import STORE, live, verify_mask
from list_results import exact, group, means
from list_trials import RESULT, SEEDS
from online_runs import windows

ARMS = ("retained", "one_line", "toggle_a", "l2")


def masks(fast_gap, base, a, b, ab, d32):
    """Distinguish useful additions to the one-output baseline from interaction."""
    open_gap = fast_gap & ~base
    return {
        "fast_gap": fast_gap,
        "baseline_gap": open_gap,
        "a_only": open_gap & a & ~b,
        "extra_b_only": open_gap & ~a & b,
        "either": open_gap & a & b,
        "joint_only": open_gap & ~a & ~b & ab,
        "no_timely": open_gap & ~a & ~b & ~ab,
        "not_retained_together": open_gap & (a | b) & ~ab,
        "a_adds_over_list": fast_gap & ~b & ab,
        "a_loses_over_list": fast_gap & b & ~ab,
        "list_adds_over_a": fast_gap & ~a & ab,
        "list_loses_over_a": fast_gap & a & ~ab,
        "new_only_vs_d32": fast_gap & ab & ~d32,
        "d32_only_vs_new": fast_gap & ~ab & d32,
        "both_vs_d32": fast_gap & ab & d32,
        "neither_vs_d32": fast_gap & ~ab & ~d32,
    }


def score(index, window):
    (audit,) = [r for r in rows(OUT / "overlap_audit.csv") if r["window"] == window]
    ref = source(window, int(audit["loads"]))
    d32 = np.fromfile(STORE / f"{window}.u8", "u1")
    assert hashlib.sha256(d32).hexdigest() == audit["sha256"]
    original = verify_mask(ref[:, 9], d32)
    fast = np.fromfile(DATA / f"{window}.u8", "u1") & 3
    gap = original & ((fast == 1) | (fast == 2))
    # Keep the audited inclusive first-use definition used throughout the
    # study. Training feedback labels a merge only at the first matching use.
    (control,) = [r for r in rows(OUT / "coverage_audit.csv") if r["window"] == window]
    assert gap.sum() == int(control["reference_residual"])
    feedback_gap = original & ((ref[:, 9] & 3) != 0)
    difference = int(np.count_nonzero(gap != feedback_gap))
    ticks = ref[:, 8].copy()
    out = []
    for seed in SEEDS:
        records = [index[a, str(seed), window] for a in ARMS]
        period = int(records[0]["period"])
        y = [live(row, ref) == 0 for row in records]
        cases = masks(gap, *y, d32 == 0)
        record = {"window": window, "seed": seed, "feedback_disagreements": difference}
        for name, mask in cases.items():
            record[name] = int(mask.sum())
            record[name + "_cycles"] = int(ticks[mask].sum()) / period
        assert (
            sum(record[k] for k in ("a_only", "extra_b_only", "either", "joint_only", "no_timely"))
            == record["baseline_gap"]
        )
        assert (
            sum(
                record[k]
                for k in ("new_only_vs_d32", "d32_only_vs_new", "both_vs_d32", "neither_vs_d32")
            )
            == record["fast_gap"]
        )
        out.append(record)
    print(window, len(out), flush=True)
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    index = exact(rows(RESULT / "later.csv") + rows(RESULT / "ablation.csv"))
    with ProcessPoolExecutor(args.jobs) as pool:
        detail = [r for batch in pool.map(partial(score, index), windows()) for r in batch]
    values = list(detail[0])[2:]
    for (s,), items in group(detail, "seed").items():
        detail.append({"window": "all", "seed": s, **{k: sum(r[k] for r in items) for k in values}})
    summary = list(means(detail, ["window"], values))
    write(RESULT / "overlap_by_seed.csv", detail)
    write(RESULT / "overlap.csv", summary)


if __name__ == "__main__":
    main()
