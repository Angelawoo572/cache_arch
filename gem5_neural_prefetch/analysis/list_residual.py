"""Score the local path on needs left by Fast and the two-output B policy.

These paired later outcomes are for reporting only. They are an eligibility
mask for demand targets, not a label for an arbitrary earlier trigger.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from brain_coverage import DATA, OUT, rows, source, write
from brain_overlap import live
from list_results import exact, group, means
from list_trials import RESULT, SEEDS
from online_runs import windows


def gap(y):
    return (y == 1) | (y == 2)


def eligible(fast, linked):
    # Class 3 includes ordinary hits. The absence of a prefetch mark alone
    # is insufficient evidence that the load needed help.
    return gap(fast) & gap(linked)


def masks(fast, linked, joint):
    target = eligible(fast, linked)
    hit = joint == 0
    return {
        "fast_gaps": gap(fast),
        "linked_timely": gap(fast) & (linked == 0),
        "linked_other": gap(fast) & (linked == 3),
        "target": target,
        "late_target": target & (linked == 1),
        "miss_target": target & (linked == 2),
        "recovered": target & hit,
        "recovered_late": target & hit & (linked == 1),
        "recovered_miss": target & hit & (linked == 2),
        "still_late": target & (joint == 1),
        "still_missed": target & (joint == 2),
        "now_other": target & (joint == 3),
        "lost_linked": gap(fast) & (linked == 0) & ~hit,
        "from_ordinary": gap(fast) & (linked == 3) & hit,
        "all_losses": (linked == 0) & ~hit,
        "all_gains": (linked != 0) & hit,
    }


def score(index, window):
    (reference,) = [r for r in rows(OUT / "coverage_audit.csv") if r["window"] == window]
    ref = source(window, int(reference["loads"]))
    archive = np.fromfile(DATA / f"{window}.u8", "u1")
    cohort = (archive & 32) != 0
    fast = archive[cohort] & 3
    assert gap(fast).sum() == int(reference["reference_residual"])
    ticks = ref[cohort, 8]
    cases = []
    for seed in SEEDS:
        control, active = [index[a, str(seed), window] for a in ("toggle_a", "l2")]
        linked, joint = live(control, ref)[cohort], live(active, ref)[cohort]
        measured = masks(fast, linked, joint)
        row = {"window": window, "seed": seed}
        for name, mask in measured.items():
            row[name] = int(mask.sum())
            row[name + "_cycles"] = int(ticks[mask].sum()) / int(control["period"])
        assert row["target"] == row["fast_gaps"] - row["linked_timely"] - row["linked_other"]
        assert row["target"] == sum(
            row[k] for k in ("recovered", "still_late", "still_missed", "now_other")
        )
        cases.append(row)
    print(window, len(cases), flush=True)
    return cases


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    index = exact(rows(RESULT / "later.csv"))
    coverage = exact(rows(RESULT / "coverage.csv"))
    with ProcessPoolExecutor(args.jobs) as pool:
        detail = [r for batch in pool.map(partial(score, index), windows()) for r in batch]
    for r in detail:
        full, linked = [coverage[a, str(r["seed"]), r["window"]] for a in ("l2", "toggle_a")]
        assert r["all_gains"] - r["all_losses"] == int(full["timely"]) - int(linked["timely"])
        assert r["recovered"] - r["lost_linked"] + r["from_ordinary"] == int(
            full["gained_from_residual"]
        ) - int(linked["gained_from_residual"])
    values = list(detail[0])[2:]
    for (s,), items in group(detail, "seed").items():
        detail.append({"window": "all", "seed": s, **{k: sum(x[k] for x in items) for k in values}})
    for row in detail:
        for suffix in ("", "_cycles"):
            k = "recovery_pct" + suffix
            row[k] = (
                100 * row["recovered" + suffix] / row["target" + suffix]
                if row["target" + suffix]
                else ""
            )
    summary = list(means(detail, ["window"], list(detail[0])[2:]))
    write(RESULT / "residual_by_seed.csv", detail)
    write(RESULT / "residual.csv", summary)
    for r in summary:
        print(
            r["window"],
            *(
                round(r[k], 3)
                for k in (
                    "target",
                    "recovered",
                    "lost_linked",
                    "all_gains",
                    "all_losses",
                    "recovery_pct",
                )
            ),
        )


if __name__ == "__main__":
    main()
