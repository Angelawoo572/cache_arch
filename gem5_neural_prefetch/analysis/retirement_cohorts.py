"""Separate head-of-ROB stalls by the same retired load's prefetch outcome."""

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import live
from brain_results import group, means
from group_trials import read, write
from hold_design import stream
from hold_trials import CONTROL, LEARNED, OUT, REPLICA, SEEDS, archive, windows
from list_results import exact
from route_audit import digest

CATEGORIES = ("recovered", "both_late_or_miss", "other_unresolved", "lost", "outside")


def partition(original, fast, ml):
    """Split the entire execution. Outcome 3 has no late or miss classification."""
    gap = original & ((fast == 1) | (fast == 2))
    return np.select(
        [
            gap & (ml == 0),
            gap & ((ml == 1) | (ml == 2)),
            gap & (ml == 3),
            original & (fast == 0) & (ml != 0),
        ],
        range(4),
        default=4,
    )


def record(arm, seed, window):
    if not REPLICA:
        row, stamp, _ = archive(arm, seed, window)
        return row, stamp
    stage = "observe" if seed in (0, SEEDS[0]) else "repeat"
    key = arm, str(seed), window
    row = exact(read(OUT / (stage + ".csv")))[key]
    stamp = exact(read(OUT / (stage + "_audit.csv")))[key]
    assert row["run"].endswith(stamp["manifest"][:16])
    return row, stamp


def observation(arm, seed, window, ref):
    row, stamp = record(arm, seed, window)
    y = live(row, ref)
    rob = stream(row, "rob_head", 8)
    assert digest(y) == stamp["outcome_sha256"] and digest(rob) == stamp["rob_sha256"]
    assert int(rob[:, 1].sum()) == int(row["rob_pending"])
    return y, rob


def count(indices, weights=None):
    return np.bincount(indices, weights, minlength=len(CATEGORIES)).astype("i8")


def measure(window):
    (model,) = LEARNED
    if REPLICA:
        from restore_inputs import reference

        ref, original = reference(window)
    else:
        base, _ = record(CONTROL, 0, window)
        ref = source(window, int(base["load_commits"]))
        original = (ref[:, 9] & 32) != 0
    fast, head = observation(CONTROL, 0, window, ref)
    if not REPLICA:
        archived = np.fromfile(DATA / (window + ".u8"), "u1")
        assert np.array_equal(archived & 3, fast) and np.array_equal(archived & 32, ref[:, 9] & 32)

    # A producer with several consumers counts once. Zero denotes no predecessor.
    links = np.zeros(len(ref) + 1, bool)
    links[head[:, 4]] = True
    downstream = links[1:]
    for seed in SEEDS:
        ml, new = observation(model, seed, window, ref)
        idx = partition(original, fast, ml)
        before, after = head[:, 1], new[:, 1]
        diff = before.astype("i8") - after
        columns = dict(
            loads=count(idx),
            fast_pending=count(idx, before),
            ml_pending=count(idx, after),
            fewer_pending=count(idx, diff),
            downstream_loads=count(idx, downstream),
            downstream_fewer_pending=count(idx, diff * downstream),
        )
        assert columns["loads"].sum() == len(ref)
        for i, name in enumerate(CATEGORIES):
            values = {k: int(v[i]) for k, v in columns.items()}
            yield dict(seed=seed, window=window, cohort=name, **values)
        del new, after
    print(window, len(ref), flush=True)


def main():
    rows = [r for w in windows() for r in measure(w)]
    fields = list(rows[0])[3:]
    for (seed, name), subset in group(rows, "seed", "cohort").items():
        totals = {k: sum(r[k] for r in subset) for k in fields}
        rows.append(dict(seed=seed, window="all", cohort=name, **totals))
    checks = {
        (int(r["seed"]), r["window"]): int(r["pending"])
        for r in read(OUT / "accounting_by_seed.csv")
    }
    by_key = group(rows, "seed", "window")
    assert checks.keys() == by_key.keys()
    for k, cases in by_key.items():
        assert {r["cohort"] for r in cases} == set(CATEGORIES)
        assert sum(r["fewer_pending"] for r in cases) == checks[k]
    plans = read(OUT / "observe_plans.csv")
    if REPLICA:
        plans += read(OUT / "repeat_plans.csv")
    for p in plans:
        if p["case"] == "restore":
            cases = by_key[int(p["seed"]), p["window"]]
            subset = [r for r in cases if r["cohort"] in CATEGORIES[1:3]]
            assert sum(r["loads"] for r in subset) == int(p["neither"])
            for k in ("fast_pending", "ml_pending"):
                assert sum(r[k] for r in subset) == int(p["total_" + k])
    write(OUT / "cohorts_by_seed.csv", rows)
    write(OUT / "cohorts.csv", list(means(rows, ["window", "cohort"], fields)))


if __name__ == "__main__":
    main()
