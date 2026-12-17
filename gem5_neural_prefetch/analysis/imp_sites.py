"""Which load PCs account for changes in timely coverage and ROB stalls vs IMP?"""

import argparse

import numpy as np
from brain_overlap import live
from brain_results import means
from group_trials import SEEDS, read, write
from hold_design import stream
from imp_results import NEURAL, WINDOWS, reference
from imp_trials import DEFAULT, OUT
from list_results import exact
from route_audit import digest
from transfer_results import data


def pending(row):
    rob = stream(row, "rob_head", 8)
    assert digest(rob) == row["rob_sha256"]
    assert int(rob[:, 1].sum()) == int(row["rob_pending"])
    return rob[:, 1].astype("i8")


def compare(w, db, imp, checks):
    """Partition all stalls by PC. Restrict timely swaps to original L2 misses."""
    ref, original, _ = reference(w, db["fast", "0", w])
    pcs, idx = np.unique(ref[:, 0], return_inverse=True)
    idx = idx.ravel()

    def count(values=None):
        return np.bincount(idx, weights=values, minlength=len(pcs)).astype("i8")

    baseline = live(imp, ref)
    assert digest(baseline) == imp["outcome_sha256"]
    before = pending(imp)
    on_time = original & (baseline == 0)
    common = dict(
        loads=count(), original=count(original), imp_timely=count(on_time),
        imp_pending=count(before),
    )
    for arm in NEURAL:
        for seed in SEEDS:
            k = arm, str(seed), w
            trial = db[k]
            observed = live(trial, ref)
            assert digest(observed) == trial["outcome_sha256"]
            now = original & (observed == 0)
            after = pending(trial)
            gain = now & ~on_time
            loss = on_time & ~now
            fewer = before - after
            fields = dict(
                **common, timely=count(now), gained=count(gain), lost=count(loss),
                pending=count(after), fewer_pending=count(fewer),
                fewer_on_gains=count(fewer * gain), fewer_on_losses=count(fewer * loss),
            )
            fields["net"] = fields["gained"] - fields["lost"]
            assert np.array_equal(fields["timely"] - fields["imp_timely"], fields["net"])
            assert int(fields["timely"].sum()) == int(trial["timely"])
            for col in ("gained", "lost", "net"):
                assert fields[col].sum() == int(checks[k][col + "_vs_" + DEFAULT])
            assert fields["fewer_pending"].sum() == -int(checks[k]["pending_vs_" + DEFAULT])
            for j, pc in enumerate(pcs):
                yield dict(window=w, arm=arm, pc=hex(int(pc)), seed=seed,
                           **{name: int(values[j]) for name, values in fields.items()})
    print(w, len(pcs), "load PCs reconciled", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wide", action="store_true")
    wide = parser.parse_args().wide
    prefix = "wide_" if wide else ""
    runs = exact(read(OUT / ("buffer_runs.csv" if wide else "runs.csv")))
    stamps = exact(read(OUT / (prefix + "runs_audit.csv")))
    checks = exact(read(OUT / (prefix + "windows_by_seed.csv")))
    db = data()
    rows = []
    for w in WINDOWS:
        key = DEFAULT, "0", w
        imp = {**runs[key], **stamps[key]}
        assert imp["run"].endswith(imp["manifest"][:16])
        rows.extend(compare(w, db, imp, checks))
    summary = list(means(rows, ["window", "arm", "pc"], list(rows[0])[4:]))
    assert all(r["seeds"] == len(SEEDS) for r in summary)
    write(OUT / (prefix + "sites.csv"), summary)
    write(OUT / (prefix + "sites_by_seed.csv"), rows)


if __name__ == "__main__":
    main()
