"""Plan symmetric load readiness tests from unperturbed executions.

Never give outcome, service advantage or group membership to a predictor.
The backend apparatus only gets a load ordinal, PC, VA and a nonnegative delay.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import live
from group_audit import check_by_window, verify
from group_trials import STUDY, read, write
from hold_trials import (
    CONTROL,
    LEARNED,
    OUT,
    REPLICA,
    SEEDS,
    archive,
    job,
    keys,
    one,
    records,
    plan,
    windows,
)
from list_results import exact
from route_audit import digest
from trace_io import read_trace


def stream(r, name, cols):
    path = STUDY / r["run"] / ("m5out/" + name + ".bin")
    return read_trace(path, "<u4").reshape(int(r["load_commits"]), cols)


def eligible(r):
    data = stream(r, "hold", 4)
    ok = (data[:, 3] & 7) == 7
    return data[:, 0].astype("i8"), ok


def audit(r):
    obs = r["case"] == "observe"
    ref = None
    if REPLICA:
        from restore_inputs import reference

        ref, _ = reference(r["window"])
        trial = json.loads((STUDY / r["run"] / "complete.json").read_text())
        assert trial == job(r["model"], r["seed"], r["window"], r["case"]), r["run"]
    checks = verify(r, reproduce=False, reference=ref)
    data = stream(r, "hold", 4)

    def val(k):
        return int(r["hold_" + k])

    def has(bit):
        return (data[:, 3] & bit) != 0

    assert len(data) == val("loads") and int(data[:, 3].max()) <= 31
    for bit, k in ((1, "data"), (2, "writebacks"), (4, "issued"), (8, "planned"), (16, "applied")):
        assert has(bit).sum() == val(k)
    assert val("applied") + val("missed") + val("zero") == val("planned")
    assert val("applied") + val("squashed") + val("pending") == val("scheduled")
    assert val("applied") <= val("released") <= val("scheduled")
    assert val("identity_errors") == 0 and val("planned_cycles") == val("applied_cycles") + val(
        "missed_cycles"
    )
    assert int(data[:, 2].sum()) == val("applied_cycles")
    treated = has(16)
    assert (data[treated, 1] >= data[treated, 0].astype("u8") + data[treated, 2]).all()
    if obs:
        assert not val("scheduled") and not val("planned")
        if REPLICA:
            # Only require identical work across hosts. Compare the dynamic
            # stream against this host's NoPF, and publish timing differences.
            base, prev = records(r["arm"])[r["seed"], r["window"]]
            for k in ("period", "warmup", "roi_insts", "load_commits"):
                assert int(base[k]) == int(r[k]), k
            checks["original_cycles"] = base["cycles"]
            checks["cycle_difference"] = float(r["cycles"]) - float(base["cycles"])
            for k in ("wait_sha256", "rob_sha256", "outcome_sha256", "demand_sha256", "fills_sha256"):
                checks["same_" + k] = int(checks[k] == prev[k])
        else:
            base, prev, original = archive(r["arm"], r["seed"], r["window"])
            trial = json.loads((STUDY / r["run"] / "complete.json").read_text())
            assert trial["hold"] == "observe"
            assert trial["args"] == original["args"] and trial["sha256"] == original["sha256"]
            for k in (
                "period",
                "warmup",
                "roi_insts",
                "online_ticks",
                "load_commits",
                "load_wait_ticks",
                "dram_bytes",
                "issued_btu",
                "used_btu",
                "rob_zero",
                "rob_pending",
            ):
                assert int(base[k]) == int(r[k]), (k, base["run"], r["run"])
            for k in ("wait_sha256", "rob_sha256", "outcome_sha256", "demand_sha256", "fills_sha256"):
                assert prev[k] == checks[k], (k, r["run"])
        checks.update(archived_execution=base["run"], archived_manifest=prev["manifest"])
    else:
        path = plan(r["model"], r["seed"], r["window"], r["case"])
        targets = np.fromfile(path, "<u8").reshape(-1, 4)
        idx = targets[:, 0].astype("i8")
        assert np.array_equal(idx, np.flatnonzero(has(8)))
        if ref is None:
            ref = source(r["window"], len(data))
        assert np.array_equal(ref[idx, :2], targets[:, 1:3])
        dose = targets[:, 3]
        assert np.array_equal(data[idx, 2], dose * treated[idx])
        missed = (dose > 0) & ~treated[idx]
        assert val("missed") == int(missed.sum())
        assert val("missed_cycles") == int(dose[missed].sum())
        assert val("planned_cycles") == int(dose.sum())
    checks.update(model=r["model"], case=r["case"], hold_sha256=digest(data))
    print("checked", r["model"], r["seed"], r["window"], r["case"], flush=True)
    return checks


def matched(ids, pc, service, advantage, exposed):
    """Pair on window, PC, binary magnitude of service and service advantage."""
    if not len(ids):
        return ids, ids, ids

    def group(v):
        return np.floor(np.log2(np.maximum(1, v[ids]))).astype("i8")

    keys = (pc[ids], group(service), group(advantage))
    order = np.lexsort((ids, *keys[::-1]))
    ordered = ids[order]
    changed = np.zeros(len(ids) - 1, bool)
    for v in keys:
        changed |= np.diff(v[order]) != 0
    high, low = [], []
    for part in np.split(ordered, np.flatnonzero(changed) + 1):
        left, right = part[exposed[part]], part[~exposed[part]]
        n = min(len(left), len(right))
        if not n:
            continue

        # Sample uniformly over the whole ordinal range of each side.
        def take(x):
            return x[((2 * np.arange(n) + 1) * len(x)) // (2 * n)]

        high.append(take(left))
        low.append(take(right))
    if not high:
        return ids[:0], ids[:0], ids[:0]
    left, right = np.concatenate(high), np.concatenate(low)
    assert np.array_equal(pc[left], pc[right])
    doses = np.minimum(advantage[left], advantage[right])
    return left, right, doses


def make(job):
    ml, fast, first = job
    w = ml["window"]
    model, s = ml["arm"], ml["seed"]
    n = int(ml["load_commits"])
    if REPLICA:
        from restore_inputs import reference

        ref, original = reference(w)
        f = live(fast, ref)
        gap = original & np.isin(f, [1, 2])
    else:
        ref = source(w, n)
        archive = np.fromfile(DATA / (w + ".u8"), "u1")
        gap = ((archive & 32) > 0) & np.isin(archive & 3, [1, 2])
        f = live(fast, ref)
    a = live(ml, ref)
    neither = gap & (a != 0) & (f != 0)
    msvc, mok = eligible(ml)
    fsvc, fok = eligible(fast)
    mr = stream(ml, "rob_head", 8)[:, 1]
    fr = stream(fast, "rob_head", 8)[:, 1]
    valid = neither & mok & fok
    adv = fsvc - msvc
    up = np.flatnonzero(valid & (adv > 0))
    down = np.flatnonzero(valid & (adv < 0))
    out = []

    def add(case, ids, doses):
        path = plan(model, s, w, case)
        path.parent.mkdir(exist_ok=True, parents=True)
        order = np.argsort(ids)
        targets = np.empty((len(ids), 4), "<u8")
        targets[:, 0] = ids[order]
        targets[:, 1:3] = ref[targets[:, 0], :2]
        targets[:, 3] = doses[order]
        assert (np.diff(targets[:, 0].astype("i8")) > 0).all() and (targets[:, 3] > 0).all()
        h = digest(targets)
        if path.exists():
            assert digest(path.read_bytes()) == h
        else:
            targets.tofile(path)
        out.append(
            {
                "model": model,
                "seed": s,
                "window": w,
                "case": case,
                "neither": int(neither.sum()),
                "observed": int(valid.sum()),
                "targets": len(ids),
                "cycles": int(doses.sum()),
                "total_ml_pending": int(mr[neither].sum()),
                "total_fast_pending": int(fr[neither].sum()),
                "ml_pending": int(mr[ids].sum()),
                "fast_pending": int(fr[ids].sum()),
                "ml_cache_cycles": int(msvc[ids].sum()),
                "fast_cache_cycles": int(fsvc[ids].sum()),
                "strict_both_late_or_miss": int(
                    (np.isin(a[ids], [1, 2]) & np.isin(f[ids], [1, 2])).sum()
                ),
                "sha256": h,
            }
        )

    add("restore", up, adv[up])
    add("reverse", down, -adv[down])
    if first:
        left, right, doses = matched(up, ref[:, 0], msvc, adv, fr > 0)
        for k, idx in (("exposed", left), ("hidden", right)):
            add(k, idx, doses)
            add(k + "_one", idx, np.ones_like(idx))
    print("planned", model, s, w, len(up), len(down), flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("observe", "repeat"))
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--pilot", action="store_true")
    o = p.parse_args()
    phase = o.phase
    tag = phase + ("_pilot" if o.pilot else "")
    data = read(OUT / (tag + ".csv"))
    ws = windows()[:1] if o.pilot else windows()
    assert all(r["arm"] == r["model"] for r in data)
    assert {(r["model"], r["seed"], r["window"], r["case"]) for r in data} == {
        (a, str(s), w, c) for a, s, w, c in keys(phase) if w in ws
    }
    idx = exact(data)
    first = phase == "observe"
    if not first and REPLICA:
        # Reuse completed Fast runs while the first neural fit is still running.
        # Summary-only lookup refuses a different manifest or incomplete run.
        for w in ws:
            prior = one((CONTROL, 0, w, "observe"), summary=True)
            row = {k: str(v) for k, v in prior.items()}
            audit(row)
            idx[CONTROL, "0", w] = row
    elif not first:
        idx.update(exact(read(OUT / "observe.csv")))
    tasks = [
        (idx[a, str(s), w], idx[CONTROL, "0", w], first)
        for w in ws
        for a in LEARNED
        for s in (SEEDS[:1] if first else SEEDS[1:])
    ]
    with ProcessPoolExecutor(o.jobs) as pool:
        stamps = check_by_window(pool, audit, data)
        write(OUT / (tag + "_audit.csv"), stamps)
        rows = [r for batch in pool.map(make, tasks) for r in batch]
    write(OUT / (tag + "_plans.csv"), rows)


if __name__ == "__main__":
    main()
