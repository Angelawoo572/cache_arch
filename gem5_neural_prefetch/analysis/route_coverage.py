"""Pair each load across fixed-work executions and account for wait redistribution."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from brain_coverage import DATA, metrics, source
from brain_overlap import STORE, live, verify_mask
from list_results import exact, key
from route_trials import OUT, ROOT, STUDY, read, windows, write
from trace_io import read_trace

COHORTS = ("neither", "arm_only", "d32_only", "both", "outside")


def partition(gap, d32, arm, fast_ticks, d32_ticks, arm_ticks, period):
    # Keep the complement, since reducing stalls on one set can expose
    # stalls on an entirely different set of loads in an out-of-order CPU.
    code = np.where(gap, (d32 == 0).astype("u1") * 2 + (arm == 0), 4)
    counts = np.bincount(code, minlength=5)
    out = {}
    for i, k in enumerate(COHORTS):
        out[k] = int(counts[i])
    for name, t in zip(("fast", "d32", "arm"), (fast_ticks, d32_ticks, arm_ticks), strict=True):
        values = np.bincount(code, weights=t, minlength=5)
        assert values.sum() == t.sum()
        for i, k in enumerate(COHORTS):
            out[k + "_" + name + "_cycles"] = int(values[i]) / period
    return out


def delta(gap, before, y):
    kept = gap & (before == 0)
    open_gap = gap & ((before == 1) | (before == 2))
    return {
        "strict_open": int(open_gap.sum()),
        "strict_gain": int(np.count_nonzero(open_gap & (y == 0))),
        "added": int(np.count_nonzero(gap & (before != 0) & (y == 0))),
        "lost": int(np.count_nonzero(kept & (y != 0))),
    }


def timing(row, ref):
    t = read_trace(STUDY / row["run"] / "m5out/head_wait.bin", "<u8")
    assert len(t) == len(ref) and int(t.sum()) == int(row["load_wait_ticks"])
    return t


def breakdown(fast, y, original):
    mat = np.bincount(4 * fast[original] + y[original], minlength=16).reshape(4, 4)
    out = metrics(mat)
    out["original_misses"] = out.pop("count")
    return out


def score(index, phase, w):
    c = read(ROOT / "overlap_audit.csv")
    (audit,) = [r for r in c if r["window"] == w]
    ref = source(w, int(audit["loads"]))
    fastrow = index["fast", "0", w]
    drow = index["conventional", "0", w]
    period = int(fastrow["period"])
    f, d = live(fastrow, ref), live(drow, ref)
    archive = np.fromfile(DATA / (w + ".u8"), "u1")
    original = verify_mask(ref[:, 9], d)
    assert np.array_equal(f, archive & 3) and np.array_equal(original, (archive & 32) != 0)
    d_archive = np.fromfile(STORE / (w + ".u8"), "u1")
    assert hashlib.sha256(d_archive).hexdigest() == audit["sha256"]
    # Outside the fixed NoPF cohort a warmup-boundary demand can be
    # unmarked in one logger. Record differences and require exact cohort
    # and first-use agreement. Use the live stream for every execution.
    changed_d32 = np.flatnonzero(d != d_archive)
    assert not original[changed_d32].any()
    assert np.array_equal(d == 0, d_archive == 0)
    for i in changed_d32:
        print(
            "Outside cohort",
            w,
            i,
            hex(int(ref[i, 0])),
            hex(int(ref[i, 1])),
            d_archive[i],
            d[i],
            flush=True,
        )
    ft, dt = timing(fastrow, ref), timing(drow, ref)
    gap = original & ((f == 1) | (f == 2))
    prior = ref[:, 8]
    changed = np.count_nonzero(prior != ft)
    # Two pre-identified consumers plus the largest Fast wait sites in each window.
    pc, ids = np.unique(ref[:, 0], return_inverse=True)
    waits = np.bincount(ids[gap], weights=ft[gap], minlength=len(pc))
    sites = {
        int(x["consumer_pc"], 16)
        for x in read(ROOT / "fanout/site.csv")
        if x["window"] == w and int(x["rank"]) <= 2
    }
    sites.update(int(pc[i]) for i in np.argsort(-waits, kind="stable")[:5] if waits[i] > 0)
    site_rows = {k: np.flatnonzero((ref[:, 0] == k) & original) for k in sorted(sites)}
    del ids
    coverage, pcs = [], []
    fixed = {"fast": (f, ft), "conventional": (d, dt)}
    cache = {}
    for row in sorted(
        (r for r in index.values() if r["window"] == w and r["phase"] == phase),
        key=lambda r: (int(r["seed"]), r["arm"]),
    ):
        a, s, _ = key(row)
        assert period == int(row["period"])
        if a in fixed:
            y, ticks = fixed[a]
        else:
            y, ticks = live(row, ref), timing(row, ref)
        names = {"window": w, "seed": s, "arm": a}
        result = dict(
            **names,
            loads=len(ref),
            fast_wait_differences=changed,
            d32_outside_differences=len(changed_d32),
            prior_gap_cycles=int(prior[gap].sum()) / period,
            **breakdown(f, y, original),
            **partition(gap, d, y, ft, dt, ticks, period),
        )
        assert result["arm_only"] + result["both"] == result["gained_from_residual"]
        if s != "0":
            baselines = (
                ("new_b", "new_shadow", "original")
                if phase == "paired"
                else ("b_only", "shadow", "original")
            )
            for base in baselines:
                if base not in cache or cache[base][0] != s:
                    cache[base] = (s, y if base == a else live(index[base, s, w], ref))
                result.update({base + "_" + k: v for k, v in delta(gap, cache[base][1], y).items()})
        coverage.append(result)
        for pc0, i in site_rows.items():
            keep = i[gap[i]]
            pcs.append(
                dict(
                    **names,
                    pc=hex(pc0),
                    original_misses=len(i),
                    gap=len(keep),
                    timely=int(np.count_nonzero(y[i] == 0)),
                    gap_timely=int(np.count_nonzero(y[keep] == 0)),
                    gap_wait_cycles=int(ticks[keep].sum()) / period,
                    fast_gap_cycles=int(ft[keep].sum()) / period,
                )
            )
    print(w, phase, len(coverage), changed, flush=True)
    return coverage, pcs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "phase",
        choices=[
            "control",
            "held",
            "transfer",
            "paired",
            "attention",
            "lead",
            "advance",
            "position",
            "adaptive",
            "capacity",
        ],
    )
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    phases = ["control"] if args.phase == "control" else ["control", args.phase]
    index = exact([dict(r, phase=p) for p in phases for r in read(OUT / (p + ".csv"))])
    if args.phase == "paired":
        index.update(
            exact(
                [
                    dict(r, phase="paired")
                    for r in read(OUT / "held.csv")
                    if r["arm"] == "neural_child"
                ]
            )
        )
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(partial(score, index, args.phase), windows()))
    for i, part in enumerate(("coverage", "sites")):
        write(OUT / (args.phase + "_" + part + ".csv"), [r for item in rows for r in item[i]])


if __name__ == "__main__":
    main()
