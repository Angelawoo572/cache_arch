"""Check fixed work, old execution signatures, per-load identity and head counters."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from brain_coverage import source
from brain_overlap import live
from group_trials import (
    BASE,
    OUT,
    PHASES,
    PREVIOUS,
    REFERENCE,
    STUDY,
    matrix,
    read,
    write,
)
from list_results import exact, key
from route_audit import digest, sample
from route_trials import load
from trace_io import read_trace


@lru_cache(None)
def archive(arm):
    if arm in REFERENCE:
        stem, name = "control", arm
    else:
        stem = "advance" if arm == "fixed" else "adaptive"
        name = load(stem + ".json")["overall"]
    return (
        name,
        exact(read(PREVIOUS / (stem + ".csv"))),
        exact(read(PREVIOUS / (stem + "_audit.csv"))),
    )


def check_by_window(pool, check, jobs, window=lambda r: r["window"]):
    """Reuse the 80-byte/load reference mapping, preserving the caller's order."""
    order = sorted(range(len(jobs)), key=lambda i: window(jobs[i]))
    results = [None] * len(order)
    for i, checked in zip(order, pool.map(check, (jobs[j] for j in order)), strict=True):
        results[i] = checked
    return results


def verify(row, reproduce=True, *, reference=None, bounds=None):
    arm, s, w = key(row)
    path = STUDY / row["run"] / "m5out"
    n = int(row["load_commits"])
    warmup, measure = bounds or (BASE["warmup"], BASE["measure"])
    assert int(row["roi_insts"]) == measure and int(row["warmup"]) == warmup
    stamp = sample(row, warmup, measure)
    ref = source(w, n) if reference is None else reference
    obs = live(row, ref)
    stamp["outcome_sha256"] = digest(obs)
    if arm == "spatial":
        assert not int(row.get("learned_roots_sent") or 0) and not int(
            row.get("learned_children_sent") or 0
        )
    if arm == "b_only":
        for k in (
            "local_eligible",
            "local_scored",
            "a_evaluated",
            "mac_a",
            "local_gate_macs",
            "local_sent",
        ):
            assert not int(row.get("learned_" + k) or 0), (k, s, w)
    if arm == "linked":
        assert not int(row.get("learned_local_sent") or 0)
    if w.endswith("__o0") and arm in PHASES["profile"]:
        return stamp
    rob = read_trace(path / "rob_head.bin", "<u4").reshape(-1, 8)
    assert len(rob) == n == int(row["rob_loads"])
    assert np.all(rob[:, 4] <= np.arange(n))
    assert np.array_equal(rob[:, 4] > 0, rob[:, 5] > 0)
    for i, k in enumerate(("preissue", "pending", "returned", "overlap")):
        assert int(rob[:, i].sum()) == int(row["rob_" + k])
    assert int(row["rob_parents"]) == int(np.count_nonzero(rob[:, 4]))
    assert int(row["rob_direct"]) == int(np.count_nonzero(rob[:, 5] == 1))
    assert int(row["rob_wake"]) == int(np.count_nonzero(rob[:, 7] & 8))
    assert int(row["rob_zero"]) == sum(
        int(row["rob_" + k]) for k in ("preissue", "pending", "returned", "nonload", "orphan")
    )
    assert int(row["rob_zero"]) + int(row["rob_commit_cycles"]) <= float(row["cycles"])
    stamp["rob_sha256"] = digest(rob)
    demands = read_trace(path / "demands.bin", "<u8").reshape(-1, 2)
    fills = read_trace(path / "fills.bin", "<u8").reshape(-1, 2)
    assert len(demands) == n and np.all((demands[:, 1] & 63) == 0)
    assert len(fills) == sum(int(row["filled_" + u]) for u in ("stride", "spp", "btu"))
    assert np.all(fills[1:, 0] >= fills[:-1, 0])
    assert np.all((fills[:, 1] & 63) >= 1) and np.all((fills[:, 1] & 63) <= 6)
    stamp["issue_missing"] = int(np.count_nonzero(demands[:, 0] == 0))
    stamp["pa_changed"] = int(
        np.count_nonzero(demands[:, 1] != (ref[:, 2] & np.uint64(0xFFFFFFFFFFFFFFC0)))
    )
    stamp["demand_sha256"] = digest(demands)
    stamp["fills_sha256"] = digest(fills)
    if reproduce and arm in PHASES["head"]:
        a, records, checks = archive(arm)
        prior = records[a, s, w]
        for k in ("online_ticks", "load_wait_roi_ticks", "issued_btu", "used_btu", "dram_bytes"):
            assert row[k] == prior[k], (arm, s, w, k, row[k], prior[k])
        assert stamp["wait_sha256"] == checks[a, s, w]["wait_sha256"]
        assert np.array_equal(obs, live(prior, ref))
        stamp["archived_execution"] = prior["run"]
    return stamp


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=PHASES)
    cli.add_argument("--jobs", type=int, default=3)
    opt = cli.parse_args()
    data = read(OUT / (opt.phase + ".csv"))
    assert exact(data).keys() == {(a, str(s), w) for a, s, w in matrix(opt.phase)}
    with ProcessPoolExecutor(opt.jobs) as pool:
        checked = list(pool.map(verify, data))
    assert len({r["manifest"] for r in checked}) == len(checked)
    assert len({r["executable"] for r in checked}) == 1
    write(OUT / (opt.phase + "_audit.csv"), checked)
    print(
        opt.phase,
        len(checked),
        "checked",
        sum(int(r.get("pa_changed", 0)) for r in checked),
        "PA differences",
    )


if __name__ == "__main__":
    main()
