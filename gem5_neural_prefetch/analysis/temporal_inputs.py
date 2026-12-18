"""Join Fast observations with NoPF misses and Fast+B outcomes by retired load.

trace.bin holds ten little-endian uint64s per load in retirement order:
PC, VA, first recorded L1D callback cycle, L1D miss bit, commit cycle,
first issue cycle, Fast service cycles, residual flag, Fast ROB pending cycles,
returned value. Timestamps use absolute CPU cycles. Zero means unobserved.
PC, VA and values support lookup and address construction only. Residual and
pending are offline supervision. Neither group is a neural input vector.
"""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from brain_overlap import live
from np_join import run_info
from np_streams import EV_HIT, EV_MISS, Capture, cache_fields
from online_runs import write
from temporal_trials import NAMES, OUT, RAW, ROOT, SEEDS
from trace_io import read_trace
from transfer_inputs import length
from transfer_links import BLOCK, load


def first_l1(cache, seq):
    """Keep the first recorded callback per committed load, including split loads.

    S6 omits ordinary L1 hits. Never treat a missing row as an observed hit.
    Callbacks arrive in cache order. Only the sequence numbers in S4 are sorted.
    """
    ticks = np.zeros(len(seq), dtype="<u8")
    miss = np.zeros(len(seq), dtype=bool)
    for start in range(0, cache.rows, BLOCK):
        events = cache.read(start, start + BLOCK)
        f = cache_fields(events[:, 1])
        demand = ~(f["inst"] | f["hwpf"] | f["swpf"] | f["evict"])
        access = (f["event"] == EV_HIT) | (f["event"] == EV_MISS)
        rows = np.flatnonzero(demand & access & (f["level"] == 1))
        who = events[rows, 4]
        ids = np.minimum(np.searchsorted(seq, who), len(seq) - 1)
        valid = (who == seq[ids]) & (ticks[ids] == 0)
        ids, first = np.unique(ids[valid], return_index=True)
        source = rows[valid][first]
        ticks[ids] = events[source, 0]
        miss[ids] = f["event"][source] == EV_MISS
    return ticks, miss


def check_run(row, window, period, n):
    run = ROOT / row["run"]
    info = run_info(run)
    manifest = (run / "complete.json").read_bytes()
    spec = json.loads(manifest)
    assert run.name == hashlib.sha256(manifest).hexdigest()[:16]
    assert spec["window"] == row["window"] == window
    assert spec["arm"] == row["arm"] and spec["hold"] == "observe"
    assert info["arm"] == row["mode"] == spec["mode"]
    assert info["clock_period_ticks"] == int(row["period"]) == period
    warm, roi = length(window)
    assert info["warmup_instructions"] == int(row["warmup"]) == warm
    assert info["measured_instructions"] == int(row["roi_insts"]) == roi
    assert float(row["cycles"]) * period == int(row["online_ticks"])
    assert n == int(row["load_commits"]) == int(row["hold_loads"]) == int(row["rob_loads"])
    assert not int(row["hold_planned"]) and not int(row["hold_scheduled"])
    counters = json.loads((run / "m5out/m9.json").read_text())
    for k in ("online_ticks", "load_commits", "rob_pending", "hold_data", "hold_issued"):
        assert counters[k] == int(row[k]), (window, row["arm"], k)


def visits(va):
    """An adjacent load of the same 64-byte line stays in the same visit."""
    lines = va >> 6
    begin = np.r_[True, lines[1:] != lines[:-1]]
    ids = np.cumsum(begin) - 1
    visited, first = np.unique(lines[begin], return_index=True)
    again = np.ones(begin.sum(), dtype=bool)
    again[first] = False
    return len(visited), len(again), again[ids]


def extract(name):
    window = f"micro_{name}__o0"
    folder = RAW / name
    with (folder / "baselines.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    arms = {r["arm"]: r for r in rows}
    fast, shadow = arms["fast"], arms["b_only"]
    assert int(fast["seed"]) == 0 and int(shadow["seed"]) == SEEDS[0]

    ref = load(window)
    period, n = ref.period, len(ref.pc)
    for row in rows:
        check_run(row, window, period, n)
    nopf = Capture(ROOT / "raw/runs" / (window + "__nopf") / "capture").counts
    cap = Capture(RAW / "capture" / name)
    counts = cap.counts
    for key in ("instructions_before_window", "instructions_at_finish", "committed_loads",
                "committed_uops", "v1_address_hash"):
        assert counts[key] == nopf[key], (name, key)
    assert counts["finish_tick"] - counts["enable_tick"] == int(fast["online_ticks"])
    s2, s4, s6 = (cap.stream(k) for k in ("load", "load_time", "cache"))
    assert all(s.rows == counts["rows"][s.name] for s in (s2, s4, s6))
    assert s2.rows == s4.rows == n
    loads, times = s2.read(), s4.read()
    assert np.array_equal(loads[:, 1], ref.pc) and np.array_equal(loads[:, 2], ref.va)
    seq, issue, commit = times[:, 0], times[:, 4], times[:, 7]
    assert np.all(seq[1:] > seq[:-1]) and np.all(commit[1:] >= commit[:-1])
    assert counts["enable_tick"] <= commit[0] <= commit[-1] <= counts["finish_tick"]
    ticks, miss = first_l1(s6, seq)
    assert np.all(ticks <= commit)
    issue = np.where(issue <= commit, issue, 0)

    path = ROOT / fast["run"] / "m5out"
    rob = read_trace(path / "rob_head.bin", "<u4").reshape(n, 8)
    hold = read_trace(path / "hold.bin", "<u4").reshape(n, 4)
    for i, k in enumerate(("preissue", "pending", "returned", "overlap")):
        assert int(rob[:, i].sum()) == int(fast["rob_" + k])
    for bit, k in ((1, "data"), (2, "writebacks"), (4, "issued")):
        assert np.count_nonzero(hold[:, 3] & bit) == int(fast["hold_" + k])
    assert not hold[:, 2].any() and np.all(hold[:, 3] <= 7)
    demand = read_trace(path / "demands.bin", "<u8").reshape(n, 2)
    # The M9 log suppresses pre-window issues. Keep valid absolute S4 times.
    assert np.array_equal(demand[:, 0], np.where(issue >= counts["enable_tick"], issue, 0))

    identity = loads[:, 1:3]
    gap = ref.miss & np.isin(live(fast, identity), [1, 2])
    residual = gap & (live(shadow, identity) != 0)
    trace = np.empty((n, 10), dtype="<u8")
    trace[:, :2] = identity
    trace[:, 2], trace[:, 3] = ticks // period, miss
    trace[:, 4], trace[:, 5] = commit // period, issue // period
    trace[:, 6], trace[:, 7] = hold[:, 0], residual
    trace[:, 8], trace[:, 9] = rob[:, 1], loads[:, 4]
    distinct, total, again = visits(trace[:, 1])
    trace.tofile(folder / "trace.bin")
    print(name, n, "loads", int(residual.sum()), "residual", folder / "trace.bin", flush=True)
    return dict(
        name=name, window=window, loads=n, period=period,
        v1_address_hash=counts["v1_address_hash"], fast_value_hash=counts["load_value_hash"],
        nopf_value_hash=nopf["load_value_hash"],
        same_values=int(counts["load_value_hash"] == nopf["load_value_hash"]),
        trace_sha256=hashlib.sha256(trace).hexdigest(),
        nopf_cycles=(nopf["finish_tick"] - nopf["enable_tick"]) / period,
        fast_cycles=fast["cycles"], b_only_cycles=shadow["cycles"],
        l1_recorded=np.count_nonzero(ticks), l1_misses=miss.sum(),
        distinct_lines=distinct, line_visits=total, repeat_visits=total - distinct,
        original_misses=ref.miss.sum(), fast_gaps=gap.sum(), residual=residual.sum(),
        residual_l1_misses=(residual & miss).sum(), residual_on_repeat=(residual & again).sum(),
        fast_pending=rob[:, 1].sum(), b_only_pending=shadow["rob_pending"],
        residual_pending=rob[residual, 1].sum(),
        repeat_residual_pending=rob[residual & again, 1].sum(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="+", default=NAMES, choices=NAMES)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    names = list(dict.fromkeys(args.names))
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(extract, names))
    if set(names) == set(NAMES):
        write(OUT / "inputs.csv", rows)
        controls = []
        for name in names:
            with (RAW / name / "baselines.csv").open() as f:
                controls.extend(csv.DictReader(f))
        write(OUT / "baselines.csv", sorted(controls, key=lambda r: (r["window"], r["arm"])))


if __name__ == "__main__":
    main()
