"""Build the two M11 replay streams from M10 Fast, with D32 labels for scoring.

Both files are dense ten-word little-endian uint64 rows without headers.
load.bin (commit order): PC, VA, PA, value, width, issue, commit, service,
stall, flags. Fill rows: tick, PA, then all eight words of the cache line.
Times and durations are in gem5 ticks. Addresses are byte addresses.
Flags 0..3 are M10 Fast feedback, 4 marks D32 residuals in the original
NoPF cohort, 5 marks that cohort itself. Bits 4 and 5 are labels only.
"""

import argparse
import csv
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from traversal_score import Snapshot, residual
from traversal_slots import sources
from warning_extract import FAST, OLD, OUT, ROOT, STUDY, TABLE, write_rows
from warning_fast import feedback
from np_streams import Capture

RAW = STUDY / "raw/m11"
REPORT = STUDY / "measurement/triggers"
UNSET = np.uint64(0xFFFFFFFFFFFFFFFF)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def pack(a, t, flags):
    """Use only valid producer bytes. Preserve original load order and addresses."""
    rows = np.empty((len(a), 10), dtype="<u8")
    pc, va, size, value = a[:, 1:].T
    pa, issue, data, head, commit = t[:, [1, 4, 5, 6, 7]].T
    pa_ok = (pa != UNSET) & ((pa & 4095) == (va & 4095))
    valid = (issue != 0) & (issue <= commit)
    service = valid & (data >= issue) & (data <= commit)
    width = size & 255
    usable = ((size & 0x600) == 0) & np.isin(width, [1, 2, 4, 8])
    rows[:, 0], rows[:, 1], rows[:, 2] = pc, va, np.where(pa_ok, pa, UNSET)
    rows[:, 3], rows[:, 4] = value, np.where(usable, width, 0)
    rows[:, 5], rows[:, 6] = np.where(valid, issue, 0), commit
    rows[:, 7] = np.where(service, data - issue, 0)
    rows[:, 8] = np.where(data > head, data - head, 0)
    rows[:, 9] = flags
    return rows


def pack_fills(data, hw):
    """S8 encodes line numbers. Exclude demand fills and the optional VA hint."""
    assert np.all(data[1:, 0] >= data[:-1, 0])
    arrivals = data[hw][:, [0, 1, *range(3, 11)]].copy(order="C")
    arrivals[:, 1] <<= 6
    assert np.array_equal(arrivals[:, 1] >> 6, data[hw, 1])
    return arrivals


def compare_loads(base, load):
    # Older NoPF recordings contain one combined hash, so compare the full
    # PC/VA/size sequence. NoPF and D32 data values never enter either stream.
    stream = Capture(base.run / "capture").stream("load")
    assert stream.rows == len(load)
    for lo in range(0, stream.rows, 524288):
        hi = lo + 524288
        src, ref = stream.read(lo, hi), load[lo:hi]
        assert np.array_equal(src[:, 1:3], ref[:, 1:3])
        assert np.array_equal(src[:, 3] & 1023, ref[:, 3] & 1023)


def extract(job):
    ledger, counts, check = job
    win = ledger["window"]
    run, dest = ROOT / win, RAW / win
    dest.mkdir(parents=True, exist_ok=True)
    cap = Capture(run / "capture")
    info = json.loads((run / "m5out/run_info.json").read_text())
    period = info["clock_period_ticks"]
    assert info["arm"] == FAST and period > 0
    for key in (
        "enable_tick",
        "finish_tick",
        "committed_loads",
        "committed_uops",
        "v1_address_hash",
        "load_value_hash",
    ):
        assert str(cap.counts[key]) == ledger[key]
    for name in ("load", "load_time", "cache", "fill_content"):
        assert digest(cap.stream(name).path) == ledger[name + "_sha256"]
    assert digest(run / "m5out/s7.u64le.gz") == ledger["s7_sha256"]

    base = Snapshot(STUDY / "raw/runs" / f"{win}__nopf", "nopf")
    table = Snapshot(OLD / f"{win}__{TABLE}", TABLE)
    table.verify(base)
    for field in (
        "binary",
        "args",
        "checkpoint",
        "measured_instructions",
        "warmup_instructions",
        "clock_period_ticks",
        "caches",
        "o3_sizes",
    ):
        assert info[field] == table.info[field]
    assert table.counts["v1_address_hash"] == ledger["v1_address_hash"]
    assert table.counts["committed_uops"] == cap.counts["committed_uops"]
    original, d32 = base.original, base.original & residual(table.outcome)
    assert int(original.sum()) == int(check["original_misses"])
    assert int(d32.sum()) == int(check["residual_now"])
    del table
    load = cap.stream("load").read()
    timing = cap.stream("load_time").read()
    assert len(load) == len(timing) == int(counts["loads"]) == base.n
    assert np.array_equal(timing[:, 1], base.paddr)
    assert np.all(timing[1:, 0] > timing[:-1, 0])
    assert np.all(timing[1:, 7] >= timing[:-1, 7])
    assert np.all(timing[:, 5] <= timing[:, 7])
    compare_loads(base, load)
    del base

    flags = feedback(cap, run, timing)
    for bit, name in enumerate(("l2_miss", "late", "stride_timely", "spp_timely")):
        assert np.count_nonzero(flags & (1 << bit)) == int(counts[name])
    gaps = (flags & 3) != 0
    assert int(gaps.sum()) == int(counts["gaps"])
    flags |= (d32.astype(np.uint8) << 4) | (original.astype(np.uint8) << 5)
    stall, missing_pa, missing_issue, split = 0, 0, 0, 0
    with (dest / "load.bin").open("wb") as out:
        for lo in range(0, len(load), 262144):
            part = slice(lo, lo + 262144)
            batch = pack(load[part], timing[part], flags[part])
            stall += int(batch[gaps[part], 8].sum())
            missing_pa += int((batch[:, 2] == UNSET).sum())
            missing_issue += int((batch[:, 5] == 0).sum())
            split += int(np.count_nonzero(load[part, 3] & 256))
            batch.tofile(out)
    assert math.isclose(stall / period, float(counts["gap_stall"]), abs_tol=1e-6)
    del timing, load

    data = cap.stream("fill_content").read()
    assert len(data) == cap.counts["rows"]["fill_content"]
    hw, btu = sources(run, data)
    assert not btu.any()
    arrivals = pack_fills(data, hw)
    arrivals.tofile(dest / "fill.bin")
    result = {
        "window": win,
        "period": period,
        "loads": len(flags),
        "gaps": int(gaps.sum()),
        "fills": len(arrivals),
        "all_l2_fills": len(data),
        "enable_tick": ledger["enable_tick"],
        "finish_tick": ledger["finish_tick"],
        "stall_ticks": stall,
        "nopf_miss": int(original.sum()),
        "d32_gap": int(d32.sum()),
        "joint_gap": int((d32 & gaps).sum()),
        "invalid_pa": missing_pa,
        "invalid_issue": missing_issue,
        "split": split,
        "v1_address_hash": ledger["v1_address_hash"],
        "fast_value_hash": ledger["load_value_hash"],
        "load_sha256": digest(dest / "load.bin"),
        "fill_sha256": digest(dest / "fill.bin"),
    }
    print(win, result["loads"], result["gaps"], result["fills"], flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    captures = read(OUT / "captures.csv")
    counts = {r["window"]: r for r in read(OUT / "fast_state.csv")}
    results = {
        r["workload"] + "__o" + r["offset"]: r
        for r in read(OUT.parent / "traversal/results/windows.csv")
        if r["arm"] == TABLE and r["reference"] == FAST
    }
    jobs = [(r, counts[r["window"]], results[r["window"]]) for r in captures]
    REPORT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        write_rows(REPORT / "extraction.csv", list(pool.map(extract, jobs)))
