"""Combined Fast outcome and M9 feature replay. No NoPF labels enter this task."""

import argparse
import csv
import ctypes
import gzip
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from traversal_lifecycle import blocks
from warning_extract import HORIZONS, OUT, ROOT, write_rows
from np_streams import EV_MISS, Capture, cache_fields


def feedback(cap, run, timing):
    # Bit 0 is a demand miss at L2. Bit 1 is a late merge at either unit.
    # Bits 2 and 3 are observed timely uses of Stride and SPP respectively.
    bits = np.zeros(len(timing), np.uint8)
    seq = timing[:, 0].copy()

    def tag(rows, ident, code):
        j = np.minimum(np.searchsorted(seq, ident), len(seq) - 1)
        ok = (seq[j] == ident) & (rows[:, 0] <= timing[j, 7])
        np.bitwise_or.at(bits, j[ok], code[ok])

    stream = cap.stream("cache")
    for lo in range(0, stream.rows, 524288):
        event = stream.read(lo, lo + 524288)
        fields = cache_fields(event[:, 1])
        demand = ~(fields["inst"] | fields["evict"] | fields["hwpf"] | fields["swpf"] | fields["write"])
        rows = event[demand & (fields["event"] == EV_MISS) & (fields["level"] == 2)]
        tag(rows, rows[:, 4], np.ones(len(rows), np.uint8))
    n = json.loads((run / "m5out/m9.json").read_text())["s7_rows"]
    for block in blocks(run / "m5out", n):
        rows = block[((block[:, 1] >> 8) & 255) == 6]
        unit = rows[:, 1] & 255
        reason = rows[:, 1] >> 16
        assert np.all((unit == 1) | (unit == 2)) and np.all((reason == 1) | (reason == 2))
        code = np.where(reason == 2, 2, np.where(unit == 1, 4, 8))
        tag(rows, rows[:, 5], code.astype(np.uint8))
    return bits


def replay(load, timing, bits, anchors, period):
    result = np.zeros((len(anchors), 20), np.float32)
    cpp = ctypes.CDLL(str(ROOT / "history.so")).replay
    address = ctypes.c_void_p
    cpp.argtypes = [address] * 4 + [ctypes.c_uint64] * 3 + [address]
    cpp.restype = None
    assert all(x.flags.c_contiguous for x in [load, timing, bits, anchors])
    assert load.shape == (len(bits), 5) and timing.shape == (len(bits), 9)
    assert (
        load.dtype == timing.dtype == np.uint64 and anchors.dtype == np.int64 and bits.dtype == np.uint8
    )
    cpp(
        load.ctypes.data,
        timing.ctypes.data,
        bits.ctypes.data,
        anchors.ctypes.data,
        len(load),
        len(anchors),
        period,
        result.ctypes.data,
    )
    return result


def targets(win):
    run = ROOT / win
    cap = Capture(run / "capture")
    period = json.loads((run / "m5out/run_info.json").read_text())["clock_period_ticks"]
    load = cap.stream("load").read()
    timing = cap.stream("load_time").read()
    n = len(timing)
    anchors = np.sort(np.random.default_rng(811).choice(n, n // 16, replace=False))
    previous = np.load(run / "control.npz")["X"]
    assert np.array_equal(previous[:, 0], load[anchors, 1] & 65535)
    flags = feedback(cap, run, timing)
    history = replay(load, timing, flags, anchors, period)
    gap = (flags & 3) != 0
    assert np.array_equal(history[:, 0], gap[anchors])
    with gzip.open(run / "m5out/s10.u64le.gz") as f:
        pressure = np.frombuffer(f.read(), dtype="<u8").reshape(-1, 2)
    tick = timing[anchors, 7]
    loc = np.searchsorted(pressure[:, 0], tick, side="left") - 1
    state = np.where(loc >= 0, pressure[np.maximum(loc, 0), 1], 0)
    occ = np.stack([(state >> k) & 255 for k in [0, 8, 16, 56]], axis=1).astype("f4")
    order = np.argsort(load[:, 1], kind="stable")
    pos = np.empty(n, np.int64)
    pos[order] = np.arange(n)
    p = pos[anchors]
    # First upcoming Fast gap for a stream currently free of a gap.
    pc = load[order, 1]
    first = np.minimum.accumulate(np.where(gap[order], np.arange(n), n)[::-1])[::-1]
    first_pos = np.minimum(first[p], n - 1)
    first_ok = (~gap[anchors]) & (first[p] < n) & (pc[p] == pc[first_pos])
    t = order[first_pos]
    first_id = np.where(first_ok, t, -1)
    first_lead = (timing[t, 4].astype(np.int64) - tick.astype(np.int64)) / period
    stall = np.maximum(0, timing[:, 5].astype(np.int64) - timing[:, 6].astype(np.int64)) / period
    labels = {
        "first_id": first_id,
        "first_steps": np.where(first_ok, first_pos - p, 0),
        "first_lead": first_lead,
        "first_weight": stall[t],
    }
    for h in HORIZONS:
        q = np.minimum(p + h, n - 1)
        ix = order[q]
        valid = (p + h < n) & (pc[p] == pc[q])
        lead = (timing[ix, 4].astype(np.int64) - tick.astype(np.int64)) / period
        labels.update(
            {f"valid{h}": valid, f"lead{h}": lead, f"gap{h}": gap[ix], f"stall{h}": stall[ix]}
        )
    np.savez(run / "fast_history.npz", history=history, occ=occ, **labels)
    print(win, len(anchors), int(gap.sum()), flush=True)
    return {
        "window": win,
        "loads": n,
        "anchors": len(anchors),
        "gaps": int(gap.sum()),
        "l2_miss": int((flags & 1).sum()),
        "late": int(((flags & 2) > 0).sum()),
        "stride_timely": int(((flags & 4) > 0).sum()),
        "spp_timely": int(((flags & 8) > 0).sum()),
        "gap_stall": float(stall[gap].sum()),
        "observed_producer": int((history[:, 12] > 0).sum()),
        "active_outgoing": int((history[:, 10] > 0).sum()),
        "ongoing": int(gap[anchors].sum()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    with (OUT / "captures.csv").open() as f:
        wins = [r["window"] for r in csv.DictReader(f)]
    with ProcessPoolExecutor(args.jobs) as pool:
        write_rows(OUT / "fast_state.csv", list(pool.map(targets, wins)))
