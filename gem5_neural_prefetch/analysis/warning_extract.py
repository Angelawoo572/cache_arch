"""Make causal snapshots, then attach offline outcomes. No PC or window-specific rules."""

import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from traversal_context import HISTORY, operands
from traversal_score import Snapshot, residual
from np_streams import Capture

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "measurement/warnings"
ROOT = STUDY / "raw/m10"
OLD = STUDY / "raw/m9/pcid_v1/runs"
FAST = "m9_fast_d64_h2_w4_b2"
TABLE = "m9_all_d32_h2_w4_b2"
# Read only earlier retired state. A PC edge is a proxy, not a
# complete backwards slice. Low value bits are useful for boundaries.
GROUPS = {
    "pc": ["pc"],
    "address": ["line_in_page", "prev_offset", "delta"],
    "timing": ["interval", "prev_interval", "prev_delta", "run"],
    "feedback": ["confidence", "prior_conf", "recent_errors"],
    "semantics": ["operation", "width", "previous_control", "n_sources"],
    "values": ["low_byte", "value_bits", "prev_low", "value_change"],
    "cross_pc": ["recent_pc", "previous_pc", "same_stream", "recent_offset", "age"],
    "dataflow": ["writer_signature", "other_writer"],
}
FEATURES = [field for fields in GROUPS.values() for field in fields]


def join_load(seq, pc, timing, load):
    """Uncommitted, squashed and non-load notifications have no matching load."""
    pos = np.minimum(np.searchsorted(timing[:, 0], seq.astype(np.uint64)), len(timing) - 1)
    return pos, (timing[pos, 0] == seq) & (load[pos, 1] == pc)


def lower_context(cap, load, timing, anchors, pc, tick, period):
    """S1 is truncated at the last retired load visible to a query."""
    # anchors may be -1 if the ROI has no such retired load yet.
    take, inv = np.unique(anchors[anchors >= 0], return_inverse=True)
    sub = load[take]
    stream = cap.stream("uop")
    pos = sub[:, 0].astype(np.int64)
    edge = np.zeros(len(take), np.uint64)
    meta, prior = np.zeros(len(take), np.uint64), np.zeros(len(take), np.uint64)
    for start in range(0, stream.rows, 262144):
        end = min(stream.rows, start + 262144)
        sl = slice(*np.searchsorted(pos, [start, end]))
        if sl.start == sl.stop:
            continue
        lo = max(0, start - HISTORY)
        block = stream.read(lo, end)
        m = block[:, 1]
        j = pos[sl] - lo
        assert np.array_equal(block[j, 0], sub[sl, 1]) and np.all(m[j] & (1 << 16))
        _, edge[sl] = operands(block, j, sub[sl, 3] & 255)
        meta[sl] = m[j]
        prior[sl] = np.where(pos[sl] > 0, m[np.maximum(0, j - 1)], 0)
    j = np.maximum(take - 1, 0)
    prev = load[j]
    valid = (sub[:, 3] & 0x700) == 0
    before = (take > 0) & ((prev[:, 3] & 0x700) == 0)
    v = sub[:, 4]

    def expand(values):
        a = np.full(len(anchors), -1, dtype=np.float32)
        a[anchors >= 0] = values[inv]
        return a

    age = (tick - timing[np.maximum(anchors, 0), 7].astype(np.int64)) / period
    return {
        "operation": (expand((meta >> 8) & 255)),
        "width": expand(sub[:, 3] & 255),
        "previous_control": expand((prior >> 18) & 1),
        "n_sources": expand((meta >> 32) & 255),
        "low_byte": expand(np.where(valid, (v & 255).astype(int), -1)),
        "value_bits": expand(np.where(valid, np.frexp(v.astype(float))[1], -1)),
        "prev_low": expand(np.where(before, (prev[:, 4] & 255).astype(int), -1)),
        "value_change": expand(np.where(valid & before, (v != prev[:, 4]).astype(int), -1)),
        "recent_pc": expand(sub[:, 1] & 65535),
        "previous_pc": expand(np.where(take > 0, prev[:, 1] & 65535, 0)),
        "same_stream": np.where(anchors >= 0, pc == (load[np.maximum(anchors, 0), 1] & 65535), -1),
        "recent_offset": expand((sub[:, 2] >> 6) & 63),
        "age": np.where(anchors >= 0, age, -1),
        "writer_signature": expand(edge & 65535),
        "other_writer": expand(edge != 0),
    }


def locations(pc, context):
    """Per-stream order with no same-tick reordering."""
    order = np.lexsort((pc, context))
    keychange = (np.diff(pc[order]) != 0) | (np.diff(context[order]) != 0)
    key = np.cumsum(np.r_[True, keychange])
    return order, key


def shift(values, k, key, fill=0):
    out = np.full_like(values, fill)
    if k > 0 and k < len(values):
        out[k:] = np.where(key[k:] == key[:-k], values[:-k], fill)
    elif k < 0 and -k < len(values):
        out[:k] = np.where(key[:k] == key[-k:], values[-k:], fill)
    return out


def runlength(ok, key):
    ids = np.arange(len(ok))
    start = np.r_[True, key[1:] != key[:-1]]
    return ids - np.maximum.accumulate(np.where(~ok, ids, np.where(start, ids - 1, -1)))


def prior_errors(error, key, width=8):
    # Partial history counts at stream start.
    total = np.zeros(len(error), dtype=np.int8)
    for k in range(width):
        total += shift(error, k + 1, key)
    return total


HORIZONS = (1, 8, 32)


def program_order(load, selected, predicted_step, native_last, timing):
    """Diagnostics only. Move one distinct *virtual* line back in retirement order."""
    pc = load[:, 1]
    order = np.argsort(pc, kind="stable")
    key = pc[order]
    line = (load[order, 2] >> 6).astype(np.int64)
    start = np.r_[True, key[1:] != key[:-1]]
    change = start | np.r_[False, line[1:] != line[:-1]]
    begin = np.maximum.accumulate(np.where(change, np.arange(len(line)), 0))
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    pos = inv[selected]
    prev = np.maximum(0, begin[pos] - 1)
    same_pc = ~start[begin[pos]]
    preserved = same_pc & ((line[pos] - line[prev]) * 64 == predicted_step)
    same_prev = same_pc & ((timing[order[prev], 1] >> 6) == (native_last >> 6))
    return preserved, same_prev, same_pc


def native_rows(raw, timing, load, base, fast, table):
    """A query is a correct high-confidence native read step, seen at notify.

    No future information is used to decide whether a query can fire. The next
    nonmatching step ends the current run, even when it has no retired owner.
    """
    flags = raw[:, 7]
    resident = (flags & 1) != 0
    repeated = resident & (raw[:, 3] == raw[:, 4])
    assert np.all(flags & 8) and not raw[repeated, 10].any()
    assert np.all(np.diff(raw[:, 0]) >= 0)
    x = raw[~repeated]
    order, key = locations(x[:, 2], x[:, 12])
    tick, seq, pc, addr, last, step, conf, flags, new_step, new_conf, degree, first, _ = x[order].T
    read = (flags & 2) == 0
    delta = (addr - last).astype(np.int32).astype(np.int64)
    known = (flags & 1) != 0
    match = known & (delta == step)
    eligible = read & match & (degree > 0) & ((flags & 4) != 0)
    assert np.all(first[eligible] == (addr + step)[eligible])
    assert np.all(new_step[match] == step[match])
    # A write, cold lookup or a low-confidence step ends the forecast run.
    stop = ~eligible
    ids = np.arange(len(key))
    prev = shift(eligible, 1, key)
    brk = prev & read & known & ~match & (last == shift(addr, 1, key))
    assert np.all((flags[brk] & 4) != 0)
    owner, committed = join_load(seq, pc, timing, load)
    brk &= committed & (timing[owner, 4] > 0)
    # Count a split/retried demand only once, in order of native observation.
    b = np.flatnonzero(brk)
    b = b[np.argsort(tick[b], kind="stable")]
    _, keep = np.unique(owner[b], return_index=True)
    brk[:] = False
    brk[b[keep]] = True
    end = np.minimum.accumulate(np.where(stop, ids, len(key))[::-1])[::-1]
    safe = np.minimum(end, len(key) - 1)
    same = (key == key[safe]) & (end < len(key))
    target = same & brk[safe]
    # The last record in each key is the right-censoring boundary.
    last_index = np.minimum.accumulate(np.where(np.r_[key[:-1] != key[1:], True], ids, len(key))[::-1])[
        ::-1
    ]
    p = np.flatnonzero(eligible)
    p = p[np.argsort(tick[p], kind="stable")]
    reached = target[p]
    dist = end[p] - p
    nxt = safe[p]
    target_load = owner[nxt]
    period = fast.period
    lead = (timing[target_load, 4].astype(np.int64) - tick[p]) / period
    is_resid = base.original & residual(fast.outcome)
    gap = reached & is_resid[target_load]
    again = gap & residual(table.outcome)[target_load]
    # A future label can identify the dynamic owner. A feature cannot.
    line = addr >> 6
    interval = np.where(shift(np.ones_like(match), 1, key), (tick - shift(tick, 1, key)) / period, -1)
    features = {
        "pc": pc[p] & 65535,
        "line_in_page": line[p] & 63,
        "prev_offset": (last[p] >> 6) & 63,
        "delta": delta[p] >> 6,
        "interval": interval[p],
        "prev_interval": shift(interval, 1, key)[p],
        "prev_delta": shift(np.where(known, delta >> 6, 0), 1, key)[p],
        "run": runlength(eligible, key)[p],
        "confidence": new_conf[p],
        "prior_conf": conf[p],
        "recent_errors": prior_errors(known & ~match, key)[p],
    }
    # Trigger after an already observed match, before any subsequent error.
    labels = {
        "tick": tick[p],
        "target_id": np.where(reached, target_load, -1),
        "steps": np.where(reached, dist, 0),
        "available": np.where(same[p], dist, last_index[p] - p),
        "ended": same[p],
        "lead": np.where(reached, lead, 0),
        "stall": np.where(gap, fast.stall[target_load], 0),
        "service": np.where(reached, fast.latency[target_load], 0),
        "issue": np.where(reached, timing[target_load, 4], 0),
        "gap": gap,
        "table_gap": again,
        "outcome": np.where(reached, fast.outcome[target_load], -1),
    }
    one = labels["steps"] == 1
    recovery = shift(delta, -1, key) == step
    observed = shift(known & read, -1, key) & (shift(last, -1, key) == addr)
    total = {
        "loads": len(load),
        "decisions": len(raw),
        "repeated": int(repeated.sum()),
        "generated_candidates": int(degree.sum()),
        "anchors": len(p),
        "mismatching_reads": int((read & known & ~match).sum()),
        "confident_mismatch": int((read & known & ~match & ((flags & 4) != 0)).sum()),
        "native_breaks": int(one.sum()),
        "next_known": int((brk & observed).sum()),
        "next_restored": int((brk & observed & recovery).sum()),
        "before_issue": int((one & (lead > 0)).sum()),
        "gap": int((one & gap).sum()),
        "gap_stall": float(labels["stall"][one].sum()),
        "fast_gaps": int(is_resid.sum()),
        "fast_stall": float(fast.stall[is_resid].sum()),
        "still_gap": int((one & again).sum()),
    }
    assert one.sum() == brk.sum()
    unchanged, same_last, comparable = program_order(
        load, target_load[one], step[nxt[one]], last[nxt[one]], timing
    )
    total.update(
        program_comparable=int(comparable.sum()),
        program_kept_step=int(unchanged.sum()),
        program_same_predecessor=int(same_last.sum()),
        gap_kept_step=int((unchanged & gap[one]).sum()),
        gap_kept_step_stall=float(labels["stall"][one][unchanged].sum()),
        timely_at_break=int((labels["outcome"][one] == 0).sum()),
        late_at_break=int((labels["outcome"][one] == 1).sum()),
        missed_at_break=int((labels["outcome"][one] == 2).sum()),
        other_at_break=int((labels["outcome"][one] == 3).sum()),
    )
    # How much of the residual even sees a native calculation? Unobserved
    # here includes ordinary hits and requests that cannot be joined to loads.
    seen = np.zeros(len(load), bool)
    gen = np.zeros_like(seen)
    native_owner, linked = join_load(raw[:, 1], raw[:, 2], timing, load)
    seen[native_owner[linked]] = True
    gen[native_owner[linked & (raw[:, 10] > 0)]] = True
    total.update(
        no_native_step=int((is_resid & ~seen).sum()),
        silent_native=int((is_resid & seen & ~gen).sum()),
        generated_native=int((is_resid & gen).sum()),
    )
    for h in HORIZONS:
        ok = reached & (dist <= h) & gap
        vi = ok & (lead > 0)
        total[f"early_{h}"] = len(np.unique(target_load[vi]))
        total[f"early_stall_{h}"] = float(fast.stall[np.unique(target_load[vi])].sum())
        total[f"room144_{h}"] = len(np.unique(target_load[ok & (lead >= 144)]))
    return features, labels, total


def prefix_index(timing, tick):
    # Strictly earlier commits only. Equal-tick ties are unavailable.
    return np.searchsorted(timing[:, 7], tick, side="left") - 1


def control(run, load, timing, base, fast, table, cap, sample=16):
    """Control: a committed load forecasts its own PC, even on non-stride PCs.

    Sample query positions, never outcomes. Each distance maps to distinct
    dynamic targets. This probe does not know or emit the future addresses.
    """
    rng = np.random.default_rng(811)
    n = len(load)
    anchors = np.sort(rng.choice(n, n // sample, replace=False))
    pc = load[:, 1]
    order = np.argsort(pc, kind="stable")
    pos = np.empty(n, dtype=int)
    pos[order] = np.arange(n)
    p = pos[anchors]
    key = pc[order]
    line = (load[order, 2] >> 6).astype(np.int64)
    moves = line - shift(line, 1, key)
    first = np.r_[True, key[1:] != key[:-1]]
    moves[first] = 0
    tick = timing[anchors, 7].astype(np.int64)

    def previous(k):
        q = np.maximum(p - k, 0)
        return order[q], (p >= k) & (key[q] == key[p])

    prev, valid = previous(1)
    older, two = previous(2)
    at = timing[prev, 7].astype(np.int64)
    age = np.where(valid, (tick - at) / fast.period, -1)
    lag = np.where(two, (at - timing[older, 7].astype(np.int64)) / fast.period, -1)
    changed = moves != shift(moves, 1, key)
    # Read prior/current *completed* service times. No future fill statuses.
    seen = (fast.t_data > 0) & (fast.t_data <= timing[:, 7]) & (fast.t_issue > 0)
    latency = np.where(seen, fast.latency, -1)
    x = {
        "pc": pc[anchors] & 65535,
        "line_in_page": line[p] & 63,
        "prev_offset": np.where(valid, (load[prev, 2] >> 6) & 63, 0),
        "delta": moves[p],
        "interval": age,
        "prev_interval": lag,
        "prev_delta": np.where(two, moves[np.maximum(p - 1, 0)], 0),
        "run": runlength(~changed, key)[p],
        "confidence": latency[anchors],
        "prior_conf": np.where(valid, latency[prev], -1),
        "recent_errors": prior_errors(changed, key)[p],
    }
    # The two confidence columns are occupied by observed latency in this
    # control. No native lookup is required at commit.
    x.update(lower_context(cap, load, timing, anchors, x["pc"], tick, fast.period))
    labels = {}
    fastgap = base.original & residual(fast.outcome)
    for h in HORIZONS:
        j = order[np.minimum(p + h, n - 1)]
        valid = (p + h < n) & (pc[j] == pc[anchors])
        lead = (fast.t_issue[j] - tick) / fast.period
        labels.update(
            {
                f"valid{h}": valid,
                f"lead{h}": lead,
                f"gap{h}": fastgap[j],
                f"stall{h}": np.where(fastgap[j], fast.stall[j], 0),
                f"table{h}": fastgap[j] & residual(table.outcome[j]),
            }
        )
    np.savez(run / "control.npz", X=np.stack([x[k] for k in FEATURES], axis=1).astype("f4"), **labels)


def extract(win):
    run = ROOT / win
    cap = Capture(run / "capture")
    base = Snapshot(STUDY / "raw/runs" / f"{win}__nopf", "nopf")
    fast = Snapshot(run, FAST)
    ref = "m9_all_d64_h2_w4_b2" if win.startswith("micro_") else TABLE
    table = Snapshot(OLD / f"{win}__{ref}", ref)
    fast.verify(base)
    table.verify(base)
    load = cap.stream("load").read()
    timing = cap.stream("load_time").read()
    assert np.all(timing[1:, 0] > timing[:-1, 0]) and np.all(timing[1:, 7] >= timing[:-1, 7])
    assert len(load) == len(timing) == fast.n
    with gzip.open(run / "m5out/stride.u64le.gz") as f:
        raw = np.frombuffer(f.read(), dtype="<i8").reshape(-1, 13)
    features, labels, counts = native_rows(raw, timing, load, base, fast, table)
    del raw
    anchors = prefix_index(timing, labels["tick"])
    # The tag input and the recent-PC match use 16 bits.
    features.update(
        lower_context(cap, load, timing, anchors, features["pc"], labels["tick"], fast.period)
    )
    np.savez(
        run / "native.npz", X=np.stack([features[k] for k in FEATURES], axis=1).astype("f4"), **labels
    )
    if win.startswith("gap_"):
        control(run, load, timing, base, fast, table, cap)
    (run / "native_summary.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(win, counts, flush=True)
    return dict(window=win, **counts)


def write_rows(file, rows):
    with file.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--micro", action="store_true")
    args = parser.parse_args()
    with (OUT / ("micro.csv" if args.micro else "captures.csv")).open() as f:
        windows = [r["window"] for r in csv.DictReader(f)]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(extract, windows))
    write_rows(OUT / ("micro_native.csv" if args.micro else "native.csv"), rows)
