#!/usr/bin/env python3
"""Last physical BTU event strictly before each residual demand. One M9 run.

This is address-matched evidence, not a causal diagnosis. See lifecycle.md.
"""
import argparse
import csv
import gzip
from pathlib import Path
import re

import numpy as np

from traversal_score import ARM, STUDY, Snapshot, residual, share, write_csv

PHYSICAL = np.uint64(1 << 63)
# Internal key = stage + 256*why. Negative values represent missing evidence.
STATES = {
    -3: "issue_outside_capture",
    -2: "older_than_lookback",
    -1: "no_prior_physical_match",
    2 + 256: "drop_resident",
    2 + 512: "drop_inflight_or_conflict",
    2 + 768: "drop_duplicate_queued",
    2 + 1024: "drop_issue_queue_full",
    2 + 2048: "drop_expired",
    3: "queued",
    4: "issued",
    5: "filled",
    6 + 256: "prior_first_use",
    6 + 512: "prior_late_merge",
    7: "evicted_unused",
    8: "displaced_or_unresolved",
    8 + 768: "queued_at_end",
    9 + 256: "warm_inflight",
    9 + 512: "warm_filled",
    9 + 768: "warm_queued",
    10 + 256: "post_issue_squash",
    10 + 512: "diverted_or_unmarked",
}


def blocks(folder, expected):
    """Stream six-column S7. Reject short, reordered or trailing data."""
    offset = first = 0
    with (folder / "s7.index.csv").open(newline="") as idx, \
            (folder / "s7.u64le.gz").open("rb") as data:
        for item in csv.DictReader(idx):
            n, size = int(item["rows"]), int(item["compressed_bytes"])
            if ((int(item["first_row"]), int(item["byte_offset"])) != (first, offset)
                    or not 0 < n <= 32768 or size <= 0):
                raise ValueError("invalid S7 index")
            payload = data.read(size)
            raw = gzip.decompress(payload)
            if len(payload) != size or len(raw) != 48 * n:
                raise ValueError("invalid S7 block")
            first += n
            offset += size
            yield np.frombuffer(raw, dtype="<u8").reshape(n, 6)
        if data.read(1) or first != expected:
            raise ValueError("S7 length differs from index or m9.json")


def merge(qid, qt, eid, et, ec, last_tick, last_code):
    """Look up a time block, then carry only its final event per target line."""
    ticks, codes = last_tick[qid], last_code[qid]
    if not len(eid):
        return ticks, codes
    nq = len(qid)
    # Stable sort. Demands precede events on a tie, and tied events retain log order.
    line = np.r_[qid, eid]
    order = np.lexsort((np.r_[qt, et], line))
    query = order < nq
    if nq:
        # A preceding event may belong to an earlier line. In that case
        # retain this line's last event from the preceding block instead.
        prev = np.maximum.accumulate(np.where(query, -1, np.arange(len(order))))[query]
        q, event = order[query], order[prev]
        same = (prev >= 0) & (line[q] == line[event])
        i, j = q[same], event[same] - nq
        ticks[i], codes[i] = et[j], ec[j]
    events = order[~query] - nq
    ids = eid[events]
    i = events[np.r_[ids[1:] != ids[:-1], True]]
    last_tick[eid[i]], last_code[eid[i]] = et[i], ec[i]
    return ticks, codes


def latest(lines, issue, stream, start, finish, period, lookback):
    """Return per-demand state, age in cycles and trace-wide audit counters."""
    if start < 0 or finish <= start or period <= 0 or lookback <= 0:
        raise ValueError("invalid time bounds")
    idx = np.flatnonzero((issue >= start) & (issue <= finish))
    idx = idx[np.argsort(issue[idx], kind="stable")]
    when = issue[idx]
    targets, ids = np.unique(lines[idx], return_inverse=True)
    ids = ids.reshape(-1)
    last_tick = np.full(len(targets), -1, dtype=np.int64)
    last_code = np.full(len(targets), -1, dtype=np.int32)
    state = np.full(len(lines), -3, dtype=np.int32)
    tick = np.full(len(lines), -1, dtype=np.int64)
    prior = start
    cursor = 0
    audit = dict(s7_rows=0, virtual_btu_rows=0, physical_btu_rows=0, btu_issues=0)
    for data in stream:
        if not len(data):
            continue
        t = data[:, 0]
        if int(t[0]) < prior or int(t[-1]) > finish or (t[1:] < t[:-1]).any():
            raise ValueError("S7 ticks nonmonotonic or outside measured window")
        prior = int(t[-1])
        btu = (data[:, 1] & 255) == 16
        phys = (data[:, 4] & PHYSICAL) != 0
        keep = btu & phys
        audit["s7_rows"] += len(data)
        audit["physical_btu_rows"] += int(keep.sum())
        audit["virtual_btu_rows"] += int((btu & ~phys).sum())
        ec = (data[keep, 1] >> 8).astype(np.int64)
        if any(int(code) not in STATES for code in np.unique(ec)):
            raise ValueError("unknown physical BTU stage or reason")
        audit["btu_issues"] += int((ec == 4).sum())
        eline = data[keep, 4] & ~PHYSICAL
        eid = np.searchsorted(targets, eline)
        use = np.flatnonzero(eid < len(targets))
        use = use[targets[eid[use]] == eline[use]]
        stop = int(np.searchsorted(when, prior, side="right"))
        s = slice(cursor, stop)
        tick[idx[s]], state[idx[s]] = merge(
            ids[s], when[s], eid[use], t[keep][use].astype(np.int64), ec[use],
            last_tick, last_code)
        cursor = stop
    tick[idx[cursor:]] = last_tick[ids[cursor:]]
    state[idx[cursor:]] = last_code[ids[cursor:]]
    matched = tick >= 0
    age = np.full(len(lines), np.nan)
    age[matched] = (issue[matched] - tick[matched]) / period
    if (age[matched] <= 0).any():
        raise ValueError("future or same-tick event matched")
    state[age > lookback] = -2
    return state, age, audit


def attribute(runs, window, name, lookback):
    base = Snapshot(runs / f"{window}__nopf", "nopf")
    arm = Snapshot(runs / f"{window}__{name}", name)
    arm.verify(base)
    chosen = base.original & residual(arm.outcome)
    lines, issue = arm.paddr[chosen] >> 6, arm.t_issue[chosen]
    late, stall = arm.outcome[chosen] == 1, arm.stall[chosen]
    stats, counts, period = arm.stats, arm.counts, arm.period
    folder = arm.run / "m5out"
    del base, arm, chosen
    if "m9.s7_rows" not in stats or "m9.issued_btu" not in stats:
        raise ValueError("M9 lifecycle counters are missing from m5out/m9.json")
    stream = blocks(folder, stats["m9.s7_rows"])
    state, age, audit = latest(lines, issue, stream, counts["enable_tick"],
                               counts["finish_tick"], period, lookback)
    if audit["btu_issues"] != stats["m9.issued_btu"]:
        raise ValueError("BTU issue count differs from S7")
    total = float(stall.sum())
    rows = []
    for code, reason in STATES.items():
        take = state == code
        n = int(take.sum())
        delay = age[take]
        delay = delay[np.isfinite(delay)]
        cycles = float(stall[take].sum())
        rows.append({
            "window": window, "arm": name, "lookback_cycles": lookback,
            "reason": reason, "stage": code & 255 if code >= 0 else None,
            "why": code >> 8 if code >= 0 else None,
            "residual_loads": n, "load_share": share(n, len(lines)),
            "stall_cycles": cycles, "stall_share": share(cycles, total),
            "late_loads": int((take & late).sum()), "miss_loads": int((take & ~late).sum()),
            "late_stall_cycles": float(stall[take & late].sum()),
            "miss_stall_cycles": float(stall[take & ~late].sum()),
            "age_p50_cycles": float(np.median(delay)) if len(delay) else None,
            "age_p90_cycles": float(np.percentile(delay, 90)) if len(delay) else None,
            **audit,
        })
    if sum(row["residual_loads"] for row in rows) != len(lines):
        raise ValueError("lifecycle classes do not partition the residual set")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=STUDY / "raw/m9/pcid_v1/runs")
    ap.add_argument("--window", required=True, help="e.g. gap_bc_kron20__o0")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--lookback", type=int, default=1024, help="maximum age in cycles")
    ap.add_argument("--out", required=True, type=Path, help="new CSV path")
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9_]+__o[0-9]+", args.window) or not ARM.fullmatch(args.arm):
        ap.error("expected one window and one M9 arm")
    if args.lookback <= 0 or args.out.suffix != ".csv":
        ap.error("expected a positive lookback and .csv output")
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = attribute(args.runs, args.window, args.arm, args.lookback)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()
