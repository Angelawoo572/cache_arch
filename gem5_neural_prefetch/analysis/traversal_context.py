#!/usr/bin/env python3
"""Held-out, non-neural residual line-set probe. See measurement/traversal/context.md."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from traversal_score import STUDY, Snapshot, residual, share, write_csv
from np_streams import Capture

RADIUS = 64
OFFSETS = np.r_[np.arange(-RADIUS, 0), np.arange(1, RADIUS + 1)]
CAPACITY, MIN_COUNT, WIDTH = 1024, 32, 2
SEED, HISTORY = 3957, 16

# Recompute the two post-November FNV-1a digests when the NoPF manifest
# only contains one interleaved hash. S2 is little-endian, five uint64s.
FNV_SOURCE = r"""
#include <cstdint>
#include <cstdio>
#include <cinttypes>
int main() {
    uint64_t a = 14695981039346656037ULL, v = a;
    unsigned char block[4096][40];
    size_t n;
    while ((n = std::fread(block, 40, 4096, stdin))) {
        for (size_t i = 0; i < n; ++i) {
            auto r = block[i];
            r[25] &= 3; // size_flags & 0x3ff
            for (int k = 26; k < 32; ++k) r[k] = 0;
            for (int k = 8; k < 32; ++k) a = (a ^ r[k]) * 1099511628211ULL;
            for (int k = 32; k < 40; ++k) v = (v ^ r[k]) * 1099511628211ULL;
        }
    }
    if (std::ferror(stdin)) return 1;
    std::printf("%016" PRIx64 " %016" PRIx64 "\n", a, v);
}
"""


def hashes(rows):
    if rows.ndim != 2 or rows.shape[1] != 5:
        raise ValueError("expected five S2 words per row")
    with tempfile.TemporaryDirectory(dir=STUDY) as tmp:
        exe = Path(tmp) / "s2_hash"
        subprocess.run(["c++", "-O2", "-std=c++17", "-x", "c++", "-", "-o", str(exe)],
                       text=True, input=FNV_SOURCE, check=True, env=dict(os.environ, TMPDIR=tmp))
        data = np.ascontiguousarray(rows, dtype="<u8")
        proc = subprocess.run([str(exe)], input=memoryview(data).cast("B"),
                              stdout=subprocess.PIPE, check=True)
    return tuple(proc.stdout.decode().split())


def fingerprint(*parts):
    """64-bit context tags. Bound table capacity separately using train support."""
    h = np.zeros(len(parts[0]), dtype=np.uint64)
    for col in parts:
        h ^= np.asarray(col, dtype=np.uint64) + np.uint64(0x9e3779b97f4a7c15)
        h = (h ^ (h >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
        h = (h ^ (h >> 27)) * np.uint64(0x94d049bb133111eb)
        h ^= h >> 31
    return h


def operands(block, pos, width):
    """Use only this committed uop and earlier committed integer writers."""
    pc, meta, src, dst, _ = block.T
    take = pos[:, None] - np.arange(1, HISTORY + 1)
    older = np.maximum(take, 0)
    fields = lambda x, n: (x[:, None] >> (np.arange(n, dtype=np.uint64) * 16)) & 65535
    roles = fields(src[pos], 4)
    dsts = fields(dst[pos], 2)
    previous = np.where(pos > 0, (meta[older[:, 0]] >> 8) & 0x7fff, 0xffff)
    # Include operation class, micro-PC, control flags, register counts,
    # operand presence and width. Never include the destination value.
    semantics = fingerprint(meta[pos] & np.uint64(0xffff007fffff), width, previous,
                            (roles != 65535) @ np.array([1, 2, 4, 8]),
                            (dsts != 65535) @ np.array([1, 2]))
    # For each source keep only its closest writer. A closer same-PC
    # writer kills an older cross-PC definition of that register.
    dest = dst[older]
    hits = ((roles[:, :, None] == (dest[:, None, :] & 65535)) |
            (roles[:, :, None] == ((dest[:, None, :] >> 16) & 65535)))
    hits &= (roles[:, :, None] != 65535) & (take[:, None, :] >= 0)
    distance = np.argmax(hits, axis=2)
    writer = pos[:, None] - 1 - distance
    known = np.any(hits, axis=2) & (pc[np.maximum(writer, 0)] != pc[pos, None])
    lag = np.where(known, distance + 1, HISTORY + 1)
    slot = np.argmin(lag, axis=1)
    delta = lag.min(axis=1)
    w = np.maximum(pos - delta, 0)
    edge = fingerprint(pc[w], (meta[w] >> 8) & 255, slot, np.minimum(delta, 5))
    return semantics, np.where(delta <= HISTORY, edge, np.uint64(0))


def uop_context(stream, positions, pc, width):
    """Keep a 16-uop prefix across decompression chunks."""
    if len(positions) != len(pc) or np.any(np.diff(positions) <= 0):
        raise ValueError("unaligned load/uop ordinals")
    sem = np.empty(len(pc), dtype=np.uint64)
    edge = np.empty_like(sem)
    tail = np.empty((0, 5), dtype="<u8")
    if len(positions) and (positions[0] < 0 or positions[-1] >= stream.rows):
        raise ValueError("S2 points outside S1")
    chunk = 262144
    for lo in range(0, stream.rows, chunk):
        hi = min(lo + chunk, stream.rows)
        data = np.vstack((tail, stream.read(lo, hi)))
        group = slice(*np.searchsorted(positions, [lo, hi]))
        pos = positions[group] - lo + len(tail)
        if len(pos):
            if (not np.array_equal(data[pos, 0], pc[group]) or
                    not np.all((data[pos, 1] & (1 << 16)) != 0)):
                raise ValueError("S1/S2 load identity mismatch")
            sem[group], edge[group] = operands(data, pos, width[group])
        tail = data[-HISTORY:].copy()
    return sem, edge


def address_context(load, pick):
    """Within 16 previous loads, find the two most recent same-PC accesses."""
    here = load[pick, 1]
    addr = load[:, 2].astype(np.int64)
    p, q = np.full(len(pick), -1), np.full(len(pick), -1)
    for lag in range(1, HISTORY + 1):
        before = pick - lag
        same = (before >= 0) & (load[np.maximum(before, 0), 1] == here)
        q = np.where(same & (p >= 0) & (q < 0), before, q)
        p = np.where(same & (p < 0), before, p)
    delta = addr[pick] - addr[np.maximum(p, 0)]
    steady = (q >= 0) & (delta == addr[np.maximum(p, 0)] - addr[np.maximum(q, 0)])
    bucket = np.searchsorted([-4096, -64, -8, -4, 0, 1, 5, 9, 65, 4097], delta)
    return fingerprint((addr[pick] & 63) // 8, np.where(p >= 0, bucket, 11), steady)


def contexts(load, pick, stream, same_values):
    pc = load[pick, 1]
    flags = load[pick, 3]
    sem, edge = uop_context(stream, load[pick, 0].astype(np.int64), pc, flags & 255)
    history = address_context(load, pick)
    prev = np.where(pick > 0, load[np.maximum(pick - 1, 0), 1], np.uint64(0))
    tags = {"bias": np.zeros_like(pc), "sem": sem, "pc": pc, "addr": history,
            "pc_addr": fingerprint(pc, history)}
    base = tags["pc_addr_sem"] = fingerprint(pc, history, sem)
    tags["pc_addr_sem_prev_pc"] = fingerprint(base, prev)
    tags["pc_addr_sem_edge"] = fingerprint(base, edge)
    if same_values:
        value = load[pick, 4]
        valid = ((flags & 0x700) == 0) & np.isin(flags & 255, [1, 2, 4, 8])
        size = np.searchsorted([1, 2, 256, 65536, 1 << 24, 1 << 32, 1 << 48], value,
                               side="right")
        shape = np.where(valid, size * 2 + ((value & 7) == 0), 16)
        tags["pc_addr_sem_value"] = fingerprint(base, shape)
        tags["pc_addr_sem_edge_value"] = fingerprint(base, edge, shape)
    return tags, edge != 0


def split_events(commit, sample, finish, tap, horizon):
    cut = int(commit[len(commit) // 2])
    deadline = commit[sample] + tap + horizon
    fit = deadline < cut
    test = (commit[sample] >= cut) & (deadline <= finish)
    if not fit.any() or not test.any():
        raise ValueError("need complete fit and test horizons")
    return sample[fit | test], int(fit.sum()), cut


def labels(tick, anchor, issue, commit, line, horizon, lead):
    """Match future residuals by strictly later issue, dedup every trigger/line."""
    order = np.argsort(issue, kind="stable")
    onset = issue[order]
    start = np.searchsorted(onset, tick, side="right")
    stop = np.searchsorted(onset, tick + horizon, side="right")
    short, total = np.zeros((2, len(tick)), dtype=np.int64)
    pairs = []
    for lo in range(0, len(tick), 4096):
        hi = min(lo + 4096, len(tick))
        size = stop[lo:hi] - start[lo:hi]
        row = np.repeat(np.arange(lo, hi), size)
        index = start[row] + np.arange(len(row)) - np.repeat(np.cumsum(size) - size, size)
        load = order[index]
        # Include only labels settled by the deadline. A stable sort
        # retains issue order within the trigger and target line.
        ok = commit[load] <= tick[row] + horizon
        row, load = row[ok], load[ok]
        if not len(row):
            continue
        by = np.lexsort((line[load], row))
        row, load = row[by], load[by]
        first = np.r_[True, (np.diff(row) != 0) | (np.diff(line[load]) != 0)]
        row, load = row[first], load[first]
        late = issue[load] - tick[row] < lead
        short[lo:hi] = np.bincount(row[late] - lo, minlength=hi-lo)
        total[lo:hi] = np.bincount(row[~late] - lo, minlength=hi-lo)
        delta = line[load] - anchor[row]
        good = ~late & (np.abs(delta) <= RADIUS) & (delta != 0)
        pairs.append((row[good], np.searchsorted(OFFSETS, delta[good]), load[good]))
    if pairs:
        links = tuple(np.concatenate(v) for v in zip(*pairs))
    else:
        links = (np.empty(0, dtype=np.int64),) * 3
    return short, total, links


def evaluate(keys, nfit, total, links, stall, threshold):
    """Count prefix support per offset, freeze, then emit up to two lines."""
    m = len(OFFSETS)
    tags, counts = np.unique(keys[:nfit], return_counts=True)
    top = np.argsort(-counts, kind="stable")[:CAPACITY]
    keep = np.sort(tags[top[counts[top] >= MIN_COUNT]])
    index = np.searchsorted(keep, keys)
    cold = len(keep)
    if cold:
        index[keep[np.minimum(index, cold - 1)] != keys] = cold
    n = np.bincount(index[:nfit], minlength=cold+1)
    event, offset, demand = links
    fit = event < nfit
    flat = index[event] * m + offset
    y = np.bincount(flat[fit], minlength=(cold+1)*m).reshape(-1, m)
    # For the log score an unseen context falls back to the global rate.
    prior = (y.sum(axis=0) + 1) / (nfit + 2)
    prob = (y + prior) / (n[:, None] + 1)
    prob[cold] = prior
    top = np.argsort(-y, axis=1, kind="stable")[:, :WIDTH]
    active = (y > 0) & (y >= threshold * n[:, None])
    active[cold] = False
    chosen = np.zeros_like(active)
    np.put_along_axis(chosen, top, True, axis=1)
    chosen &= active
    preds = chosen.sum(axis=1)[index[nfit:]]
    hit = chosen.ravel()[flat[~fit]]
    on_target = total[nfit:]
    unique = np.unique(demand[~fit][hit])
    tp, issued = int(hit.sum()), int(preds.sum())
    want = int(on_target.sum())
    reachable = int((~fit).sum())
    negatives = -np.log2(1-prob).sum(axis=1)[index[nfit:]].sum()
    p = prob.ravel()[flat[~fit]]
    bits = (negatives + np.log2((1-p)/p).sum()) / len(preds)
    return dict(fit_contexts=len(tags), retained_contexts=cold,
                supported_test_events=int((index[nfit:] != cold).sum()),
                test_events=len(preds), empty_targets=int((on_target == 0).sum()),
                no_prediction=int((preds == 0).sum()),
                no_prediction_with_targets=int(((preds == 0) & (on_target > 0)).sum()),
                targets=want, reachable=reachable, unreachable=want-reachable,
                predicted=issued, hits=tp, wrong=issued-tp, misses=want-tp,
                misses_on_abstention=int(on_target[preds == 0].sum()),
                precision=share(tp, issued), recall=share(tp, want),
                reachable_recall=share(tp, reachable), bits_per_event=float(bits),
                distinct_load_hits=len(unique), hit_stall_cycles=float(stall[unique].sum()))


def analyze(runs, window, name, tap=4, horizon=1024, lead=128, threshold=1/32):
    base = Snapshot(runs / f"{window}__nopf", "nopf")
    arm = Snapshot(runs / f"{window}__{name}", name)
    arm.verify(base)
    cap, timed = Capture(base.run / "capture"), Capture(arm.run / "capture")
    needed = base.original & residual(arm.outcome)
    period, finish = arm.period, int(arm.counts["finish_tick"])
    digests = (arm.counts.get("v1_address_hash"), arm.counts.get("load_value_hash"))
    base_digests = (base.counts.get("v1_address_hash"), base.counts.get("load_value_hash"))
    issue, stall = arm.t_issue, arm.stall
    del base, arm
    load = cap.stream("load").read()
    uops = cap.stream("uop")
    commit = timed.stream("load_time").column("t_commit").astype(np.int64)
    if (len(load) != len(commit) or len(commit) < 2 or (np.diff(commit) < 0).any()
            or uops.rows != cap.counts["committed_uops"] or commit[-1] > finish):
        raise ValueError("invalid S1/S2/S4 sizes or timing")
    if None in base_digests:
        base_digests = hashes(load)
    if digests[0] != base_digests[0]:
        raise ValueError("V1 PC/VA/size hash differs or unavailable for reference")
    same = digests[1] == base_digests[1]
    rng = np.random.default_rng(SEED)
    sample = np.flatnonzero(rng.integers(16, size=len(commit), dtype=np.uint8) == 0)
    pick, nfit, split = split_events(commit, sample, finish, tap*period, horizon*period)
    tags, edges = contexts(load, pick, uops, same)
    valid = needed & (issue > 0) & (issue <= commit)
    line = (load[:, 2] >> 6).astype(np.int64)
    tick = commit[pick] + tap*period
    short, total, links = labels(tick, line[pick], issue[valid], commit[valid], line[valid],
                                 horizon*period, lead*period)
    test_demands = valid & (issue >= split)
    details = dict(window=window, arm=name, tap_cycles=tap, horizon_cycles=horizon,
                   lead_cycles=lead, min_probability=threshold, split_tick=split,
                   same_load_values=same, fit_events=nfit, excluded_events=len(sample)-len(pick),
                   test_cross_pc_edges=int(edges[nfit:].sum()),
                   test_short_lead=int(short[nfit:].sum()),
                   test_residual_loads=int(test_demands.sum()),
                   test_stall_cycles=float(stall[test_demands].sum()),
                   residual_invalid_timing=int((needed & ~valid).sum()))
    return [dict(**details, context=k, **evaluate(v, nfit, total, links, stall[valid], threshold))
            for k, v in tags.items()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=STUDY / "raw/m9/pcid_v1/runs")
    parser.add_argument("--window", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tap", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=1024)
    parser.add_argument("--lead", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=1/32)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9_]+__o[0-9]+", args.window) or not re.fullmatch(r"[a-z0-9_]+", args.arm):
        parser.error("expected one exact window and one arm name")
    if args.tap < 0 or not 0 <= args.lead < args.horizon or not 0 <= args.threshold <= 1:
        parser.error("invalid tap, lead, horizon or threshold")
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = analyze(args.runs, args.window, args.arm, args.tap, args.horizon,
                   args.lead, args.threshold)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()
