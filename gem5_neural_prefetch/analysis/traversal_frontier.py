#!/usr/bin/env python3
"""Output feasibility on common residual demands. No learned choices or replayed IPC.

Compare a relative address set at commit, pages from recent commits, and one
transform of a field visible at L2 fill. See measurement/traversal/frontier.md.
"""
import argparse
from pathlib import Path
import numpy as np

from traversal_context import hashes
from traversal_fields import field_values, profile
from traversal_score import STUDY, Snapshot, residual, write_csv
from np_relations import transform
from np_streams import Capture

HORIZON = 1024
DELAY = (0, 4, 16, 32, 64, 128, 256)
LEAD = (32, 128, 256)
DEFAULT = "m9_all_d64_h2_w4_b2"


def bounds(lines, issue, valid, idx, span):
    """No intervening load to this virtual line, including non-residual loads."""
    rows = np.flatnonzero(valid)
    order = rows[np.lexsort((rows, issue[rows], lines[rows]))]
    now, old = order[1:], order[:-1]
    same = lines[now] == lines[old]
    lower = np.zeros(len(lines), dtype=np.int64)
    lower[now[same]] = issue[old[same]] + 1
    return np.maximum(lower[idx], issue[idx] - span)


def direct(lines, commit, targets, earliest, when, thin):
    """First usable commit for each output space, ignoring prediction errors.

    A page may still be in the last 16 committed load slots at the first
    eligible trigger even if its insertion was earlier than that trigger.
    """
    n = len(when)
    relative, pages = np.full((2, n), -1, dtype=np.int64)
    start = np.searchsorted(commit, earliest)
    end = np.searchsorted(commit, when)
    selected = np.arange(len(commit), dtype=np.int64)
    # Receive one trigger every thin commits. The state still sees all loads.
    next_tick = selected + (-selected % thin)
    for lo in range(0, n, 2048):
        hi = min(n, lo+2048)
        a = np.maximum(0, start[lo:hi]-15)
        length = np.maximum(end[lo:hi]-a, 0)
        row = np.repeat(np.arange(lo, hi), length)
        j = a[row-lo] + np.arange(len(row)) - np.repeat(np.cumsum(length)-length, length)
        dist = np.abs(targets[row]-lines[j])
        ok = (j >= start[row]) & (dist > 0) & (dist <= 64) & (j % thin == 0)
        np.maximum.at(relative, row[ok], when[row[ok]] - commit[j[ok]])
        same_page = (targets[row] >> 6) == (lines[j] >> 6)
        r, s = row[same_page], j[same_page]
        eligible = np.maximum(start[r], s)
        keep = eligible < len(commit)
        r, s, t = r[keep], s[keep], next_tick[eligible[keep]]
        ok = (t < end[r]) & (t-s < 16)
        np.maximum.at(pages, r[ok], when[r[ok]] - commit[t[ok]])
    return relative, pages


def plans(fills, bank, targets, earliest, when, split, on_match=None):
    """Use exact integer transforms of aligned fields. Keep the largest lead."""
    best = np.full(len(when), -1, dtype=np.int64)
    if not len(targets):
        return best
    by = np.lexsort((when, targets))
    distinct, dense = np.unique(targets[by], return_inverse=True)
    span = int(when.max()) - split
    bits = span.bit_length()
    if len(distinct).bit_length() + bits > 64:
        raise ValueError("cannot pack target and time without loss")
    keys = (dense.reshape(-1).astype(np.uint64) << bits) | (when[by]-split).astype(np.uint64)
    for lo in range(0, len(fills), 8192):
        f = fills[lo:lo+8192]
        for rel in bank:
            values = field_values(f, rel.width)
            candidate = (transform(values, rel.shift) + np.uint64(rel.base)) >> 6
            group = np.minimum(np.searchsorted(distinct, candidate), len(distinct)-1)
            i, j = np.nonzero(distinct[group] == candidate)
            if not len(i):
                continue
            sample = f[i, 0].astype(np.int64)
            key = (group[i, j].astype(np.uint64) << bits) | (sample - split).astype(np.uint64)
            pick = by[np.minimum(np.searchsorted(keys, key, side="right"), len(by)-1)]
            ok = ((targets[pick] == candidate[i, j]) & (sample >= earliest[pick]) &
                  (sample < when[pick]))
            lead = when[pick[ok]] - sample[ok]
            np.maximum.at(best, pick[ok], lead)
            if on_match is not None and len(lead):
                on_match(lo + i[ok], pick[ok], lead)
    return best


def dataset(runs, window, arm, cuts):
    """Return one set of evaluation targets with prefix-only relation banks."""
    if not cuts or any(c < 2 for c in cuts):
        raise ValueError("the profile cannot extend past the first half")
    base = Snapshot(runs / f"{window}__nopf", "nopf")
    trial = Snapshot(runs / f"{window}__{arm}", arm)
    trial.verify(base)
    cap = Capture(base.run / "capture")
    timed = Capture(trial.run / "capture")
    need = base.original & residual(trial.outcome)
    issue, stall, period = trial.t_issue, trial.stall, trial.period
    address = trial.counts["v1_address_hash"]
    del trial, base
    data = cap.stream("load").read()
    if hashes(data)[0] != address:
        raise ValueError("NoPF and M9 load address sequence differs")
    commit = timed.stream("load_time").column("t_commit").astype(np.int64)
    if np.any(np.diff(commit) < 0):
        raise ValueError("nonmonotonic commit time")
    split = int(commit[len(commit)//2])
    prefixes = [int(np.searchsorted(commit, commit[len(commit)//c])) for c in cuts]
    load = {name: data[:, i] for i, name in enumerate(cap.stream("load").columns)}
    edges = np.memmap(cap.folder / "edges.u64le", mode="r", dtype="<u8", shape=(len(data), 10))
    banks = {c: profile(load, edges, p, 8) for c, p in zip(cuts, prefixes)}
    lines = (data[:, 2] >> 6).astype(np.int64)
    del load, edges, data
    valid = (issue > 0) & (issue <= commit)
    span = period * HORIZON
    idx = np.flatnonzero(need & valid & (issue >= split + span))
    earliest = bounds(lines, issue, valid, idx, span)
    target, when, weight = lines[idx], issue[idx], stall[idx]
    del stall, issue, valid, need
    arrivals = timed.stream("fill_content").read()
    begin, end = np.searchsorted(arrivals[:, 0], [split, int(when.max()) if len(when) else split])
    return (lines, commit, target, earliest, when, weight, period, split,
            arrivals, int(begin), int(end), banks)


def analyze(runs, window, arm):
    (lines, commit, target, earliest, when, weight, period, split,
     arrivals, begin, end, banks) = dataset(runs, window, arm, (4,))
    bank = banks[4]
    fields = plans(arrivals[begin:end], bank, target, earliest, when, split)
    del arrivals
    rows = []
    for thin in (1, 4, 16):
        delta, page = direct(lines, commit, target, earliest, when, thin)
        for service in LEAD:
            for latency in DELAY:
                threshold = (service + latency) * period
                relative = delta >= threshold
                directory = page >= threshold
                # Charge one 10-cycle field read and one 2-cycle link.
                field = fields >= threshold + 12 * period
                direct_set = relative | directory
                masks = dict(relative=relative, directory=directory, direct=direct_set,
                             field=field, direct_only=direct_set & ~field,
                             field_only=field & ~direct_set, both=field & direct_set,
                             neither=~(direct_set | field))
                row = dict(window=window, arm=arm, commit_stride=thin,
                           service_cycles=service, extra_cycles=latency, relations=len(bank),
                           commits=int((commit[::thin]>=split).sum()), fills=int(end-begin),
                           targets=len(target), stall=float(weight.sum()))
                for name, mask in masks.items():
                    row[name] = int(mask.sum())
                    row[name + "_stall"] = float(weight[mask].sum())
                assert sum(row[x] for x in ("field_only", "direct_only", "both", "neither")) == len(target)
                rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=STUDY / "raw/m9/pcid_v1/runs")
    p.add_argument("--window", required=True)
    p.add_argument("--arm", default=DEFAULT)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.exists() or any(Path(n).name != n for n in [args.window, args.arm]):
        p.error("provide one window, one arm and a fresh --out path")
    rows = analyze(args.runs, args.window, args.arm)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()
