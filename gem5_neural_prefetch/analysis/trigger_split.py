"""Attribute M10 joint gaps on split loads to individual lines for evaluation.

A load with two spans has one issue tick and one stall weight. Classify its
miss or late-merge events by line, then count that weight only once. These
retrospective labels never supply a replay input or a translation.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from traversal_lifecycle import PHYSICAL, blocks
from warning_extract import ROOT, write_rows
from trigger_extract import RAW, REPORT, UNSET, read
from np_streams import EV_MISS, Capture, cache_fields


def split_lines(cap, run, loads, ids):
    # S4 physical address is the first byte of the architectural load.
    # Use sequence identity in this execution, even on a page crossing.
    seq = cap.stream("load_time").column("seq")[ids]
    assert np.all(seq[1:] > seq[:-1])
    va, pa, commit = loads[ids, 1] >> 6, loads[ids, 2] >> 6, loads[ids, 6]
    crossing = (va & 63) == 63
    lines = np.zeros(len(ids), np.uint8)
    sources = np.zeros(len(ids), np.uint8)
    second_min = np.full(len(ids), UNSET, dtype="<u8")
    second_max = np.zeros(len(ids), dtype="<u8")
    virtual = np.zeros(len(ids), bool)
    if not len(ids):
        return lines, crossing, virtual, sources

    def add(stamp, owner, physical, kind, vline=None):
        j = np.minimum(np.searchsorted(seq, owner), len(ids) - 1)
        take = (seq[j] == owner) & (stamp <= commit[j])
        j, physical = j[take], physical[take]
        first = physical == pa[j]
        # A split access here spans exactly two physical lines. Inside a
        # page, the second is adjacent. At a page boundary the other line
        # must have offset zero, but its page number need not be adjacent.
        same_page = ~crossing[j] & (physical == pa[j] + 1)
        across = crossing[j] & ((physical & 63) == 0) & ~first
        second = same_page | across
        if vline is not None:
            v = vline[take]
            virtual[j[second & (v == va[j] + 1)]] = True
        np.minimum.at(second_min, j[second], physical[second])
        np.maximum.at(second_max, j[second], physical[second])
        np.bitwise_or.at(lines, j, np.where(first, 1, np.where(second, 2, 4)).astype(np.uint8))
        sources[j] |= kind

    stream = cap.stream("cache")
    for lo in range(0, stream.rows, 524288):
        a = stream.read(lo, lo + 524288)
        f = cache_fields(a[:, 1])
        demand = ~(f["inst"] | f["evict"] | f["hwpf"] | f["swpf"] | f["write"])
        m = a[demand & (f["level"] == 2) & (f["event"] == EV_MISS)]
        add(m[:, 0], m[:, 4], m[:, 2], 1, m[:, 3])
    n = json.loads((run / "m5out/m9.json").read_text())["s7_rows"]
    for block in blocks(run / "m5out", n):
        code = block[:, 1]
        late = block[(((code >> 8) & 255) == 6) & ((code >> 16) == 2)]
        assert np.all(np.isin(late[:, 1] & 255, [1, 2]))
        assert np.all(late[:, 4] & PHYSICAL)
        add(late[:, 0], late[:, 5], late[:, 4] & ~PHYSICAL, 2)
    ambiguous = ((lines & 2) != 0) & (second_min != second_max)
    lines[ambiguous | (loads[ids, 2] == UNSET) | (loads[ids, 4] == 0)] = 4
    assert np.array_equal(sources, loads[ids, 9] & 3)
    return lines, crossing, virtual, sources


def score(row):
    win, period = row["window"], int(row["period"])
    run = ROOT / win
    cap = Capture(run / "capture")
    loads = np.memmap(RAW / win / "load.bin", dtype="<u8", mode="r").reshape(-1, 10)
    gap = (loads[:, 9] & 3) != 0
    split = (cap.stream("load").column("size_flags") & 256) != 0
    invalid = loads[:, 4] == 0
    excluded = invalid | ((loads[:, 1] & 63) + loads[:, 4] > 64)
    assert np.array_equal(excluded, invalid | split)
    assert int(split.sum()) == int(row["split"]) and int(gap.sum()) == int(row["gaps"])
    ids = np.flatnonzero(split & gap)
    lines, crosses, virtual, sources = split_lines(cap, run, loads, ids)
    assert np.all(np.isin(lines, [1, 2, 3]))
    fragments = np.ones(len(loads), dtype=np.uint8)
    fragments[ids] = lines
    fragments.tofile(RAW / win / "fragments.bin")
    result = {"window": win, "period": period, "loads": len(loads), "gaps": int(gap.sum())}

    def count(name, members):
        result[name] = len(members)
        result[name + "_stall_ticks"] = int(loads[members, 8].sum())

    count("excluded", np.flatnonzero(excluded))
    count("excluded_gap", np.flatnonzero(gap & excluded))
    count("invalid_nonsplit_gap", np.flatnonzero(gap & invalid & ~split))
    count("split_gap", ids)
    count("first_only", ids[lines == 1])
    count("second_only", ids[lines == 2])
    count("both", ids[lines == 3])
    count("unknown", ids[~np.isin(lines, [1, 2, 3])])
    for suffix in ("", "_stall_ticks"):
        total = sum(result[s + suffix] for s in ("first_only", "second_only", "both", "unknown"))
        assert total == result["split_gap" + suffix]
        assert total + result["invalid_nonsplit_gap" + suffix] == result["excluded_gap" + suffix]
    second = np.isin(lines, [2, 3])
    result["split_miss"] = int(np.count_nonzero(sources & 1))
    result["split_late"] = int(np.count_nonzero(sources & 2))
    result["cross_page"] = int(crosses.sum())
    result["second_cross_page"] = int((second & crosses).sum())
    result["second_cross_page_confirmed_va"] = int((second & crosses & virtual).sum())
    print(win, len(ids), result["unknown"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(score, read(REPORT / "extraction.csv")))
    write_rows(REPORT / "split.csv", rows)
