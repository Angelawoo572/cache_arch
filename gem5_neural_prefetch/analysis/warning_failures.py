"""Describe Fast B2 failures using the same NoPF miss cohort as M9.

Everything here is retrospective. See measurement/warnings/failures.md.
"""

import argparse
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from traversal_context import FNV_SOURCE
from traversal_lifecycle import PHYSICAL, blocks
from traversal_opportunity import read, write
from traversal_persistence import check_snapshot
from traversal_rollup import arm_name, require
from traversal_score import STUDY, Snapshot, labels, residual
from np_streams import Capture

PATTERNS = ("cold", "same_line", "regular", "stable_break", "alternating", "irregular")
ROOT = STUDY / "raw/m9/pcid_v1"
FAST = arm_name("fast")
CONTROL = STUDY / "measurement/traversal/results"
SCRATCH = STUDY / "raw/m10/failures"


def patterns(pc, line):
    """Classify a retired load by the last four moves of its PC, including this one.

    Repeated lines have their own label and do not advance move history.
    The A,B,A,B and A,A,A,B cases have disjoint definitions.
    """
    order = np.argsort(pc, kind="stable")
    tag, x = pc[order], line[order].astype(np.int64)
    move = np.r_[True, (tag[1:] != tag[:-1]) | (x[1:] != x[:-1])]
    tag, x = tag[move], x[move]
    out = np.full(len(tag), PATTERNS.index("cold"), dtype=np.uint8)
    valid = tag[4:] == tag[:-4]
    step = np.diff(x)
    a, b, c, d = step[:-3], step[1:-2], step[2:-1], step[3:]
    steady = (a == b) & (b == c)
    out[4:] = np.select(
        [~valid, steady & (c == d), steady, (a == c) & (b == d) & (a != b)], [0, 2, 3, 4], default=5
    )
    result = np.full(len(line), PATTERNS.index("same_line"), dtype=np.uint8)
    result[order[move]] = out
    return result


def history(stream, seq, lines, issue, start):
    """S7 source by consumer sequence and physical line, plus first handoff by line.

    Warm survivors count as prior evidence. A missing handoff cannot establish
    the absence of an internal prediction. Issue at the same tick is too late.
    """
    require(np.all(seq[1:] > seq[:-1]), "non-monotonic load sequence")
    source = np.zeros(len(seq), np.uint8)
    targets, ids = np.unique(lines, return_inverse=True)
    first = np.full(len(targets), np.iinfo(np.int64).max, dtype=np.int64)
    for block in stream:
        unit, event = block[:, 1] & 255, block[:, 1] >> 8
        require(np.all((unit == 1) | (unit == 2)), "expected Fast only")
        require(np.all(block[:, 4] & PHYSICAL), "non-physical Fast event")
        line = block[:, 4] & ~PHYSICAL
        # First use with a timely S7 reason. A split consumer can have two sources.
        rows = np.flatnonzero(event == 6 + 256)
        if len(rows):
            consumer = block[rows, 5]
            pos = np.minimum(np.searchsorted(seq, consumer), len(seq) - 1)
            match = (seq[pos] == consumer) & (lines[pos] == line[rows])
            np.bitwise_or.at(source, pos[match], unit[rows[match]].astype(np.uint8))
        # Stage 4 is actual handoff. Stage 9 reasons 1 and 2 are outstanding
        # or resident at capture start. Reason 3 is only queued.
        rows = np.flatnonzero((event == 4) | (event == 9 + 256) | (event == 9 + 512))
        if len(rows):
            pos = np.minimum(np.searchsorted(targets, line[rows]), len(targets) - 1)
            match = targets[pos] == line[rows]
            ticks = np.where(event[rows] == 4, block[rows, 0].astype(np.int64), start - 1)
            np.minimum.at(first, pos[match], ticks[match])
    return source, (issue >= start) & (first[ids.reshape(-1)] >= issue)


def collect(job):
    window, expected, overlap, hash_exe = job
    name = window + "__"
    runs = ROOT / "runs"
    require((ROOT / "scored" / (name + "sweep_b2") / "verified.json").is_file(), window)
    nopf = Snapshot(runs / (name + "nopf"), "nopf")
    idx = np.flatnonzero(nopf.original)
    arm = Snapshot(runs / (name + FAST), FAST)
    arm.verify(nopf)
    check_snapshot(arm, idx, expected)
    (_, reasons, _), _sites = labels(nopf, arm, SCRATCH, STUDY / "raw/tools/np_slice")
    cross = reasons["value_cross_pc"][idx]
    del reasons, _sites
    load = Capture(nopf.run / "capture").stream("load").read()
    del nopf
    hashes = (
        subprocess.run([hash_exe], input=memoryview(load).cast("B"), stdout=subprocess.PIPE, check=True)
        .stdout.decode()
        .split()
    )
    require(hashes[0] == arm.counts["v1_address_hash"], window)
    aligned_values = hashes[1] == arm.counts["load_value_hash"]
    kind = patterns(load[:, 1], load[:, 2] >> 6)[idx]
    del load
    seq = Capture(arm.run / "capture").stream("load_time").column("seq")[idx]
    issue = arm.t_issue[idx]
    start = arm.counts["enable_tick"]
    source, absent = history(
        blocks(arm.run / "m5out", arm.stats["m9.s7_rows"]), seq, arm.paddr[idx] >> 6, issue, start
    )
    y, stall = arm.outcome[idx], arm.stall[idx]
    fail = residual(y)
    require(int((fail & cross).sum()) == int(overlap["residual_now"]), window)
    require(
        np.isclose(stall[fail & cross].sum(), float(overlap["residual_stall"]), atol=1e-4, rtol=1e-10),
        window,
    )
    require(
        np.isclose(stall[fail].sum(), float(expected["residual_stall_cycles"]), atol=1e-4, rtol=1e-10),
        window,
    )
    rows = []
    for number, pattern in enumerate(PATTERNS):
        chosen = kind == number
        res = chosen & fail
        timely, late, miss, other = (chosen & (y == i) for i in range(4))
        item = {
            "window": window,
            "kernel": window.split("_")[1],
            "pattern": pattern,
            "value_hash_match": aligned_values,
            "original": int(chosen.sum()),
            "timely": int(timely.sum()),
            "late": int(late.sum()),
            "miss": int(miss.sum()),
            "other": int(other.sum()),
            "residual": int(res.sum()),
            "residual_stall": float(stall[res].sum()),
            "late_stall": float(stall[late].sum()),
            "miss_stall": float(stall[miss].sum()),
            "cross_pc_residual": int((res & cross).sum()),
            "cross_pc_stall": float(stall[res & cross].sum()),
            "no_prior_handoff": int((res & absent).sum()),
            "no_prior_handoff_stall": float(stall[res & absent].sum()),
            "issue_unobserved": int((res & (issue < start)).sum()),
        }
        for i, label in enumerate(("untracked", "stride", "spp", "both")):
            item[label + "_timely"] = int((timely & (source == i)).sum())
        rows.append(item)
    require(sum(r["original"] for r in rows) == len(idx), window)
    print(window, len(idx), flush=True)
    return rows


def summarize(rows):
    result = []
    for key in ["ALL", *sorted({r["kernel"] for r in rows})]:
        for pattern in PATTERNS:
            data = [r for r in rows if r["pattern"] == pattern and (key == "ALL" or r["kernel"] == key)]
            totals = {
                k: sum(r[k] for r in data)
                for k in data[0]
                if k not in ("window", "kernel", "pattern", "value_hash_match")
            }
            result.append(dict(kernel=key, pattern=pattern, windows=len(data), **totals))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=STUDY / "measurement/warnings")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    SCRATCH.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
        exe = Path(folder) / "hash"
        subprocess.run(
            ["c++", "-O2", "-std=c++17", "-x", "c++", "-", "-o", exe],
            input=FNV_SOURCE,
            text=True,
            check=True,
        )
        expected, overlap = {}, {}
        for name, dest in (("windows", expected), ("mechanisms", overlap)):
            for row in read(CONTROL / (name + ".csv")):
                if row["arm"] != FAST or not row["workload"].startswith("gap_"):
                    continue
                if name == "mechanisms" and row["mechanism"] != "value_cross_pc":
                    continue
                key = row["workload"] + "__o" + row["offset"]
                require(key not in dest, key)
                dest[key] = row
        require(len(expected) == 16 and expected.keys() == overlap.keys(), "incomplete M9")
        jobs = [(w, expected[w], overlap[w], exe) for w in sorted(expected)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = [r for group in pool.map(collect, jobs) for r in group]
    write(args.out / "failure_windows.csv", rows)
    write(args.out / "failure_summary.csv", summarize(rows))


if __name__ == "__main__":
    main()
