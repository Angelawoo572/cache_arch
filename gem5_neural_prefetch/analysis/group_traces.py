"""Replay each address subset, then reconcile the partitions with intact execution."""

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import live
from brain_results import group, means
from group_profile import GROUPS, NAMES
from group_trials import OUT, PHASES, STUDY, WORK, read, write
from list_results import exact, key
from route_coverage import timing
from trace_io import read_trace

SOURCES = ("stride", "spp", "local", "root", "child", "d32")
ENGINE = STUDY.parent / ".runtime/brain/group_replay"


def geometry(path):
    params = json.loads((path / "config.json").read_text())
    l2 = params["board"]["cache_hierarchy"]["l2"]
    ways = int(l2["assoc"])
    sets, remainder = divmod(int(l2["size"]), 64 * ways)
    assert not remainder and sets and ways
    return sets, ways


def replay(row, dest, g, folder):
    demand = np.memmap(folder / "demands.bin", mode="r", dtype="<u8").reshape(-1, 2)
    assert len(demand) == len(g)
    # The two binary files are fresh chronological observations of THIS execution.
    # The same membership always applies to each corresponding retired load.
    output = dest / "source.u8"
    sets, ways = geometry(folder)
    # The input fields already live on disk. Keep this temporary interleaved
    # view in memory to avoid writing a second copy of every trace.
    with os.fdopen(os.memfd_create("group_demands"), "w+b") as packet:
        joint = np.memmap(packet, mode="w+", dtype="<u8", shape=(len(g), 3))
        joint[:, :2] = demand
        joint[:, 2] = g
        del joint
        fd = packet.fileno()
        result = subprocess.run(
            [
                ENGINE,
                f"/proc/self/fd/{fd}",
                folder / "fills.bin",
                str(len(NAMES)),
                str(sets),
                str(ways),
                output,
            ],
            pass_fds=(fd,),
            check=True,
            capture_output=True,
            text=True,
        )
    rows = list(csv.DictReader(io.StringIO(result.stdout)))
    assert [r["group"] for r in rows] == [str(i) for i in range(len(NAMES))] + ["intact"]
    assert sum(int(r["demands"]) for r in rows[:-1]) == int(rows[-1]["demands"])
    pairs = np.fromfile(output, "u1").reshape(-1, 2)
    assert len(pairs) == len(g) and pairs.max() <= len(SOURCES)
    assert not pairs[demand[:, 0] == 0].any()
    counts = np.bincount(g[pairs[:, 0] > 0], minlength=len(NAMES))
    assert counts.tolist() == [int(r["consumed"]) for r in rows[:-1]]
    assert int((pairs[:, 1] > 0).sum()) == int(rows[-1]["consumed"])
    (dest / "events.csv").write_text(result.stdout)
    for r in rows:
        r.update(arm=row["arm"], seed=row["seed"], window=row["window"], sets=sets, ways=ways)
        if r["group"] != "intact":
            r["group"] = NAMES[int(r["group"])]
    return pairs, rows


def analyze(row, metadata, do_replay, partition=GROUPS, namespace="replay"):
    a, s, w = key(row)
    folder = STUDY / row["run"] / "m5out"
    dest = WORK / namespace / a / s / w
    g = np.fromfile(partition / (w + ".u8"), "u1")
    assert hashlib.sha256(g).hexdigest() == metadata[w]["labels_sha256"]
    n = len(g)
    assert n == int(row["load_commits"])
    result = []
    tape = []
    columns = {}
    if do_replay:
        dest.mkdir(parents=True, exist_ok=True)
        pairs, tape = replay(row, dest, g, folder)
        for j, prefix in enumerate(("isolated", "intact")):
            for i, name in enumerate(SOURCES, 1):
                columns[prefix + "_" + name] = pairs[:, j] == i
            columns[prefix] = pairs[:, j] > 0
    # Open the evaluation labels only after the replay has finished.
    ref = source(w, n)
    fast = np.fromfile(DATA / (w + ".u8"), "u1")
    original = (fast & 32) > 0
    f = fast & 3
    y = live(row, ref)
    gap = original & np.isin(f, [1, 2])
    rob = read_trace(folder / "rob_head.bin", "<u4").reshape(-1, 8)
    actual = y == 0
    columns.update(
        committed=np.ones(n, dtype="u1"),
        original=original,
        gap=gap,
        fast_timely=original & (f == 0),
        timely=original & actual,
        late=original & (y == 1),
        missed=original & (y == 2),
        gained=original & (f != 0) & actual,
        lost=original & (f == 0) & ~actual,
        rescued=gap & actual,
        gap_pending=gap * rob[:, 1],
        gap_wait=gap * timing(row, ref) / int(row["period"]),
        pending=rob[:, 1],
        head=rob[:, :3].sum(axis=1),
    )
    if do_replay:
        # Keep the same chronology and interference. Restrict only the
        # scored rows, since the replay logs the first line of a split load.
        single = (ref[:, 4] > 0) & (((ref[:, 1] & 63) + ref[:, 4]) <= 64) & original
        columns["single"] = single
        columns["single_timely"] = single & actual
        for j, prefix in enumerate(("isolated", "intact")):
            ok = pairs[:, j] != 0
            columns[prefix + "_single"] = ok & single
            columns[prefix + "_original"] = ok & original
            columns[prefix + "_gap"] = ok & gap
            columns[prefix + "_also_seen"] = ok & original & actual
        columns["only_isolated"] = (pairs[:, 0] > 0) & (pairs[:, 1] == 0)
        columns["only_intact"] = (pairs[:, 0] == 0) & (pairs[:, 1] > 0)
    sums = {k: np.bincount(g, weights=v, minlength=len(NAMES)) for k, v in columns.items()}
    assert int(sums["pending"].sum()) == int(row["rob_pending"])
    for i, name in enumerate(NAMES):
        stats = {k: int(v[i]) if k != "gap_wait" else v[i] for k, v in sums.items()}
        result.append(dict(window=w, arm=a, seed=s, group=name, **stats))
    print(a, s, w, flush=True)
    return result, tape


def combine(data):
    for (a, s, g), items in group(data, "arm", "seed", "group").items():
        assert len(items) == len(read(OUT / "membership.csv"))
        data.append(
            dict(
                window="all",
                arm=a,
                seed=s,
                group=g,
                **{k: sum(r[k] for r in items) for k in list(items[0])[4:]},
            )
        )
    for r in data:
        r["net"] = r["gained"] - r["lost"]
        assert r["net"] == r["timely"] - r["fast_timely"]
        for k, denom in (
            ("timely", "original"),
            ("rescued", "gap"),
            ("isolated", "committed"),
            ("intact", "committed"),
            ("isolated_single", "single"),
            ("intact_single", "single"),
            ("single_timely", "single"),
            ("isolated_original", "original"),
            ("intact_original", "original"),
        ):
            if k in r:
                r[k + "_pct"] = 100 * r[k] / r[denom] if r[denom] else ""
    return list(means(data, ["window", "arm", "group"], list(data[0])[4:]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=[p for p in PHASES if p != "profile"])
    cli.add_argument("--jobs", type=int, default=2)
    opt = cli.parse_args()
    data = read(OUT / (opt.phase + ".csv"))
    assert exact(data).keys() == exact(read(OUT / (opt.phase + "_audit.csv"))).keys()
    metadata = {r["window"]: r for r in read(OUT / "membership.csv")}
    do_replay = opt.phase in ("head", "isolated")
    with ProcessPoolExecutor(opt.jobs) as pool:
        parts = list(pool.map(partial(analyze, metadata=metadata, do_replay=do_replay), data))
    rows = [r for v, _ in parts for r in v]
    averaged = combine(rows)
    write(OUT / (opt.phase + "_groups_by_seed.csv"), rows)
    write(OUT / (opt.phase + "_groups.csv"), averaged)
    if do_replay:
        write(OUT / (opt.phase + "_replay.csv"), [r for _, v in parts for r in v])


if __name__ == "__main__":
    main()
