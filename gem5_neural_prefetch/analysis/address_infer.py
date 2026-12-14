"""Reproduce A from the frozen trigger stream without using the demand graph.

The selected design fits under the parallel six-cycle gate in this model.
Use the full replay for tests with different timing or queued work.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import numpy as np
from address_data import DATA, EARLY, FROZEN, KEY, OUT, WINDOWS, write
from address_history import NAMES, SCALE, read_history
from address_runtime import build, choose, clocks, ranked
from frozen_indicator import CACHE, check_streams, digest, inputs, verify


def score_tree(x, nodes):
    ids = np.zeros(len(x), "i")
    a = np.asarray(nodes)
    while (a[ids, 0] >= 0).any():
        f, c, left, r, _v = a[ids].T
        ids = np.where(f < 0, ids, np.where(x[np.arange(len(x)), f] <= c, left, r))
    return a[ids, 4].astype("u1")


def run(w, save_lines=False):
    cfg = json.loads((OUT / "predictor.json").read_text())
    p = cfg["decision"]["neural"]
    m = cfg["model"]
    c = cfg["cost"]
    tree = json.loads((OUT / "confidence.json").read_text())
    assert cfg["gate"] == KEY
    assert max(c["latency"] + p["extra"], tree["depth"]) <= FROZEN["gate"]["decision"]
    assert c["ii"] <= FROZEN["gate"]["query_ii"]
    row = WINDOWS[w]
    check_streams(row, CACHE / KEY)
    for k in ["anchors.bin", "signals.bin"]:
        verify(inputs(w)[k], row["input_sha256"][k])
    meta, x, _ = read_history(w)
    t, used = clocks(w, meta["event"])
    assert np.all(np.diff(t) >= c["ii"])
    cols = [NAMES.index(n) for n in m["names"]]
    assert tree["names"] == m["names"]
    raw = x[:, cols]
    rank = ranked(raw / SCALE[cols], m, p["k"], verify=True)
    allow = score_tree(raw, tree["nodes"]) >= tree["cut"]
    lines = meta["line"]
    folder = DATA / w
    entry = {
        "window": w,
        "phase": "early" if w in EARLY else "later",
        "queried": len(t),
        "admitted": len(used),
        "parallel_macs": len(t) * c["macs"],
        "feature_hash": digest(folder / "features.bin"),
        "meta_hash": digest(folder / "history_meta.bin"),
    }
    for name, can in [("all", np.ones(len(meta), bool)), ("confidence", allow)]:
        delta = choose(lines, rank, can, p["depth"])
        if name == "all" and w not in EARLY:
            assert np.array_equal(delta, np.fromfile(folder / f"neural_{cfg['seed']}.i8", "i1"))
        line = np.where(delta == 0, 0, lines.astype("i8") + delta).astype("<u8")
        if save_lines:
            line.tofile(folder / f"{name}_lines.u64")
        entry[name + "_sent"] = int(np.count_nonzero(delta))
        entry[name + "_sha256"] = sha256(line.tobytes()).hexdigest()
    return entry


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument(
        "--save-lines",
        action="store_true",
        help="Write virtual line IDs in admitted C order, zero means skip",
    )
    p.add_argument(
        "--record", action="store_true", help="Record initial hashes in an empty report directory"
    )
    args = p.parse_args()
    build()
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda w: run(w, args.save_lines), WINDOWS))
    if args.record:
        if (OUT / "inference.csv").exists():
            raise FileExistsError("A reference already exists")
        write("inference", rows)
    else:
        import csv

        with (OUT / "inference.csv").open() as f:
            previous = list(csv.DictReader(f))
        if previous != [{k: str(v) for k, v in r.items()} for r in rows]:
            raise ValueError("Predicted addresses or input features changed")
    print(len(rows), "windows,", sum(r["admitted"] for r in rows), "decisions verified")


if __name__ == "__main__":
    main()
