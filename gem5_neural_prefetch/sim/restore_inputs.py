"""Rebuild the graph inputs needed for the load readiness experiment.

After the GAP build and gem5 setup, run from the study directory with sim
and analysis on PYTHONPATH. Checkpoint generation follows the original
marker and offsets. Only the later window of each program needs NoPF.

    python sim/restore_inputs.py checkpoint --jobs 8
    python sim/restore_inputs.py nopf --jobs 8
    python sim/restore_inputs.py verify --jobs 4  # reuse existing captures
"""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

from online_runs import RAW, STUDY, digest, windows, write
from transfer_inputs import length

DEST = RAW / "brain/critical/reference"


@lru_cache(None)
def archived(window):
    """Reference the earlier address sequence and the exact NoPF miss mask."""
    def lookup(path):
        with (STUDY / "measurement" / path).open() as f:
            (row,) = [r for r in csv.DictReader(f) if r["window"] == window]
        return row

    loads = lookup("triggers/extraction.csv")
    audit = lookup("brain/imp/runs_audit.csv")
    assert loads["nopf_miss"] == audit["original_misses"]
    return loads, audit


def validate_checkpoint(name, offset):
    from np_runs import CACHE, workload

    directory = RAW / "checkpoints" / name
    record = json.loads((directory / "checkpoints.json").read_text())
    spec = workload(name)
    assert record["binary"] == str(CACHE / spec["binary"]) and record["args"] == spec["args"]
    assert record["marker_seen"] and record["offsets_requested"] == spec["offsets"]
    assert [r["offset"] for r in record["taken"]] == spec["offsets"]
    assert offset in spec["offsets"]
    restored = directory / f"cpt_{offset}"
    assert (restored / "m5.cpt").is_file() and any(restored.glob("*.pmem")), restored


def extract(window):
    """Keep just the three address columns and the NoPF miss bit for each load."""
    import numpy as np
    from np_streams import Capture
    from transfer_links import BLOCK, load

    loads, audit = archived(window)
    cap = Capture(RAW / "runs" / (window + "__nopf") / "capture")
    assert cap.counts["v1_address_hash"] == loads["v1_address_hash"], window
    trace = load(window)
    n = int(loads["loads"])
    assert len(trace.pc) == n and trace.period == int(loads["period"])
    # Timing can differ between simulator builds. Keep a separate miss cohort
    # and expose both hashes. Every predictor uses the same local reference.
    assert len(trace.miss) == n and trace.miss.any()
    current = hashlib.sha256(trace.miss).hexdigest()

    # Read physical addresses from committed demand records, including split loads.
    ref = np.empty((n, 3), dtype="<u8")
    ref[:, 0], ref[:, 1] = trace.pc, trace.va
    timing = cap.stream("load_time")
    for start in range(0, n, BLOCK):
        ref[start : start + BLOCK, 2] = timing.read(start, start + BLOCK)[:, 1]

    path = DEST / window
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "loads.npy", ref)
    np.save(path / "miss.npy", trace.miss)
    from np_runs import CACHE, workload

    spec = workload(window.split("__")[0])
    row = dict(
        window=window, loads=n, v1_address_hash=cap.counts["v1_address_hash"],
        address_sha256=hashlib.sha256(ref).hexdigest(),
        binary_sha256=digest(CACHE / spec["binary"]),
        original_misses=int(trace.miss.sum()), original_sha256=current,
        previous_misses=audit["original_misses"], previous_sha256=audit["original_sha256"],
        same_misses=int(current == audit["original_sha256"]),
        same_values=int(cap.counts["load_value_hash"] == loads["fast_value_hash"]),
    )
    (path / "info.json").write_text(json.dumps(row, indent=2) + "\n")
    return row


@lru_cache(2)
def reference(window):
    """Return read-only [PC, VA, PA] rows and the original L2 demand miss mask."""
    import numpy as np

    loads, audit = archived(window)
    path = DEST / window
    ref = np.load(path / "loads.npy", mmap_mode="r")
    original = np.load(path / "miss.npy", mmap_mode="r")
    n = int(loads["loads"])
    assert ref.dtype == "<u8" and ref.shape == (n, 3)
    assert original.dtype == bool and original.shape == (n,)
    info = json.loads((path / "info.json").read_text())
    assert info["window"] == window and info["v1_address_hash"] == loads["v1_address_hash"]
    assert info["previous_sha256"] == audit["original_sha256"]
    assert hashlib.sha256(ref).hexdigest() == info["address_sha256"]
    assert hashlib.sha256(original).hexdigest() == info["original_sha256"], window
    return ref, original


def restore(phase, window):
    import np_runs

    name, raw = window.rsplit("__o", 1)
    offset = int(raw)
    if phase == "checkpoint":
        result = np_runs.take_checkpoints(name, force=False)
        if np_runs.report([result]):
            raise RuntimeError(f"Checkpoint failed for {name}")
        validate_checkpoint(name, offset)
        return
    if phase == "nopf":
        validate_checkpoint(name, offset)
        result = np_runs.run_arm(name, offset, "nopf", *length(window), with_uops=True, force=False)
        if np_runs.report([result]):
            raise RuntimeError(f"NoPF failed for {window}")
    row = extract(window)
    ref, original = reference(window)
    print(window, len(ref), "loads,", int(original.sum()), "local misses verified", flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("checkpoint", "nopf", "verify"))
    p.add_argument("--windows", help="Comma-separated registered graph names or later windows")
    p.add_argument("-j", "--jobs", type=int, default=4)
    args = p.parse_args()
    targets = windows(args.windows)
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(restore, args.phase, w) for w in dict.fromkeys(targets)]
        rows = [job.result() for job in as_completed(jobs)]
    if args.phase != "checkpoint" and set(targets) == set(windows()):
        dest = STUDY / "measurement/brain/critical/replica/inputs.csv"
        write(dest, sorted(rows, key=lambda r: r["window"]))


if __name__ == "__main__":
    main()
