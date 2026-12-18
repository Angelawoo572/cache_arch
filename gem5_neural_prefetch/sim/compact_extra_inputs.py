"""Restore numerical and rate controls. Reuse Tacoma's archived graph controls."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import np_runs
import online_runs as online
import stream_trials
from query_runs import setup, read, ROOT, SEEDS
from retain_results import recover
from transfer_inputs import ADDED, length
from transfer_trials import GRAPH, build

RAW = ROOT / "raw/brain/compact_extra"
OUT = ROOT / "measurement/brain/compact_extra"
REPLICA = OUT.parent / "critical/replica"
NUMERIC = [k + "__o0" for k in ADDED]
REGULAR = list(stream_trials.WINDOWS)
EXTRA = NUMERIC + REGULAR
ALL = GRAPH + EXTRA
TAG = "compact_extra"

stream_trials.register()
np_runs.REGISTRY.update({k: online.REGISTRY[k] for k in ADDED})


def name(w):
    return w.split("__o")[0]


def parallel(tasks, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        work = {pool.submit(f, *args): args for f, *args in tasks}
        for i, fut in enumerate(as_completed(work), 1):
            r = fut.result()
            print(i, "/", len(work), *work[fut], r, flush=True)


def checkpoint(w):
    n = name(w)
    result = np_runs.take_checkpoints(n, False)
    assert not np_runs.report([result]), result
    doc = json.loads((ROOT / "raw/checkpoints" / n / "checkpoints.json").read_text())
    spec = online.REGISTRY[n]
    assert doc["binary"] == str(ROOT.parent / spec["binary"]) and doc["args"] == spec["args"]
    assert doc["marker_seen"] and doc["offsets_requested"] == [0]
    return result[1]


def nopf(w):
    result = np_runs.run_arm(name(w), 0, "nopf", *length(w), True, False)
    assert not np_runs.report([result]), result
    return result[1]


def graph_ref(w):
    r, = [r for r in read(REPLICA / "observe.csv") if r["arm"] == "fast" and r["window"] == w]
    r["name"] = name(w)
    row = recover(r)
    assert float(row["cycles"]) == float(r["cycles"])
    prior = json.loads((ROOT / row["run"] / "complete.json").read_text())
    current = build(w, "fast", 0)
    for k in ("args", "warmup", "measure", "mode", "sha256"):
        assert prior[k] == current[k], (w, k)
    for k, v in current["inputs"].items():
        if k != current["gem5"]:
            assert prior["inputs"][k] == v, (w, k)
    return row


def fast(w, summary=True):
    if w in GRAPH:
        return graph_ref(w)
    job = build(w, "fast", 0)
    # The controls were measured before the new predictor image was built.
    # Retain their own binary stamp when looking them up from the new build.
    if summary:
        control = Path(os.environ.get("COMPACT_EXTRA_CONTROL_BIN",
                                     ROOT.parent / ".runtime/brain/compare.opt")).resolve()
        del job["inputs"][job["gem5"]]
        st = control.stat()
        job["gem5"] = str(control)
        job["inputs"][str(control)] = [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]
    job.update(hold="observe")
    job["args"] += ["--capture", str(RAW / "fast" / name(w)), "--no-uops"]
    row = online.run(job, TAG, summary)
    row.update(seed=0, name=name(w), train_input=0)
    return row


def reference(w, arm):
    if arm == "nopf":
        return nopf(w)
    return fast(w, False)["cycles"]


def prepare(jobs):
    setup()
    RAW.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    parallel([(checkpoint, w) for w in EXTRA], jobs)
    parallel([(reference, w, arm) for w in EXTRA for arm in ("fast", "nopf")], jobs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=6)
    prepare(p.parse_args().jobs)
