"""Run temporal A candidates on top of the frozen Fast+B path. All inputs keep
the original program code and order. Additional sizes test repeated walks."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import np_runs
import online_runs as online
from transfer_trials import build, verify_design, SEEDS

ROOT = online.STUDY
OUT = ROOT / "measurement/brain/temporal"
RAW = ROOT / "raw/brain/temporal"
NATIVE = ["list", "hash", "tree", "csr", "stride"]
# Separate training and transfer geometries. No application name enters a predictor.
TRAIN = {"walk_train": ("list", "49152 64"), "bucket_train": ("hash", "65536 4096 8388608")}
TEST = {"walk_test": ("list", "98304 64"), "bucket_test": ("hash", "98304 8192 8388608")}
# Separate, post-calibration working-set diagnostic at half the training size.
SMALL = {"walk_small": ("list", "24576 64")}
for name, (src, args) in {**TRAIN, **TEST, **SMALL}.items():
    spec = dict(online.REGISTRY["micro_" + src], args=args)
    online.REGISTRY["micro_" + name] = np_runs.REGISTRY["micro_" + name] = spec
NAMES = [*TRAIN, *TEST, *NATIVE, *SMALL]


def checkpoint(name):
    result = np_runs.take_checkpoints("micro_" + name, False)
    if np_runs.report([result]):
        raise RuntimeError(result)
    return name


def baseline(name, arm, seed=0, capture=False, summary=False):
    w = "micro_" + name + "__o0"
    job = build(w, arm, seed)
    job["hold"] = "observe"
    if capture:
        job["args"] += ["--capture", str(RAW / "capture" / name)]
    row = online.run(job, "temporal_capture" if capture else "temporal_control", summary)
    row.update(seed=seed, placement="L2")
    return row


def observe(name):
    checkpoint(name)
    with ThreadPoolExecutor(3) as pool:
        nopf = pool.submit(np_runs.run_arm, "micro_" + name, 0, "nopf", 500000, 2000000, True, False)
        fast = pool.submit(baseline, name, "fast", 0, True)
        shadow = pool.submit(baseline, name, "b_only", SEEDS[0])
        if np_runs.report([nopf.result()]):
            raise RuntimeError(name)
        rows = [fast.result(), shadow.result()]
    print(name, [r["cycles"] for r in rows], flush=True)
    online.write(RAW / name / "baselines.csv", rows)
    return rows


def setup():
    os.environ.update(NP_LOG_ROB="1", NP_LOG_OUTCOMES="1")
    verify_design()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--names", nargs="+", default=NAMES, choices=NAMES)
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    setup()
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(observe, name) for name in args.names]
        for job in as_completed(jobs):
            job.result()
