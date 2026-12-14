"""Audit cached streaming predictions against direct convolution at every labelled sample."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from indicator_data import RAW, arrays, windows
from indicator_train import later
from neural_data import CFG, OUT, WORK, write
from neural_train import selected


def replay(row, config=None, work=WORK, modeldir=OUT / "models", binary=WORK / "infer"):
    start = perf_counter()
    w = row["window"]
    path = work / w
    config = config or selected()
    tag = next(iter(config.values()))["tag"]
    assert all(r["tag"] == tag for r in config.values())
    profile = next(r for r in CFG["updates"] if r[0] == tag)
    models = {f"{m}_{s}": modeldir / f"{m}_{s}.txt" for s in CFG["replicas"] for m in config}
    args = [str(binary), str(RAW / w), row["period"], *map(str, profile[1:]), str(path)]
    subprocess.run(args + [f"{k}={v}" for k, v in models.items()], check=True)
    n = len(arrays(w))
    ids = np.fromfile(RAW / w / "sample.bin", "<u4")
    for name in models:
        scores = np.memmap(path / (name + ".u8"), dtype="u1", mode="r").reshape(-1, 2)
        reference = np.fromfile(path / (name + ".check"), "u1").reshape(-1, 2)
        assert len(scores) == n and len(reference) == len(ids)
        np.testing.assert_array_equal(scores[ids], reference, err_msg=f"{w}/{name}")
    print(w, len(models), n, flush=True)
    return {
        "window": w,
        "events": n,
        "models": len(models),
        "samples": len(ids),
        "scores_checked": 2 * len(models) * len(ids),
        "mismatches": 0,
        "seconds": perf_counter() - start,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--phase", choices=["later", "early", "both"], default="both")
    args = p.parse_args()
    with ThreadPoolExecutor(args.jobs) as pool:
        for phase in ("early", "later"):
            if args.phase in (phase, "both"):
                rows = [r for r in windows() if later(r["window"]) == (phase == "later")]
                write("audit_" + phase + ".csv", list(pool.map(replay, rows)))
