"""Decompose timing opportunities on committed Fast traces, separately from gem5."""
import argparse
import csv
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from online_runs import write
from temporal_fit import HORIZON, INVALID, RATES, score, target
from temporal_trials import NAMES, OUT, RAW, TRAIN


def weights(path):
    fields = iter(map(int, path.read_text().split()))
    slots, rate, degree = [next(fields) for _ in range(3)]
    nets = []
    for d in (6, 14):
        h, cut = next(fields), next(fields)
        params = np.array([[next(fields) for _ in range(d+2)] for _ in range(h)])
        nets.append(((params[:, 2:].T, params[:, 0], params[:, 1]), cut))
    assert next(fields, None) is None
    return slots, rate, degree, nets


def available(x, delay):
    good = target(x, delay)
    ids, first = np.unique(x[:, :, 2][good], return_index=True)
    pending = int(x[:, :, 6][good][first].sum())
    return len(ids), pending


def checked_predictions(name, rows, path, x):
    # Match every integer output to the C++ scorer compiled for the same ISA.
    values = []
    for r in rows:
        image = RAW / "models" / r["seed"] / (r["arm"]+".txt")
        slots, rate, degree, ((gate, gc), (rank, rc)) = weights(image)
        assert (slots, rate, degree) == tuple(int(r[k]) for k in ("slots", "rate", "degree"))
        scores = path.with_suffix(".scores")
        subprocess.run([RAW / "probe", "verify", image, path, scores], check=True)
        cpp = np.fromfile(scores, "<i4").reshape(-1, 3, 2)
        scores.unlink()
        g = score(gate, x[:, :, 7:13])
        q = score(rank, x[:, :, 7:])
        assert np.array_equal(cpp[:, :, 0], g) and np.array_equal(cpp[:, :, 1], q)
        assert np.array_equal(g, np.repeat(g[:, :1], 3, axis=1))
        valid = x[:, :, 2] != INVALID
        q[~valid] = -2**30
        order = np.argsort(np.argsort(-q, axis=1, kind="stable"), axis=1)
        passes = g[:, 0] >= gc
        pick = valid & passes[:, None] & (q >= rc) & (order < degree)
        latency = int(r["min_cycles"])+int(r["spacing"])*order.astype(np.uint64)
        timely = pick & target(x, latency)
        ids, first = np.unique(x[:, :, 2][timely], return_index=True)
        pending = int(x[:, :, 6][timely][first].sum())
        values.append(dict(name=name, arm=r["arm"], seed=r["seed"],
                           verified_scores=cpp.size, hits=len(x), grants=int(passes.sum()),
                           proposed=int(pick.sum()), distinct=len(ids), pending=pending))
    return values


def analyze(name):
    with (OUT / "selected.csv").open() as f:
        models = list(csv.DictReader(f))
    (slots, rate, delay), = set(tuple(int(r[k]) for k in ("slots", "rate", "min_cycles"))
                                for r in models)
    folder = RAW / name
    trace = np.memmap(folder / "trace.bin", "<u8", "r").reshape(-1, 10)
    path = folder / "audit.bin"
    diag = dict(name=name, training_input=int(name in TRAIN), residual=int(trace[:, 7].sum()),
                residual_pending=int(trace[trace[:, 7] > 0, 8].sum()))
    for tag, n, step in [("ideal", 0, 1), ("sampled", 0, rate), ("bounded", slots, rate)]:
        status = json.loads(subprocess.check_output(
            [RAW / "probe", folder / "trace.bin", path, str(n), str(step), str(HORIZON)]))
        x = np.fromfile(path, "<u8").reshape(-1, 3, 21)
        assert len(x) == status["hits"]
        diag[tag+"_hits"] = len(x)
        diag[tag+"_distinct"], diag[tag+"_pending"] = available(x, delay)
        if n:
            results = checked_predictions(name, models, path, x)
        del x
    path.unlink()
    print(name, diag["ideal_distinct"], diag["sampled_distinct"], diag["bounded_distinct"])
    return diag, results


def walk_rates():
    """Post-selection diagnosis only. Do not use to refit either policy."""
    with (OUT / "selected.csv").open() as f:
        parent = next(csv.DictReader(f))
    result = []
    for name in ("walk_train", "walk_test", "walk_small", "list"):
        folder = RAW / name
        path = folder / "rates.bin"
        for rate in RATES:
            info = json.loads(subprocess.check_output(
                [RAW / "probe", folder / "trace.bin", path, parent["slots"], str(rate), str(HORIZON)]))
            x = np.fromfile(path, "<u8").reshape(-1, 3, 21)
            n, stall = available(x, int(parent["min_cycles"]))
            result.append(dict(name=name, slots=int(parent["slots"]), rate=rate, **info,
                               distinct=n, pending=stall))
        path.unlink()
    write(OUT / "walk_rates.csv", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--names", nargs="+", choices=NAMES, default=NAMES)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--walk-rates", action="store_true")
    opt = p.parse_args()
    if opt.walk_rates:
        walk_rates()
        return
    with ProcessPoolExecutor(opt.jobs) as pool:
        data = list(pool.map(analyze, opt.names))
    if set(opt.names) == set(NAMES):
        write(OUT / "capacity.csv", [d for d, _ in data])
        write(OUT / "replay.csv", [r for _, predictions in data for r in predictions])


if __name__ == "__main__":
    main()
