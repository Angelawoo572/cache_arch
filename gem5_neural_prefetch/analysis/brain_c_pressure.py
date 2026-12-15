"""Measure isolated C queue bounds. Actual arbitration is a gem5 result."""

import ctypes

import numpy as np
from address_data import EARLY, SEEDS
from brain_c_eval import load
from brain_c_fit import LIB, build, output, ptr, read, scores
from brain_c_train import TTLS, csvwrite, metrics


def simulate(rows):
    fn = ctypes.CDLL(str(LIB)).pressure
    cols = [np.ascontiguousarray(rows[k]) for k in ("clock", "tag", "slot")]
    dst = np.zeros(len(rows), np.uint32)
    delay = np.zeros_like(dst)
    for seed in SEEDS:
        features, q, _, cuts, _, _ = load("full", seed)
        z = scores(rows, features, q)
        pa, pb, t = output(rows, z, cuts)
        for lanes in (8, 16, 32):
            n, h = q[0].shape
            ii = (n * h + lanes - 1) // lanes + (6 * h + lanes - 1) // lanes
            latency = ii + 3
            for fixed in (False, True):
                timing = np.zeros_like(t) if fixed else t
                for ttl in TTLS:
                    fn(
                        len(rows),
                        *map(ptr, cols),
                        ptr(timing),
                        ttl,
                        ii,
                        latency,
                        ptr(dst),
                        ptr(delay),
                    )
                    valid = dst < len(rows)
                    work = (dst == np.arange(len(rows))).sum()
                    dst[~valid] = 0
                    a, b = pa[dst] & valid, pb[dst] & valid
                    info = metrics(rows, a, b)
                    # Reference opportunity schedule assumes an eight-cycle
                    # score after a two-cycle lookup. No new opportunities
                    # are credited when a cached read beats this schedule.
                    for key, mask in (("A", a), ("B", b)):
                        ids = rows[key.lower()]
                        keep = mask & (ids > 0) & (delay <= 10 + rows["slack" + key])
                        info["timely" + key] = len(np.unique(ids[keep]))
                    yield dict(
                        seed=seed,
                        lanes=lanes,
                        ii=ii,
                        latency=latency,
                        fixed=int(fixed),
                        ttl=ttl,
                        queries=work,
                        drops=(~valid).sum(),
                        cycles=float(delay[valid].mean()),
                        **info,
                    )


if __name__ == "__main__":
    build()
    data = np.concatenate([read(w, k, True) for k, w in enumerate(EARLY)])
    csvwrite("pressure", list(simulate(data)))
