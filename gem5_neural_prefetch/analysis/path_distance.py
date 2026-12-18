"""Measure how long an address has been absent when bounded memory hits."""
import numpy as np
from path_data import EVAL, OUT, TRACES, read_config, rows, opportunities
from online_runs import write


def distances(trace, x):
    # Match the hardware key. A newer visit may be too recent to have trained
    # the row. The most recent committed match is a lower bound on its age.
    pc = trace[:, 0] & 0xffff
    va = trace[:, 1]
    order = np.lexsort((va, pc))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    idx = x[:, 0, 0].astype(int) - 1
    now = x[:, 0, 1]
    pos = rank[idx] - 1
    while True:
        later = trace[order[pos], 4] >= now
        if not later.any():
            break
        pos[later] -= 1
        assert (pos >= 0).all()
    prior = order[pos]
    assert (pos >= 0).all() and (prior < idx).all()
    assert np.array_equal(va[prior], va[idx]) and np.array_equal(pc[prior], pc[idx])
    result = {}
    for metric, gap in (("loads", idx - prior), ("cycles", now - trace[prior, 4])):
        for p in (10, 50, 90):
            result[f"{metric}_p{p}"] = int(np.percentile(gap, p, method="nearest")) if len(gap) else ""
    return result


def main():
    cfg = read_config()
    trials = []
    for name in EVAL:
        trace = np.memmap(TRACES/name/"trace.bin", "<u8", "r").reshape(-1, 10)
        for age in (0, 20, 24, 28):
            x, stats = rows(name, dict(cfg, age=age))
            n, pending = opportunities(x)
            trials.append(dict(name=name, age=age, selected=int(age == cfg["age"]),
                               hits=len(x), timely=n, pending=pending,
                               writes=stats["updates"], **distances(trace, x)))
    write(OUT/"distance.csv", trials)


if __name__ == "__main__":
    main()
