"""Partition actual retirement-wait differences even when neither run is timely."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import NAMES, live
from brain_results import group, means
from list_results import exact
from route_coverage import timing
from route_trials import OUT, SEEDS, read, windows, write


def cells(mask, d, a, wt_d, wt_a, period):
    code = d[mask] * 4 + a[mask]
    cnt = np.bincount(code, minlength=16)
    times = [np.bincount(code, weights=t[mask], minlength=16) / period for t in (wt_d, wt_a)]
    for k, n in enumerate(cnt):
        yield {
            "d32": NAMES[k // 4],
            "ml": NAMES[k % 4],
            "loads": int(n),
            "d32_cycles": times[0][k],
            "ml_cycles": times[1][k],
            "difference": times[1][k] - times[0][k],
        }


def window(data, checks, arm, w):
    control = data["conventional", "0", w]
    ref = source(w, int(control["load_commits"]))
    f = np.fromfile(DATA / (w + ".u8"), "u1")
    gap = ((f & 32) != 0) & ((f & 3) > 0) & ((f & 3) < 3)
    d = live(control, ref)
    wt_d = timing(control, ref)
    period = int(control["period"])
    rows = []
    for seed in SEEDS:
        k = arm, str(seed), w
        row = data[k]
        a = live(row, ref)
        wt = timing(row, ref)
        result = list(cells(gap, d, a, wt_d, wt, period))
        assert sum(r["loads"] for r in result) == int(checks[k]["reference_residual"])
        neither = [r for r in result if r["ml"] != "timely" and r["d32"] != "timely"]
        assert sum(r["loads"] for r in neither) == int(checks[k]["neither"])
        for name in ("arm", "d32"):
            expected = float(checks[k]["neither_" + name + "_cycles"])
            field = "ml_cycles" if name == "arm" else "d32_cycles"
            assert abs(sum(r[field] for r in neither) - expected) < 1e-5
        rows.extend(dict(scope=w, seed=seed, **r) for r in result)
    print(w, len(rows), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    opt = parser.parse_args()
    import json

    arm = json.loads((OUT / "policy.json").read_text())["selected"]
    data = exact(read(OUT / "control.csv") + read(OUT / "held.csv"))
    checks = exact(read(OUT / "control_coverage.csv") + read(OUT / "held_coverage.csv"))
    with ProcessPoolExecutor(opt.jobs) as pool:
        events = [
            r for part in pool.map(partial(window, data, checks, arm), windows()) for r in part
        ]
    fields = ["loads", "d32_cycles", "ml_cycles", "difference"]
    for (s, d, a), rows in group(events, "seed", "d32", "ml").items():
        events.append(
            dict(scope="all", seed=s, d32=d, ml=a, **{k: sum(r[k] for r in rows) for k in fields})
        )
    write(OUT / "wait_outcomes_by_seed.csv", events)
    write(OUT / "wait_outcomes.csv", list(means(events, ["scope", "d32", "ml"], fields)))


if __name__ == "__main__":
    main()
