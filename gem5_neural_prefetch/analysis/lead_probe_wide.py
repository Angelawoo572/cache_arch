"""Pick an eight-action gate on training programs before any test run."""
import argparse
from itertools import product
from statistics import geometric_mean, mean, stdev

from lead_probe import execute, record, read, setup, OUT, TRAIN, SEEDS, BRANCH, online
from lead_probe_fit import resources


def early(jobs):
    widths = sorted({int(r["width"]) for r in read(OUT / "chosen.csv")})
    primary = next(int(r["width"]) for r in read(OUT/"chosen.csv") if int(r["global_chosen"]))
    widths.sort(key=lambda h: (h != primary, h))
    arms = [f"wide{h}" for h in widths]
    tasks = [(n, s, arm, True) for arm, s, n in product(arms, SEEDS, TRAIN)]
    tasks.extend((n, SEEDS[0], -1, True) for n in TRAIN)
    results = execute(tasks, jobs)
    measurements = [record(results[key[:3]]) for key in tasks]
    online.write(OUT/"wide_screen_live.csv", measurements)
    # Check the new simulator with all new features disabled.
    checks = [r for r in read(OUT/"screen_live.csv") if int(r["lead"]) < 0]
    assert len(checks) == len(SEEDS)*len(TRAIN)
    for r in checks:
        key = (r["name"], int(r["seed"]), -1)
        if key in results:
            assert results[key]["cycles"] == float(r["cycles"])
        else:
            results[key] = dict(cycles=float(r["cycles"]))
    reports = []
    for h, arm in zip(widths, arms):
        vals = [r for r in measurements if r["arm"] == arm]
        assert len(vals) == len(checks)
        by_fit = []
        for s in SEEDS:
            by_fit.append(geometric_mean(
                results[n, s, -1]["cycles"] / results[n, s, arm]["cycles"] for n in TRAIN))
        cfg = resources(h)
        for r in vals:
            launches = sum(v for k,v in r.items() if k.startswith("lead_")) + r["skip"]
            assert launches * cfg["macs"] == r["gate_macs"]
        d = dict(arm=arm, width=h, **cfg, ipc_vs_neural_pct=100*(geometric_mean(by_fit)-1),
                 sd_pp=100*stdev(by_fit))
        for n in TRAIN:
            d[n + "_pct"] = 100*(geometric_mean(
                results[n, s, -1]["cycles"] / results[n, s, arm]["cycles"] for s in SEEDS) - 1)
        for key in ("gate_macs", "mac_wait", "mac_drops", "busy", "issued", "used", "late"):
            d["mean_"+key] = mean(r[key] for r in vals)
        reports.append(d)
    winner = max(reports, key=lambda r: (r["ipc_vs_neural_pct"], -r["width"]))
    for r in reports:
        r["chosen"] = int(r == winner)
    online.write(OUT/"wide_screen.csv", reports)
    print("Early best among extended gates", winner, flush=True)


def transfer(jobs):
    best, = [r["arm"] for r in read(OUT/"wide_screen.csv") if int(r["chosen"])]
    data = execute([(n, s, best, False) for s, n in product(SEEDS, BRANCH)], jobs)
    online.write(OUT / "wide_test.csv", [record(data[k]) for k in sorted(data)])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["screen", "transfer"])
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    setup()
    {"screen": early, "transfer": transfer}[args.mode](args.jobs)
