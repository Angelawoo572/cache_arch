"""Replay byte scores under the shared Fast issuer on Sacramento."""

import argparse
import csv
import io
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import product

import numpy as np
from indicator_data import OUT as PRIOR
from indicator_data import RAW as STATE
from indicator_data import STUDY, arrays, fast_metrics, read, windows

OUT = STUDY / "measurement/neural"
RAW = STUDY / "raw/neural"
SERVICES = (128, -1)
BASE_DELAY = 16
# Reuse the earlier issuer study's commit, return and fill widths of 1, 1, 4.
WIDTH = 4
INTERVAL = 4
QUEUE = 8
SETTINGS = json.loads((OUT / "design.json").read_text())
GROUP = (
    "gate",
    "policy",
    "timing",
    "seed",
    "decision",
    "service",
    "query_ii",
    "utility_cutoff",
    "risk_cutoff",
    "choice",
)
HEADS = ("and", "utility", "risk")


def save(name, rows):
    with (OUT / f"issuer_{name}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def split_tick(w):
    h = arrays(w)
    ids = np.fromfile(STATE / w / "sample.bin", "<u4")
    return int(h["tick"][ids[int(len(ids) * SETTINGS["train_fraction"])]])


def grid(models, seed, score_dir=RAW):
    """Pool the two score histograms over the early validation queries."""
    hist = {m: np.zeros((2, 256), dtype=np.int64) for m in models}
    for row in windows():
        w = row["window"]
        if not w.endswith("__o0"):
            continue
        h = arrays(w)
        start = np.searchsorted(h["tick"], split_tick(w))
        eligible = np.flatnonzero(h["stream"][start:]) + start
        period = int(row["period"])
        cycle = (h["tick"][eligible] + period - 1) // period
        queried = eligible[np.r_[True, cycle[1:] != cycle[:-1]]]
        for m in models:
            scores = np.memmap(score_dir / w / f"{m}_{seed}.u8", dtype="u1", mode="r").reshape(
                -1, 2
            )
            assert len(scores) == len(h)
            for c in range(2):
                hist[m][c] += np.bincount(scores[queried, c], minlength=256)

    def levels(counts):
        # Zero disables a head. Keep one even if most scores round to zero.
        cdf = counts.cumsum()
        quantiles = np.array([0.10, 0.25, 0.50, 0.70, 0.85, 0.93, 0.97, 0.99])
        return sorted({0, 1, *np.searchsorted(cdf, cdf[-1] * quantiles).tolist()})

    return {m: list(product(*map(levels, hist[m]))) for m in models}


def controls(timing, delay, service, ii):
    yield "control", timing, "all", 0, 0, 0, delay, service, ii
    yield "control", timing, "react", 0, 1, 0, delay, service, ii


def calibrate(models, grids, seed):
    for service in SERVICES:
        yield from controls("matched", BASE_DELAY, service, 1)
        for model in models:
            for u, r in grids[model]:
                yield "sweep", "matched", model, seed, u, r, BASE_DELAY, service, 1


def profiles(models, cutoffs, seeds=SETTINGS["replicas"]):
    """Isolate order at equal timing, then charge the model-specific query interval."""
    costs = (
        {r["family"]: r for r in read(OUT / "stream_cost.csv") if int(r["seed"]) == seeds[0]}
        if models
        else {}
    )
    for service in SERVICES:
        yield from controls("matched", BASE_DELAY, service, 1)
        for model in sorted(models, key=lambda m: m != "tree"):
            for seed in seeds:
                for policy in HEADS:
                    yield (
                        policy,
                        "matched",
                        model,
                        seed,
                        *cutoffs[model, seed, policy],
                        BASE_DELAY,
                        service,
                        1,
                    )
        for timing in ["hardware", "split", "pipe"]:
            groups = defaultdict(list)
            for model in models:
                # Give shuffled the ordered datapath's timing as an order-only control.
                row = costs["tcn" if model == "shuffled" else model]
                key = "32" if timing == "hardware" else timing
                if not row["cycles_" + key]:
                    continue
                groups[int(row["cycles_" + key]), int(row["ii_" + key])].append(model)
            for delay, ii in sorted(groups, key=lambda k: "tree" not in groups[k]):
                yield from controls(timing, delay, service, ii)
                for model in sorted(groups[delay, ii], key=lambda m: m != "tree"):
                    for seed in seeds:
                        yield (
                            "and",
                            timing,
                            model,
                            seed,
                            *cutoffs[model, seed, "and"],
                            delay,
                            service,
                            ii,
                        )


def replay(row, configs, later, score_dir=RAW):
    w = row["window"]
    tick = 0 if later else split_tick(w)
    text = "".join(" ".join(map(str, r)) + "\n" for r in configs)
    table = subprocess.check_output(
        [
            str(RAW / "issuer"),
            str(STUDY / "raw/m11" / w),
            str(STATE / w),
            str(score_dir / w),
            row["period"],
            row["enable_tick"],
            str(WIDTH),
            str(INTERVAL),
            str(QUEUE),
            str(tick),
        ],
        text=True,
        input=text,
    )
    data = []
    admissions = {}
    baseline = {}
    trees = {}
    for r in csv.DictReader(io.StringIO(table)):
        rec = {"window": w}
        rec.update(
            {
                k: v if k in ("gate", "policy", "timing", "choice") or not v else int(v)
                for k, v in fast_metrics(r).items()
            }
        )
        if later:
            assert rec["gaps"] == int(row["gaps"])
        assert rec["hit"] == rec["gained"] + rec["common"]
        assert rec["hit_ticks"] == rec["gained_ticks"] + rec["common_ticks"]
        # The choice of service screen and address rule must never change launches.
        k = tuple(rec[f] for f in GROUP if f not in ("service", "choice"))
        signature = tuple(rec[f] for f in ("queries", "selected", "accepted", "reserved"))
        assert admissions.setdefault(k, signature) == signature
        outcome = (rec["hit"], rec["hit_ticks"])
        if rec["gate"] == "all":
            baseline[rec["choice"]] = outcome
        for prefix, control in [("", baseline), ("vs_tree_", trees)]:
            key = (
                (
                    rec["choice"],
                    rec["service"],
                    rec["policy"],
                    rec["seed"],
                    rec["timing"],
                )
                if prefix
                else rec["choice"]
            )
            if prefix and rec["gate"] == "tree":
                control[key] = outcome
            if rec[prefix + "lost"] != "":
                assert control[key] == tuple(
                    rec[prefix + "lost" + s] + rec[prefix + "common" + s] for s in ("", "_ticks")
                )
        data.append(rec)
    assert len(data) == len(configs) * 2
    print("replayed", w, len(configs), "profiles", flush=True)
    return data


def aggregate(rows):
    totals = {}
    for rec in rows:
        key = tuple(rec[k] for k in GROUP)
        group = totals.setdefault(key, dict(zip(GROUP, key)))
        for k, v in rec.items():
            if k in GROUP or k == "window":
                continue
            if v == "":
                group[k] = ""
            else:
                group[k] = group.get(k, 0) + v
    return list(totals.values())


def choose(calibration, models):
    cells = defaultdict(dict)
    for r in calibration:
        if r["choice"] == "packed":
            q = r["utility_cutoff"], r["risk_cutoff"]
            cells[r["gate"]].setdefault(q, []).append(r)
    frozen = []
    for gate in models:

        def merit(q, gate=gate):
            a, b = cells[gate][q]
            assert a["reserved"] == b["reserved"] and a["service"] != b["service"]
            share = (a["hit_ticks"] + b["hit_ticks"]) / (a["stall_ticks"] + b["stall_ticks"])
            return share, -a["reserved"], q

        # "best" describes the unrestricted calibration optimum. The test
        # replay reports the strict AND and each separately tuned axis.
        for policy in (*HEADS, "best"):
            allowed = [
                (u, r)
                for u, r in cells[gate]
                if policy == "best"
                or (policy == "and" and u > 0 and r > 0)
                or (policy == "risk" and u == 0 and r > 0)
                or (policy == "utility" and r == 0 and u > 0)
            ]
            score, cost, (u, r) = max(merit(q) for q in allowed)
            frozen.append(
                {
                    "gate": gate,
                    "policy": policy,
                    "utility_cutoff": u,
                    "risk_cutoff": r,
                    "early_stall_share": score,
                    "early_reserved": -cost,
                }
            )
    return frozen


def verify_controls(rows):
    prior = {
        (r["window"], r["gate"], r["choice"], int(r["decision"]), int(r["service"])): r
        for r in read(PRIOR / "same_paired_windows.csv")
        if r["gate"] in ("all", "react")
    }
    for r in rows:
        if r["policy"] == "control" and r["timing"] == "matched":
            ref = prior[r["window"], r["gate"], r["choice"], r["decision"], r["service"]]
            for col in ref.keys() & r.keys():
                assert str(r[col]) == ref[col], (r["window"], r["gate"], col, ref[col], r[col])


def sweep(pool, configs, later):
    cases = [r for r in windows() if (not r["window"].endswith("__o0")) == later]
    rows = [
        r for batch in pool.map(partial(replay, configs=configs, later=later), cases) for r in batch
    ]
    totals = aggregate(rows)
    assert len(rows) == len(totals) * len(cases)
    if later:
        excluded = aggregate([r for r in rows if not r["window"].startswith("gap_pr_")])
        totals = [
            {"subset": subset, **rec}
            for subset, data in (("all", totals), ("nonPR", excluded))
            for rec in data
        ]
    return rows, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["tree", "mlp", "tcn", "shuffled"])
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--phase", choices=("both", "calibrate", "test", "smoke"), default="both")
    args = parser.parse_args()
    models = sorted(args.models, key=lambda m: m != "tree")
    OUT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        if args.phase == "smoke":
            configs = list(profiles([], {}))
            rows, _ = sweep(pool, configs, True)
            verify_controls(rows)
            print("No-filter and reactive controls match all previous held-out windows.")
            return
        if args.phase != "test":
            seeds = SETTINGS["replicas"]
            early = [r for r in windows() if r["window"].endswith("__o0")]
            configs = {k: list(calibrate(models, grid(models, k), k)) for k in seeds}
            # Limit the number of complete demand graphs held in memory.
            tasks = [
                (k, row, pool.submit(replay, row, configs[k], False))
                for row in sorted(early, key=lambda r: int(r["loads"]), reverse=True)
                for k in seeds
            ]
            results = defaultdict(list)
            for k, _, future in tasks:
                results[k].extend(future.result())
            curves = []
            cuts = []
            for seed in seeds:
                rows = aggregate(results[seed])
                assert len(rows) == 2 * len(configs[seed])
                curves.extend(dict(r, seed=seed) for r in rows)
                cuts.extend(dict(r, seed=seed) for r in choose(rows, models))
            save("calibration", curves)
            save("cutoffs", cuts)
        if args.phase != "calibrate":
            cuts = {
                (r["gate"], int(r["seed"]), r["policy"]): (
                    int(r["utility_cutoff"]),
                    int(r["risk_cutoff"]),
                )
                for r in read(OUT / "issuer_cutoffs.csv")
            }
            rows, summary = sweep(pool, list(profiles(models, cuts)), True)
            verify_controls(rows)
            save("windows", rows)
            save("summary", summary)


if __name__ == "__main__":
    main()
