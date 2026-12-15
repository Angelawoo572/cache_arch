"""Select encoder thresholds on early replay with the same bank and traffic budget."""

import argparse
from collections import defaultdict
from math import ceil, log2
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
from address_data import EARLY, LATER, SEEDS
from distance_data import CONTROL
from distance_encoders import FAMILIES, Model, decode, forward
from distance_select import choose, profile, records, run_set
from rebook import WORK, write


def profiles(directory):
    """Use development scores only. Encoder cutoffs live in the model header."""
    with np.load(WORK / "architecture.npz") as z:
        x, history = z["x_dev"], z["history_dev"]
    specs = {(r["kind"], r["seed"]): r for r in records("encoders_replay")}
    assert set(specs) == {(kind, str(seed)) for kind in FAMILIES for seed in SEEDS}
    jobs, info = [], {}
    for row in records("encoders_weights"):
        kind, seed = row["kind"], row["seed"]
        s = specs[kind, seed]
        model = Model(kind, int(s["width"]), int(s["channels"]))
        values, _ = forward(model, decode(row["image"]), x, history, True, True)
        margin = values[:, :-1].max(1) - values[:, -1]
        header, body = (WORK / s["file"]).read_text().split("\n", 1)
        fields, original = header.rsplit(" ", 1)
        assert int(original) == int(row["cut"])
        for pct in (10, 25, 37):
            cut = int(np.quantile(margin, 1 - pct / 100))
            variant = f"p{pct}"
            key = f"{kind}_{seed}_{variant}"
            path = directory / key
            path.write_text(f"{fields} {cut}\n{body}")
            latency, ii = int(s["latency"]), int(s["ii"])
            jobs.append(profile(key, "encoder", path, CONTROL, cut, latency, ii))
            info[key] = {
                "model": kind,
                "variant": variant,
                "seed": int(seed),
                "cut": cut,
                "calibration_rate": float(np.mean(margin >= cut)),
                "latency": latency,
                "ii": ii,
            }

    # The counter rule consumes no MAC lanes. It is deterministic across seeds.
    latency = ceil(log2(CONTROL.bins) / 3) + 1
    for cut in (0, 1, 4, 8, 16, 32, 64, 96, 127):
        key = f"rule_{cut}"
        jobs.append(profile(key, "rule", "-", CONTROL, cut, latency, 0, False))
        info[key] = {
            "model": "rule",
            "variant": str(cut),
            "seed": 0,
            "cut": cut,
            "calibration_rate": "",
            "latency": latency,
            "ii": 0,
        }
    return jobs, info


def summaries(rows, winners, windows):
    totals = defaultdict(lambda: defaultdict(list))
    for r in rows:
        totals[r["model"], r["variant"]][r["seed"]].append(r)
    for (model, variant), by_seed in totals.items():
        assert len(by_seed) == (1 if model == "rule" else len(SEEDS))
        assert all(
            len(part) == len(windows) and {r["window"] for r in part} == set(windows)
            for part in by_seed.values()
        )

        def sums(k, by_seed=by_seed):
            return [sum(int(r[k]) for r in part) for part in by_seed.values()]

        net = sums("net")
        first = next(iter(by_seed.values()))[0]
        yield {
            "model": model,
            "variant": variant,
            "selected": int(winners[model] == variant),
            "seeds": len(net),
            "latency": first["latency"],
            "ii": first["ii"],
            "net": mean(net),
            "net_sd": stdev(net) if len(net) > 1 else "",
            "gained": mean(sums("gained")),
            "lost": mean(sums("lost")),
            "proposals": mean(sums("proposals")),
            "issued": mean(sums("issued")),
            "candidates": mean(sums("candidates")),
            "proposal_rate": sum(sums("proposals")) / sum(sums("candidates")),
            "compute_drops": mean(sums("compute_drops")),
            "net_ticks": mean(sums("net_ticks")),
        }


def ideal_timing(jobs, info, workers):
    """Use the exact selected cuts and state algorithm, removing only A's compute cost."""
    locked = {r["key"]: r for r in records("matched_later")}
    ideal = []
    policies = {}
    for job in jobs:
        key = job[0]
        if key not in locked:
            continue
        row = info[key]
        assert row["cut"] == int(locked[key]["cut"])
        ideal.append(profile(key, job[1], job[2], CONTROL, row["cut"], 0, 0, False))
        policies[key] = dict(row, latency=0, ii=0)
    assert policies.keys() == locked.keys()
    winners = {r["model"]: r["variant"] for r in records("matched_choice") if int(r["selected"])}
    later = run_set("enc_replay", "matched_ideal", policies, ideal, early=False, jobs=workers)
    write("matched_ideal_summary", summaries(later, winners, LATER))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=8, choices=range(1, 9))
    p.add_argument(
        "--ideal", action="store_true", help="diagnostic only, requires matched_later.csv"
    )
    args = p.parse_args()
    with TemporaryDirectory(dir=WORK, prefix="match_") as directory:
        jobs, info = profiles(Path(directory))
        if args.ideal:
            return ideal_timing(jobs, info, args.jobs)
        print("Development policies", len(jobs), flush=True)
        dev = run_set("enc_replay", "matched_dev", info, jobs, jobs=args.jobs)
        choice, winners = choose(dev)
        write("matched_choice", choice)
        selected = [
            job
            for job in jobs
            if job[0] == "rule_0" or info[job[0]]["variant"] == winners[info[job[0]]["model"]]
        ]
        print("Frozen policies plus rule at zero", len(selected), flush=True)
        later = run_set("enc_replay", "matched_later", info, selected, early=False, jobs=args.jobs)
        write(
            "matched_summary",
            (
                dict(phase=phase, **r)
                for phase, rows, windows in [("dev", dev, EARLY), ("later", later, LATER)]
                for r in summaries(rows, winners, windows)
            ),
        )


if __name__ == "__main__":
    main()
