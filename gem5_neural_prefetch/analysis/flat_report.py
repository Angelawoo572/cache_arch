"""Recompute the published comparison from seed-level CSVs and the verified historical fit."""

import argparse
import csv
import json
from statistics import mean, stdev

from frozen_indicator import load
from neural_report import OUT, only, per_seed, table, totals

DATA = OUT / "flat"


def models():
    return json.loads((DATA / "settings.json").read_text())


def rows(name):
    return table("flat/" + name)


def summary():
    controls = rows("windows")
    for case in models():
        cost = only(rows("cost"), name=case)[0]
        selection = only(rows("selection"), name=case)[0]
        seeds = [r["seed"] for r in only(rows("fitted"), name=case)]
        detail = {
            k: cost[k]
            for k in [
                "name",
                "history",
                "query_inputs",
                "hidden",
                "bits",
                "parameters",
                "indicator_bits_32",
                "query_macs",
                "cycles_32",
                "ii_32",
            ]
        }
        for subset in ("all", "nonPR"):
            prediction = {}
            for split in ("later", "unseen"):
                data = only(rows(split), name=case, group="all")
                for field in ("gap_ap", "observed_ap", "fixed_ap"):
                    q = per_seed(data, field, subset)
                    prediction[f"{split}_{field}"] = mean(q)
                    prediction[f"{split}_{field}_sd"] = stdev(q)
            for timing in ("matched", "hardware"):
                batch = only(controls, gate=case, timing=timing, policy="and")
                if subset == "nonPR":
                    batch = [r for r in batch if "_pr_" not in r["window"]]
                for service in [-1, 128]:
                    for choice in ["packed", "preset"]:
                        obs = only(batch, service=service, choice=choice)
                        values = [totals(only(obs, seed=seed)) for seed in seeds]
                        row = dict(
                            **detail,
                            subset=subset,
                            timing=timing,
                            service=service,
                            choice=choice,
                            selected_model=selection["selected"],
                            early_stall_share=selection["stall_share"],
                            **prediction,
                        )
                        for k in values[0]:
                            samples = [v[k] for v in values]
                            row[k] = mean(samples)
                            row[k + "_sd"] = stdev(samples)
                        yield row


def reference(subset, service):
    """Read only the frozen fit and require the original per-window slot counts."""
    params, _ = load()
    gate = params["gate"]
    windows = {
        r["window"]: r["counts"]
        for r in params["windows"]
        if not r["window"].endswith("__o0") and (subset == "all" or "_pr_" not in r["window"])
    }
    data = only(
        rows("windows"),
        gate=params["name"],
        policy="and",
        seed=params["seed"],
        timing="hardware",
        service=service,
        decision=gate["decision"],
        query_ii=gate["query_ii"],
        utility_cutoff=gate["utility"],
        risk_cutoff=gate["risk"],
    )
    for policy, choice in [("ideal", "packed"), ("fixed", "preset")]:
        batch = []
        for win, counts in windows.items():
            (row,) = only(data, choice=choice, window=win)
            if any(int(row[k]) != v for k, v in counts.items()):
                raise ValueError(f"Different admission schedule for {win}")
            batch.append(row)
        yield policy, totals(batch), sum(int(r["gaps"]) for r in batch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument(
        "--frozen",
        action="store_true",
        help="Show the single pinned fit instead of the seed average",
    )
    p.add_argument("--no-pr", action="store_true")
    p.add_argument("--service", choices=[-1, 128], type=int, default=-1)
    args = p.parse_args()
    if args.write:
        data = list(summary())
        with (DATA / "summary.csv").open("w") as f:
            out = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(data)
    subset = "nonPR" if args.no_pr else "all"
    if args.frozen:
        params, key = load()
        print("Frozen", key, "seed", params["seed"], "|", subset, "| service", args.service)
        for label, r, gaps in reference(subset, args.service):
            print(
                f"{label:6} {r['hit']:,} / {gaps:,} gaps ({r['reach']:.3f}%)  "
                f"gained {r['gained']:,}  lost {r['lost']:,}  net {r['net']:+,}  "
                f"reserved {r['reserved']:,}"
            )
        return
    selected = only(rows("selection"), selected=1)[0]["name"]
    print("Frozen family", selected, "|", subset, "| service", args.service, "| five-seed means")
    field = "observed_ap" if args.service == -1 else "fixed_ap"
    print(
        "model        shape    later AP   transfer AP    II   matched ideal   32-lane ideal   32-lane fixed"
    )
    for name in models():
        batch = only(rows("summary"), name=name, subset=subset, service=args.service)
        a, b, c = (
            only(batch, timing=t, choice=h)[0]
            for t, h in (("matched", "packed"), ("hardware", "packed"), ("hardware", "preset"))
        )
        shape = f"{a['query_inputs']}-{a['hidden']}-2"
        print(
            f"{name:10} {shape:>9}    {float(a['later_' + field]):.3f}      {float(a['unseen_' + field]):.3f}        {a['ii_32']:>2}     {float(a['reach']):7.2f}%       {float(b['reach']):7.2f}%        {float(c['reach']):6.2f}%"
        )


if __name__ == "__main__":
    main()
