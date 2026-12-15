"""Aggregate by fit first, then report the sample standard deviation between fits."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

OUT = Path(__file__).resolve().parents[1] / "measurement/feedback"


def data(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def split(rows, fn):
    d = defaultdict(list)
    for r in rows:
        d[fn(r)].append(r)
    return d


def inputs():
    for file in ["rebook", "retry_pf", "later", "encoders_dense", "probes"]:
        for r in data(file):
            if r.get("phase", "later") != "later":
                continue
            if "model" in r:
                key = r["model"]
                if file == "encoders_dense":
                    key = "ref_" + key + "_" + r["mode"]
                if int(r.get("retry", 0)):
                    key = "retry_" + key
                seed = r["seed"]
            else:
                key = r["name"]
                seed = "0"
                if key.count("_") == 2:
                    key, seed = key.rsplit("_", 1)
                if file == "retry_pf":
                    key = "retry_" + key
            yield dict(r, method=key, fit=seed)
    for r in data("../address/windows"):
        if r["name"] == "neural" and r["mode"] == "parallel":
            yield dict(
                r,
                method="original",
                fit=r["seed"],
                proposals=r["proposed"],
                issued=r["proposed"],
                baseline=r["fixed"],
                candidates=r["events"],
            )


def summarize():
    rows = list(inputs())
    cuts = json.loads((OUT / "criteria.json").read_text())
    table = []
    bywindow = []
    fits = []
    keys = [
        "candidates",
        "proposals",
        "issued",
        "gained",
        "lost",
        "net",
        "gaps",
        "baseline",
        "hit",
        "net_ticks",
        "pf_gain",
        "pf_loss",
        "compute_drops",
        "compute_wait",
        "queue_drops",
        "elapsed",
        "c_matches",
    ]
    for svc, group in split(rows, lambda r: r["service"]).items():
        base = {r["window"]: int(r["net"]) for r in group if r["method"] == "global"}
        assert len(base) == 8
        for name, part in split(group, lambda r: r["method"]).items():
            windows = split(part, lambda r: r["window"])
            assert windows.keys() == base.keys(), name
            for w, vals in windows.items():
                net = mean(int(r["net"]) for r in vals)
                bywindow.append(
                    {
                        "service": svc,
                        "method": name,
                        "window": w,
                        "net": net,
                        "global_net": base[w],
                        "delta": net - base[w],
                        "proposals": mean(int(r["proposals"]) for r in vals),
                    }
                )
            for scope, subset in [
                ("all", part),
                ("no_pr", [r for r in part if "_pr_" not in r["window"]]),
            ]:
                win = [w for w in windows if scope == "all" or "_pr_" not in w]
                sums = []
                for seed, items in split(subset, lambda r: r["fit"]).items():
                    assert len(items) == len(win)
                    assert all(
                        int(r["gained"]) - int(r["lost"])
                        == int(r["net"])
                        == int(r["hit"]) - int(r["baseline"])
                        for r in items
                    )
                    values = {k: sum(int(r[k]) for r in items) for k in keys if k in items[0]}
                    values["wins"] = sum(int(r["net"]) >= base[r["window"]] for r in items)
                    sums.append(values)
                    fits.append(
                        dict(
                            method=name,
                            service=svc,
                            scope=scope,
                            seed=seed,
                            **{
                                k: values[k] for k in ["net", "gained", "lost", "proposals", "wins"]
                            },
                        )
                    )
                vals = {k: mean(d[k] for d in sums) if k in sums[0] else "" for k in keys}
                wins = sum(mean(int(r["net"]) for r in windows[w]) >= base[w] for w in win)
                sd = stdev(d["net"] for d in sums) if len(sums) > 1 else 0
                passed = (
                    vals["net"] >= cuts["net_min"]
                    and vals["proposals"] <= cuts["proposals_max"]
                    and wins >= cuts["at_least"]
                )
                table.append(
                    dict(
                        method=name,
                        service=svc,
                        scope=scope,
                        fits=len(sums),
                        sd=sd,
                        wins=wins,
                        passed=int(passed) if scope == "all" and svc == "-1" else "",
                        **vals,
                    )
                )
    save("summary", table)
    save("windows", bywindow)
    save("fits", fits)
    main = {r["method"]: r for r in table if r["scope"] == "all" and r["service"] == "-1"}
    gap = main["mlp"]["net"] - main["rule"]["net"]
    sd = main["mlp"]["sd"]
    print("MLP minus rule", gap, "SD", sd, "within two SD", abs(gap) <= cuts["sd_multiplier"] * sd)
    for name, r in main.items():
        if name.startswith(("shift_", "deadline_", "fifo_", "retry_")) and name.split("_")[
            -1
        ] not in ("0", "1", "6", "16", "32"):
            continue
        print(
            name,
            *[
                round(float(r[k]), 1) if r[k] != "" else "-"
                for k in ["net", "sd", "proposals", "wins", "gained", "lost", "pf_gain", "pf_loss"]
            ],
        )


if __name__ == "__main__":
    summarize()
