"""Audit the existing pass line and paired seed differences on the same later windows."""

import csv
from collections import defaultdict
from statistics import mean, stdev

from distance_select import PROTOCOL
from stream_a_data import OUT, read, save


def compare():
    with (OUT.parents[1] / "feedback/windows.csv").open() as f:
        global_net = {
            r["window"]: float(r["global_net"]) for r in csv.DictReader(f) if r["service"] == "-1"
        }
    details = []
    seeds = defaultdict(dict)
    for tag in ("dense", "compact", "residual", "qat"):
        if not (OUT / (tag + "_later.csv")).exists():
            continue
        details.extend(read(tag + "_later"))
        for r in read(tag + "_later_seeds"):
            seeds[r["model"], r["split"]][int(r["seed"])] = r
    windows = []
    report = []
    paired = []
    for name in sorted({r["model"] for r in details}):
        wins = 0
        for window, threshold in sorted(global_net.items()):
            matches = [r for r in details if (r["model"], r["window"]) == (name, window)]
            net = mean(int(r["net"]) for r in matches)
            wins += net >= threshold
            windows.append(
                {
                    "model": name,
                    "window": window,
                    "net": net,
                    "global_net": threshold,
                    "delta": net - threshold,
                    "proposals": mean(int(r["proposals"]) for r in matches),
                }
            )
        for split in ("all", "no_pr"):
            g = seeds[name, split]
            measured = {
                k: mean(int(r[k]) for r in g.values())
                for k in (
                    "net",
                    "gained",
                    "lost",
                    "proposals",
                    "issued",
                    "pf_gain",
                    "pf_loss",
                    "onset_net",
                    "d32_net",
                )
            }
            ok = (
                measured["net"] >= PROTOCOL["net_min"]
                and measured["proposals"] <= PROTOCOL["proposals_max"]
                and wins >= PROTOCOL["at_least"]
            )
            report.append(
                dict(
                    model=name,
                    split=split,
                    **measured,
                    sd=stdev(int(r["net"]) for r in g.values()) if len(g) > 1 else "",
                    wins=wins if split == "all" else "",
                    passed=int(ok) if split == "all" else "",
                )
            )
            if name == "selected":
                continue
            direct = seeds["selected", split]
            delta = [
                int(x["net"]) - int(g[seed if seed in g else 0]["net"])
                for seed, x in direct.items()
            ]
            paired.append(
                {
                    "comparison": "selected_minus_" + name,
                    "split": split,
                    "mean": mean(delta),
                    "sd": stdev(delta),
                    "greater_than_twice_sd": int(
                        abs(mean(delta)) > PROTOCOL["sd_multiplier"] * stdev(delta)
                    ),
                }
            )
    save("by_window", windows)
    save("standalone", report)
    save("paired", paired)


if __name__ == "__main__":
    compare()
