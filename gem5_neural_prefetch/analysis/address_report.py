"""Read the published replay without a simulator, NumPy or training packages."""

import argparse
import csv
from collections import defaultdict
from functools import cache
from pathlib import Path
from statistics import mean, stdev

OUT = Path(__file__).resolve().parents[1] / "measurement/address"


@cache
def table(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def only(rows, **fields):
    return [r for r in rows if all(r[k] == str(v) for k, v in fields.items())]


def group(rows, key):
    result = defaultdict(list)
    for r in rows:
        result[r[key]].append(r)
    return result


def totals(rows, field):
    return [sum(int(r[field]) for r in events) for events in group(rows, "seed").values()]


def avg(rows, field):
    return mean(totals(rows, field))


def cases(no_pr=False, service=-1):
    def windows(file):
        return [
            r for r in only(table(file), service=service) if not no_pr or "_pr_" not in r["window"]
        ]

    data = windows("windows")
    for name in dict.fromkeys(r["name"] for r in data):
        for mode in ("parallel", "matched", "serial"):
            g = only(data, name=name, mode=mode)
            if g:
                yield name, mode, g
    for name in ("frequency", "neural"):
        g = only(windows("confidence_later"), name=name)
        yield name + "_filtered", "parallel", [dict(r, proposed=r["proposals"]) for r in g]


def summary():
    for no_pr in [False, True]:
        for service in [-1, 128]:
            for name, mode, g in cases(no_pr, service):
                d = {
                    "scope": "nonPR" if no_pr else "all",
                    "service": service,
                    "name": name,
                    "mode": mode,
                    "seeds": len(group(g, "seed")),
                }
                for f in [
                    "events",
                    "proposed",
                    "success",
                    "gaps",
                    "pf",
                    "fixed",
                    "hit",
                    "gained",
                    "lost",
                    "net",
                    "net_ticks",
                    "stall",
                    "onset",
                    "d32",
                ]:
                    d[f] = avg(g, f)
                net = totals(g, "net")
                d.update(
                    net_sd=stdev(net) if len(net) > 1 else 0,
                    reach=100 * d["hit"] / d["gaps"],
                    proposal_success=100 * d["success"] / d["proposed"],
                    stall_gain=100 * d["net_ticks"] / d["stall"],
                )
                yield d


def report(no_pr=False, service=-1):
    print(
        "Without PageRank" if no_pr else "All later windows",
        "| recorded service" if service == -1 else "| 128-cycle service",
    )
    print(
        "Net is measured against the frozen gate with fixed address rules. Counts are seed means."
    )
    print(
        "Model                     Mode       Proposals     Gained     Lost        Net      SD    Reach"
    )
    for d in summary():
        if d["service"] != service or d["scope"] != ("nonPR" if no_pr else "all"):
            continue
        print(
            f"{d['name']:<25} {d['mode']:<10} {d['proposed']:>10,.0f} {d['gained']:>10,.1f} {d['lost']:>8,.1f} {d['net']:>10,.1f} {d['net_sd']:>7,.1f} {d['reach']:>7.3f}%"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    p.add_argument("--no-pr", action="store_true")
    p.add_argument("--service", choices=(-1, 128), type=int, default=-1)
    a = p.parse_args()
    if a.write:
        rows = list(summary())
        with (OUT / "summary.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    report(a.no_pr, a.service)
