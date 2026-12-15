"""Paired comparisons, with all windows of one seed treated as a single run."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

OUT = Path(__file__).resolve().parents[1] / "measurement/routing"


def read(key):
    with (OUT / (key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def aggregate(rows, omit=False):
    totals = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if omit and r["window"].startswith("gap_pr_"):
            continue
        totals[r["variant"]][r["seed"]] += int(r["net"])
    return totals


def contrasts(rows):
    pairs = [
        ("selected", other)
        for other in (
            "prior",
            "bypass",
            "charged",
            "old_cut",
            "delta",
            "nearest",
            "no_A",
            "no_B",
            "local_rule",
            "local_lead_selected",
            "conv",
        )
    ] + [
        ("omit", "omit_delta"),
        ("conv", "conv_delta"),
        ("local_lead_selected", "local_lead_shuffle"),
        ("local_lead_selected", "local_lead_scalar"),
    ]
    for omit in (False, True):
        data = aggregate(rows, omit)
        for a, b in pairs:
            assert data[a].keys() == data[b].keys()
            diff = [data[a][k] - data[b][k] for k in data[a]]
            yield {
                "scope": "no_pr" if omit else "all",
                "a": a,
                "b": b,
                "delta": mean(diff),
                "sd": stdev(diff),
                "wins": sum(d > 0 for d in diff),
                "minimum": min(diff),
                "maximum": max(diff),
            }


def write(name, rows):
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    rows = read("test") + read("spatial")
    write("paired", list(contrasts(rows)))
    windows = []
    for w in sorted({r["window"] for r in rows}):
        data = aggregate(r for r in rows if r["window"] == w)
        windows.append(
            {
                "window": w,
                **{
                    k: mean(data[k].values())
                    for k in (
                        "selected",
                        "delta",
                        "charged",
                        "no_A",
                        "no_B",
                        "local_rule",
                        "conv",
                        "local_lead_selected",
                        "prior",
                    )
                },
            }
        )
    write("windows", windows)
