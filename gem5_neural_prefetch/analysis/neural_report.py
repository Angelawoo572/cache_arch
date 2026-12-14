"""Read checked-in integer replay results using only the standard library."""

import argparse
import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev

OUT = Path(__file__).resolve().parents[1] / "measurement" / "neural"
MODELS = ("tree", "mlp", "tcn", "shuffled")


@lru_cache(None)
def table(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def only(rows, **filters):
    return [r for r in rows if all(str(v) == r[k] for k, v in filters.items())]


def per_seed(rows, field, subset="all"):
    groups = defaultdict(list)
    for r in rows:
        if subset == "nonPR" and "_pr_" in r["window"]:
            continue
        groups[int(r["seed"])].append(float(r[field]))
    assert len(groups) == 5
    return [mean(groups[k]) for k in sorted(groups)]


def ranks(family, split="later", subset="all", field="observed_ap", group="all", span=None):
    if span is None:
        rows = table(split + "_windows")
    else:
        rows = only(table("order"), span=span)
    return per_seed(only(rows, family=family, group=group), field, subset)


def totals(rows):
    def count(k):
        return sum(int(r[k]) for r in rows)

    def fraction(n, d):
        return 100 * count(n) / count(d)

    return {
        "reach": fraction("hit", "gaps"),
        "stall": fraction("hit_ticks", "stall_ticks"),
        "onset": fraction("hit_onset", "onset"),
        "query": fraction("queries", "eligible"),
        "launch": fraction("accepted", "eligible"),
        "selected": fraction("selected", "eligible"),
        "reserved": count("reserved"),
        "hit": count("hit"),
        "gained": count("gained"),
        "lost": count("lost"),
        "net": count("gained") - count("lost"),
        "c": count("fragments_C"),
        "p": count("fragments_P"),
        "f": count("fragments_F"),
    }


def summarize():
    keys = [
        "span",
        "subset",
        "gate",
        "policy",
        "timing",
        "decision",
        "query_ii",
        "service",
        "choice",
    ]
    acc = defaultdict(lambda: defaultdict(list))
    for span, src in [(4, "issuer"), (0, "reference"), (8, "h8"), (16, "h16")]:
        for r in table(src + "_windows"):
            for subset in ("all", "nonPR"):
                if subset == "nonPR" and "_pr_" in r["window"]:
                    continue
                key = (span, subset, *[r[k] for k in keys[2:]])
                acc[key][r["seed"]].append(r)
    for group, batches in acc.items():
        summary = dict(zip(keys, group))
        stats = [totals(v) for v in batches.values()]
        assert len(stats) == (1 if summary["policy"] == "control" else 5)
        summary["runs"] = len(stats)
        for k in stats[0]:
            vals = [s[k] for s in stats]
            summary[k] = mean(vals)
            summary[k + "_sd"] = stdev(vals) if len(stats) > 1 else 0
        yield summary


def reach(
    family, subset="all", choice="packed", timing="matched", service=-1, policy="and", span=4
):
    if family in ("credit", "gap"):
        policy = "original"
        span = 0
    if family in ("all", "react"):
        policy = "control"
    rows = only(
        table("comparison"),
        span=span,
        gate=family,
        subset=subset,
        choice=choice,
        timing=timing,
        service=service,
        policy=policy,
    )
    assert len(rows) == 1, (len(rows), family, subset, choice, timing, service, policy, span)
    return {
        k: float(v)
        for k, v in rows[0].items()
        if k not in ["gate", "subset", "choice", "timing", "policy"]
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="Rebuild comparison.csv")
    p.add_argument("--no-pr", action="store_true", help="Exclude both PageRank windows")
    p.add_argument("--service", type=int, choices=[-1, 128], default=-1)
    p.add_argument("--timing", choices=["matched", "hardware", "split", "pipe"], default="matched")
    a = p.parse_args()
    if a.write:
        rows = list(summarize())
        with (OUT / "comparison.csv").open("w") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    subset = "nonPR" if a.no_pr else "all"
    print(subset, a.timing, "recorded service" if a.service == -1 else "128-cycle service")
    print("Window-mean AP    gap    action    action on omitted algorithms")
    field = "observed_ap" if a.service == -1 else "fixed_ap"
    for m in MODELS:
        print(
            f"{m:15} {mean(ranks(m, 'later', subset, 'gap_ap')):.3f}    {mean(ranks(m, 'later', subset, field)):.3f}     {mean(ranks(m, 'unseen', subset, field)):.3f}"
        )
    print(
        "Pooled          query %   launch %  slots (M)   ideal %     fixed %     fixed net vs no filter"
    )
    controls = ("all", "react", "gap", "credit") if a.timing == "matched" else ()
    for m in (*controls, *MODELS):
        x, y = [reach(m, subset, c, a.timing, a.service) for c in ("packed", "preset")]
        print(
            f"{m:14} {x['query']:7.2f}  {x['launch']:8.2f}  {x['reserved'] / 1e6:9.3f}  {x['reach']:6.2f}±{x['reach_sd']:.2f}  {y['reach']:6.2f}±{y['reach_sd']:.2f}  {y['net']:+10,.0f}"
        )
    print(
        "± is sample SD across five fits. Shuffled gets the ordered schedule. Trees gap and credit use the earlier protocol."
    )


if __name__ == "__main__":
    main()
