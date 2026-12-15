"""Compare signed whole-load gains, onset gains and exact-line calibration."""

import csv
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
from address_data import LATER
from distance_encoders import evaluate
from distance_select import PROTOCOL
from lead_a_data import OUT, examples, labels, read, save
from lead_a_fit import criterion
from stream_a_data import read as previous
from stream_a_diagnostics import unpack
from stream_a_fit import forward

METRICS = (
    "net",
    "gained",
    "lost",
    "onset_net",
    "d32_net",
    "proposals",
    "issued",
    "c_matches",
    "late",
    "pf_gain",
    "pf_loss",
    "compute_drops",
    "update_drops",
    "queue_drops",
    "ii_drops",
    "compute_wait",
    "work_cycles",
    "elapsed",
    "candidates",
    "updates",
)


def trials():
    return read("later") + read("conv_later")


def aggregate():
    rows = trials()
    # Old profiles were rerun to detect changes to slots, costs or outcome accounting.
    prior = {
        (r["window"], int(r["seed"]), r["model"]): r
        for r in previous("dense_later") + previous("compact_later")
    }
    lookup = {
        "prior_tcn": "selected",
        "prior_mlp": "scalar",
        "prior_compact": "compact",
        "prior_counts": "counts",
    }
    for r in rows:
        if r["model"] in lookup:
            old = prior[r["window"], int(r["seed"]), lookup[r["model"]]]
            assert all(r[k] == old[k] for k in METRICS)
    with (OUT.parents[1] / "feedback/windows.csv").open() as f:
        base = {
            r["window"]: float(r["global_net"]) for r in csv.DictReader(f) if r["service"] == "-1"
        }
    windows = []
    seeds = []
    summary = []
    for name in sorted({r["model"] for r in rows}):
        g = [r for r in rows if r["model"] == name]
        wins = 0
        for w in LATER:
            sub = [r for r in g if r["window"] == w]
            vals = {k: mean(int(r[k]) for r in sub) for k in METRICS}
            wins += vals["net"] >= base[w]
            windows.append(dict(model=name, window=w, global_net=base[w], **vals))
        for split in ("all", "no_pr"):
            collected = defaultdict(list)
            for r in g:
                if split == "all" or r["window"].split("_")[1] != "pr":
                    collected[int(r["seed"])].append(r)
            group = []
            for seed, results in collected.items():
                vals = {k: sum(int(r[k]) for r in results) for k in METRICS}
                group.append(dict(split=split, model=name, seed=seed, **vals))
            seeds.extend(group)
            means = {k: mean(r[k] for r in group) for k in METRICS}
            sd = {
                k + "_sd": stdev(r[k] for r in group) if len(group) > 1 else ""
                for k in ("net", "onset_net")
            }
            ok = (
                means["net"] >= PROTOCOL["net_min"]
                and means["proposals"] <= PROTOCOL["proposals_max"]
                and wins >= PROTOCOL["at_least"]
            )
            summary.append(
                dict(
                    model=name,
                    split=split,
                    **means,
                    **sd,
                    cycles=means["elapsed"] / max(1, means["issued"]),
                    wins=wins if split == "all" else "",
                    passes=int(ok) if split == "all" else "",
                )
            )
    save("windows", windows)
    save("seeds", seeds)
    save("summary", summary)
    paired = []
    comparisons = [("selected", r) for r in summary if r["model"] != "selected"]
    comparisons.extend(
        ("conv", r) for r in summary if r["model"] in ("scalar", "counts", "conv_dense")
    )
    comparisons.extend(("conv_omit", r) for r in summary if r["model"] in ("scalar_omit", "omit"))
    for reference, row in comparisons:
        main = {
            r["seed"]: r for r in seeds if r["model"] == reference and r["split"] == row["split"]
        }
        compare = {
            r["seed"]: r for r in seeds if r["model"] == row["model"] and r["split"] == row["split"]
        }
        for metric in ("net", "onset_net", "proposals"):
            diffs = [r[metric] - compare[s if s in compare else 0][metric] for s, r in main.items()]
            paired.append(
                {
                    "split": row["split"],
                    "comparison": reference + "_minus_" + row["model"],
                    "metric": metric,
                    "delta": mean(diffs),
                    "sd": stdev(diffs),
                }
            )
    save("paired", paired)


def matched():
    tests = []
    for name in sorted({r["model"] for r in trials()}):
        if name in ("counts", "prior_counts", "shuffle_full", "conv_dense"):
            continue
        if name.startswith("prior_"):
            rows = previous(
                {"prior_tcn": "selected", "prior_mlp": "scalar", "prior_compact": "compact"}[name]
            )
        else:
            rows = read(name)
        for r in rows:
            a, p = unpack(r)
            x, h, _, raw = examples(a, "test")
            alg = np.concatenate(
                [np.repeat(w.split("_")[1], len(labels(w, a.bank, "test"))) for w in LATER]
            )
            include = (alg == r["omitted"]) if r["omitted"] != "none" else np.ones(len(alg), bool)
            z, _ = forward(a, p, x[include], h[include] if a.steps else None, True)
            y = criterion(raw[include])
            for split in ("all", "no_pr"):
                use = (alg[include] != "pr") if split == "no_pr" else np.ones(len(y), bool)
                if use.any():
                    tests.append(
                        dict(
                            model=name,
                            seed=int(r["seed"]),
                            omitted=r["omitted"],
                            split=split,
                            **evaluate(z[use], y[use], int(r["cut"])),
                        )
                    )
    save("matched", tests)
    summary = []
    for name, held, split in sorted({(r["model"], r["omitted"], r["split"]) for r in tests}):
        group = [r for r in tests if (r["model"], r["omitted"], r["split"]) == (name, held, split)]
        scores = {
            k: mean(r[k] for r in group)
            for k in (
                "events",
                "positive",
                "send_rate",
                "hit",
                "recall",
                "precision",
                "ap",
                "top1",
                "utility",
                "score",
            )
        }
        summary.append(dict(model=name, omitted=held, split=split, **scores))
    save("matched_mean", summary)


if __name__ == "__main__":
    aggregate()
    matched()
