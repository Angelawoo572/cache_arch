"""Loss composition, learning-rate sensitivity and cycle-matched counterfactuals."""

import argparse
import json
from collections import defaultdict
from statistics import mean, stdev

from address_data import CFG, EARLY, SEEDS
from lead_a_data import WORK, outcomes, read, save
from lead_a_fit import fit, targets
from lead_a_select import replay
from stream_a_fit import model


def weights(a):
    table = []
    for omit in (None, *sorted({w.split("_")[1] for w in EARLY})):
        x = outcomes(a.bank, "train", omit)
        timely = x[:, :, 1]
        onset = x[:, :, 2]
        repeat = timely - onset
        labels = targets(x, None, "onset")
        table.append(
            {
                "omitted": omit or "none",
                "n": len(x),
                "onset": onset.sum(),
                "recurring": repeat.sum(),
                "onset_scale": repeat.sum() / max(1, onset.sum()),
                "price": labels[0, -1],
            }
        )
    save("balance", table)


def sensitivity(ref, jobs):
    a = model(ref)
    tasks = [
        (a, ref["target"], s, lr, CFG["stream_epochs"], None) for lr in CFG["lr"] for s in SEEDS
    ]
    results = fit(tasks, jobs, "sensitivity")
    groups = defaultdict(list)
    for r in results:
        groups[r["lr"], r["epoch"]].append(r)
    save(
        "sensitivity_mean",
        [
            dict(
                lr=lr,
                epoch=epoch,
                **{
                    k: mean(v[k] for v in group)
                    for k in ("score", "top1", "ap", "precision", "recall", "utility", "send_rate")
                },
            )
            for (lr, epoch), group in sorted(groups.items())
        ],
    )


def equalize(jobs):
    ref = read("selected")[0]
    trials = []
    for name in ("scalar", "linear", "counts"):
        rows = read(name) if name != "counts" else [{**ref, "file": "-", "seed": 0, "cut": 0}]
        for r in rows:
            spec = {**r, "ii": ref["ii"], "latency": ref["latency"]}
            trials.append((spec, {"model": name + "_padded"}))
    rows = replay(trials, "padded_later", jobs, False)
    rows.extend(
        r
        for r in read("later")
        if r["model"] in ("scalar", "linear", "counts", "selected", "shuffle")
    )
    summary = []
    for name in sorted({r["model"] for r in rows}):
        groups = defaultdict(list)
        for r in rows:
            if r["model"] == name:
                groups[int(r["seed"])].append(r)

        def sums(k, groups=groups):
            return [sum(int(r[k]) for r in group) for group in groups.values()]

        summary.append(
            dict(
                model=name,
                net_sd=stdev(sums("net")) if len(groups) > 1 else "",
                **{
                    k: mean(sums(k))
                    for k in (
                        "net",
                        "onset_net",
                        "proposals",
                        "issued",
                        "compute_drops",
                        "pf_gain",
                        "pf_loss",
                    )
                },
            )
        )
    save("timing", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=5)
    jobs = p.parse_args().jobs
    ref = json.loads((WORK / "winner.json").read_text())[0]
    weights(model(ref))
    sensitivity(ref, jobs)
    equalize(jobs)
