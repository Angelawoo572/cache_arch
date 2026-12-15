"""Early-selected capacity control and matched-input later address quality."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from address_data import LATER
from distance_encoders import evaluate
from stream_a_controls import summarize
from stream_a_data import BANKS, OUT, WORK, read, save
from stream_a_fit import Arch, data, forward
from stream_a_select import command, config, export, replay


def compact():
    # Keep only the shortest distance table, then apply the same early decision rule.
    rows = json.loads((WORK / "shortlist.json").read_text())
    depth = min(r["depth"] for r in rows)
    keys = {r["key"] for r in rows if r["depth"] == depth}
    feasible = [
        r for r in read("choice") if int(r["feasible"]) and r["variant"].split("@")[0] in keys
    ]
    best = max(feasible, key=lambda r: (float(r["net"]), float(r["ticks"]), -float(r["proposals"])))
    key, method = best["variant"].split("@")
    configs = []
    for r in rows:
        if r["key"] == key:
            path = export(r, OUT / "models" / f"compact_{r['seed']}.txt")
            configs.append(config(r, path, method))
    save("compact", configs)
    return configs


def unpack(r):
    bank = next(i for i, b in enumerate(BANKS) if all(int(r[k]) == v for k, v in vars(b).items()))
    header, idx, *weights = Path(r["file"]).read_text().splitlines()
    shuffled = bool(int(header.split()[4]))
    a = Arch(bank, int(r["steps"]), int(r["channels"]), int(r["hidden"]), r["features"], shuffled)
    assert list(map(int, idx.split())) == a.idx(False) + a.idx(True)
    params = []
    for line, (d, n) in zip(weights, a.shape(), strict=True):
        v = np.fromstring(line, dtype="i", sep=" ")
        params.append((v[1:-n].astype("i1").reshape(d, n), v[-n:], int(v[0])))
    return a, params


def matched(arms):
    # Every example uses the same historical logged-policy actions and issue calendar.
    program = []
    for w in LATER:
        with np.load("raw/feedback/" + w + "/test_direct.npz") as f:
            program.extend([w.split("_")[1]] * len(f["ids"]))
    program = np.array(program)
    records = []
    for arm in arms:
        for r in read(arm):
            a, p = unpack(r)
            x, h, y = data(a, "test")
            include = (program == r["omitted"]) if r["omitted"] != "none" else np.ones(len(y), bool)
            z, _ = forward(a, p, x[include], h[include] if a.steps else None, True)
            for split in ("all", "no_pr"):
                use = (program[include] != "pr") if split == "no_pr" else np.ones(len(z), bool)
                if use.any():
                    records.append(
                        dict(
                            split=split,
                            model=arm,
                            seed=int(r["seed"]),
                            omitted=r["omitted"],
                            **evaluate(z[use], y[include][use], int(r["cut"])),
                        )
                    )
    save("matched_later", records)
    results = []
    for split, arm, held in sorted({(r["split"], r["model"], r["omitted"]) for r in records}):
        g = [r for r in records if (r["split"], r["model"], r["omitted"]) == (split, arm, held)]
        metrics = {
            k: mean(r[k] for r in g)
            for k in (
                "events",
                "positive",
                "top1",
                "send_rate",
                "precision",
                "recall",
                "no_send_recall",
                "no_send_precision",
                "ap",
                "unmasked",
                "utility",
                "score",
            )
        }
        results.append(
            dict(
                split=split,
                model=arm,
                omitted=held,
                **metrics,
                score_sd=stdev(r["score"] for r in g),
            )
        )
    save("matched_summary", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    configs = compact()
    work = [
        (
            command("c" + str(r["seed"]), r),
            {
                "model": "compact",
                "seed": r["seed"],
                "cut": r["cut"],
                "ii": r["ii"],
                "latency": r["latency"],
                "omitted": "none",
            },
        )
        for r in configs
    ]
    summarize(replay(work, "compact_later", args.jobs, False), "compact_later")
    arms = [
        "selected",
        "compact",
        "scalar",
        "shuffle",
        "omit",
        "no_mass",
        "no_step",
        "no_reward",
        "no_fast",
    ]
    arms.extend(
        name
        for name in ("base", "interval", "service", "full", "residual")
        if (OUT / (name + ".csv")).exists()
    )
    matched(arms)
