"""Hold integer weights fixed and vary the cost of granting A or B.

Operate only on archived decision samples. Score the fraction of distinct
reachable targets minus the price times the fraction of queries accepted.
The denominator stays fixed as the prefilter changes.
"""

import csv
import subprocess
from pathlib import Path

import numpy as np
from address_data import EARLY, LATER, SEEDS
from brain_c_data import OUT, ROOT, WINDOWS
from brain_c_eval import load
from brain_c_fit import read, scores

RESULT = OUT.parent / "lists"
BIN = ROOT / "raw" / "brain" / "list_witness"
PRICES = (0.25, 0.5, 1.0, 2.0, 4.0)


def collect(windows):
    model = OUT / "models" / f"full_{SEEDS[0]}.txt"
    head = (
        (OUT.parent / "a" / "models" / f"full_{SEEDS[0]}.txt").read_text().splitlines()[0].split()
    )
    bins, width, stride = map(int, head[1:4])
    rows, history = [], []
    for k, w in enumerate(windows):
        rows.append(read(w, k, True))
        result = subprocess.check_output(
            [
                BIN,
                ROOT / "raw/m11" / w / "load.bin",
                str(WINDOWS[w]["period"]),
                model,
                str(width + (bins - 1) * stride),
            ]
        )
        history.append(np.frombuffer(result, dtype="u1")[rows[-1]["i"]])
    return np.concatenate(rows), np.concatenate(history)


def counts(ids, allow):
    return np.unique(ids[(ids > 0) & allow]).size


def cutoffs(z, eligible, ids, permit):
    # The maximum reachable score for one demand gives its threshold crossing.
    pos = np.flatnonzero(ids > 0)
    _, inv = np.unique(ids[pos], return_inverse=True)
    best = np.zeros(inv.max() + 1, dtype="i4")
    low = z.min()
    index = z - low + 1
    np.maximum.at(best, inv, np.where(permit[pos], index[pos], 0))
    n = index.max() + 2
    reward = np.bincount(best, minlength=n)[::-1].cumsum()[::-1] / len(best)
    cost = np.bincount(index[permit], minlength=n)[::-1].cumsum()[::-1] / eligible.sum()
    answer = {}
    for price in PRICES:
        gain = reward[1:] - price * cost[1:]
        # Highest threshold at an exact tie.
        answer[price] = int(low + len(gain) - 1 - np.argmax(gain[::-1]))
    return answer


def measure(windows, split, chosen):
    r, h = collect(windows)
    all_a = np.ones(len(r), bool)
    edge = r["x"][:, 0] > 0
    pa = r["a"] > 0
    pb = r["b"] > 0
    joint = pa & pb & (r["a"] != r["b"])
    total_a = counts(r["a"], all_a)
    total_b = counts(r["b"], edge)
    out = []
    for seed in SEEDS:
        feature, q, _, old, *_ = load("full", seed)
        z = scores(r, feature, q)
        if split == "early":
            cb = cutoffs(z[:, 1], edge, r["b"], edge)
        for threshold in (0, 1, 2, 4):
            local = h >= threshold
            if split == "early":
                ca = cutoffs(z[:, 0], all_a, r["a"], local)
                chosen[seed, threshold] = {
                    "frozen": old[:2],
                    **{str(p): (ca[p], cb[p]) for p in PRICES},
                }
            for price, (a, b) in chosen[seed, threshold].items():
                hit_a = local & (z[:, 0] >= a)
                hit_b = edge & (z[:, 1] >= b)
                pass_pair = hit_a & hit_b
                gate_a = hit_a & (~hit_b | (z[:, 2] >= old[2]))
                pair = gate_a & hit_b
                out.append(
                    {
                        "split": split,
                        "seed": seed,
                        "witness": threshold,
                        "price": price,
                        "cut_a": a,
                        "cut_b": b,
                        "events": len(r),
                        "linked": int(edge.sum()),
                        "local": int(local.sum()),
                        "queries": int((local | edge).sum()),
                        "joint_opportunities": int(joint.sum()),
                        "raw_pair": int(pass_pair.sum()),
                        "both": int(pair.sum()),
                        "paired_target": int((pair & joint).sum()),
                        "a_only": int((gate_a & ~hit_b).sum()),
                        "b_only": int((hit_b & ~gate_a).sum()),
                        "neither": int((~hit_b & ~gate_a).sum()),
                        "reach_a": counts(r["a"], gate_a),
                        "reach_b": counts(r["b"], hit_b),
                        "total_a": total_a,
                        "total_b": total_b,
                    }
                )
    return out


def main():
    RESULT.mkdir(exist_ok=True, parents=True)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O3",
            Path(__file__).with_name("list_witness.cc"),
            "-o",
            BIN,
        ],
        check=True,
    )
    cuts = {}
    data = measure(EARLY, "early", cuts)
    print("Thresholds frozen on the calibration split.", flush=True)
    data += measure(LATER, "later", cuts)
    with (RESULT / "thresholds.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
