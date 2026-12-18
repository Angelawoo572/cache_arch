"""Recalibrate Gate A while paying for every launch and crediting each key once.

query_examples.cc writes the ordinal i in the original detected stream. A
lead k is labeled with sample i+k, even when that sample cannot itself start
a walk. Ordinals need not be contiguous. Group and ordinal index labels only.

Run after qgate.py on the same training and validation CSVs. Verify the old
120 quantized replay results and selected images before exporting new ones.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from statistics import mean, stdev

import numpy as np

import qgate as q


class Targets:
    def __init__(self, validation):
        _, gain, _, w = validation
        rows = np.loadtxt(q.RAW / "gate_validation.csv", delimiter=",", skiprows=1,
                          usecols=(0, 1, 2), dtype=np.int64, ndmin=2)
        order = np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))
        rows = rows[order].reshape(len(w), len(q.LEADS), 3)
        assert np.all(rows[:, :, 2] == q.LEADS)
        group, source = rows[:, 0, :2].T
        # Keep the exact (stream, target ordinal) pair. A compact row number
        # would silently map a lead to the wrong key across a missing ID.
        pairs = rows[:, :, :2].copy()
        pairs[:, :, 1] += q.LEADS
        dest, ind = np.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
        self.index = ind.reshape(gain.shape)
        self.weight = np.empty(len(dest))
        self.interior = np.zeros(len(dest), dtype=bool)
        holes = 0
        for tag in np.unique(group):
            src = source[group == tag]
            mask = dest[:, 0] == tag
            ids = dest[mask, 1]
            self.weight[mask] = 1 / len(src)
            self.interior[mask] = np.isin(ids, src)
            missing = int(src[-1] - src[0] + 1 - len(src))
            holes += missing
            print("Validation group", tag, "source IDs", src[0], "to", src[-1],
                  "queries", len(src), "missing inside span", missing, "targets", len(ids),
                  "targets beyond final source", int((ids > src[-1]).sum()), flush=True)
        assert np.all(self.weight[self.index] == w[:, None])
        self.ceiling = np.zeros(len(dest))
        np.maximum.at(self.ceiling, self.index.ravel(), gain.ravel())
        self.available = self.ceiling @ self.weight
        self.info = dict(source_holes=holes, targets=len(dest),
                         targets_without_source=int((~self.interior).sum()),
                         opportunity=self.ceiling.sum())

    def measure(self, targets, gain, cost, w, use):
        selected = targets[use]
        # A second launch only improves the estimated coverage if it reaches
        # more timely hops of the same key. Neither launch gets a cost refund.
        credit = np.zeros_like(self.ceiling)
        np.maximum.at(credit, selected, gain[use])
        hits = np.bincount(selected, minlength=len(credit))
        saved = credit @ self.weight
        reads = cost[use] @ w[use]
        denom = self.available + reads
        return dict(unique_score=2 * saved / denom if denom else 0.,
                    credited_gain=credit.sum(), launches=len(selected),
                    duplicates=int(len(selected) - (hits > 0).sum()),
                    drops=int((hits == 0).sum()),
                    drops_with_source=int(((hits == 0) & self.interior).sum()),
                    drops_with_opportunity=int(((hits == 0) & (self.ceiling > 0)).sum()),
                    raw_gain=gain[use].sum(), reads=cost[use].sum()), reads


def trial(hp, train, validation, targets, archived):
    # q.trial uses exactly the old fitter, activation quantizer and calibration.
    row, net = q.trial(hp, train, validation)
    for k, value in row.items():
        if k == "label":
            assert archived[k] == value
        else:
            assert np.isclose(float(archived[k]), value, atol=1e-12, rtol=1e-12), (hp, k)
    if int(archived["chosen"]):
        image = q.OUT / "models" / str(row["seed"]) / "gate.txt"
        assert image.read_text() == q.pack(net, row["cut"])

    f, gain, cost, weights = validation
    logits = q.score(net, q.expand(f)).reshape(gain.shape)
    choice = logits.argmax(axis=1)
    take = np.arange(len(f)), choice
    peak = logits[take]
    prev, best, winner = None, None, (-1.,)
    for cut in np.append(q.cuts(peak), peak.max() + 1):
        use = peak >= cut
        result, reads = targets.measure(targets.index[take], gain[take], cost[take], weights, use)
        hist = np.bincount(choice[use], minlength=len(q.LEADS))
        result.update(cut=int(cut), **{f"lead_{k}": int(n) for k, n in zip(q.LEADS, hist)})
        if cut == row["cut"]:
            prev = result
        key = (result["unique_score"], -reads, -result["launches"])
        if key > winner:
            best, winner = result, key
    assert prev["raw_gain"] == row["gain"] and prev["reads"] == row["reads"]
    summary = {k: row[k] for k in ("width", "steps", "lr", "label", "seed", "queries")}
    summary.update(q.resources(row["width"]), **targets.info,
                   original_chosen=int(archived["chosen"]), original_score=row["score"])
    summary.update({"original_" + k: v for k, v in prev.items()})
    summary.update(best)
    return summary, net


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    train = q.training(q.dataset("train"))
    validation = q.dataset("validation")
    targets = Targets(validation)
    with (q.OUT / "qgate.csv").open() as f:
        archived = {(int(r["width"]), int(r["steps"]), float(r["lr"]), r["label"],
                     int(r["seed"])): r for r in csv.DictReader(f)}
    settings = list(product(q.WIDTHS, (48, 128), (.01, .04), q.LABELS, q.SEEDS))
    assert len(archived) == len(settings) == 120 and set(archived) == set(settings)
    models = {}
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = pool.map(lambda hp: trial(hp, train, validation, targets, archived[hp]), settings)
        for hp, result in zip(settings, jobs):
            models.setdefault(hp[:-1], []).append(result)

    def rank(hp):
        rows = [r for r, _ in models[hp]]
        return mean(r["unique_score"] for r in rows), -rows[0]["cycles"], -rows[0]["macs"]

    winner = max(models, key=rank)
    summary = []
    for hp, results in models.items():
        dev = stdev(r["unique_score"] for r, _ in results)
        for row, net in results:
            row.update(chosen=int(hp == winner), mean_score=rank(hp)[0], sd_score=dev, parity_cases=0)
            if hp == winner:
                image = q.OUT / "models" / str(row["seed"]) / "unique.txt"
                image.write_text(q.pack(net, row["cut"]))
                row["parity_cases"] = q.verify(q.RAW / "qgate_check", image, row, net, validation)
            if row["original_chosen"] or row["chosen"]:
                print("Seed", row["seed"], "old choice" if row["original_chosen"] else "",
                      "new choice" if row["chosen"] else "", "credited gain, duplicates, drops",
                      [(row[p + "credited_gain"], row[p + "duplicates"], row[p + "drops"])
                       for p in ("original_", "")], flush=True)
            summary.append(row)
    q.write(q.OUT / "unique.csv", summary)
    print("All original fits verified. Unique selection", winner, rank(winner), flush=True)


if __name__ == "__main__":
    main()
