"""Fit a shared per-field MLP on the early walk, hash and tree inputs.

Each uint8 row contains the temporal split, target, multi-field flag, word
index and eight causal features. Only the last eight columns enter the MLP.
A positive field predicts a link to the next observed demand with a residual
Fast+B gap. Every input contributes equally to training and calibration.
The probe offers at most two fields per source, so thresholding can accept
both, either or neither without a further rank competition.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from statistics import mean, stdev

import numpy as np

from online_runs import write
from relay_inputs import OUT, RAW
from temporal_fit import fit, pack, score
from temporal_trials import SEEDS

TRAIN = ("walk_train", "bucket_train", "branch_train")


def samples():
    """Share the calibration sample across fits and training samples across widths."""
    training = {seed: [] for seed in SEEDS}
    validation = []
    for i, name in enumerate(TRAIN):
        rows = np.fromfile(RAW/(name+".bin"), np.uint8).reshape(-1, 12)
        assert np.all(rows[:, :3] <= 1) and np.all(rows[:, 3] < 8)
        assert np.all(rows[:, 4:] < 16)
        train = np.flatnonzero(rows[:, 0] == 0)
        val = np.flatnonzero(rows[:, 0] == 1)
        if not len(train) or not len(val):
            raise ValueError(f"Empty temporal split in {name}")
        rng = np.random.default_rng([SEEDS[0], i, 1])
        validation.append(rows[rng.choice(val, min(8192, len(val)), replace=False)])
        for seed in SEEDS:
            rng = np.random.default_rng([seed, i, 0])
            training[seed].append(rows[rng.choice(train, min(4096, len(train)), replace=False)])
    return training, validation


def calibrate(net, validation):
    # Enumerate all attainable decisions on integer scores, including reject-all.
    scores = [score(net, group[:, 4:]) for group in validation]
    levels = np.unique(np.concatenate(scores))
    cuts = np.r_[levels, levels[-1]+1][::-1]
    macro = np.zeros(len(cuts))
    for group, z in zip(validation, scores):
        order = np.argsort(z)
        prefix = np.r_[0, np.cumsum(group[order, 1], dtype=np.int64)]
        index = np.searchsorted(z[order], cuts)
        tp = prefix[-1] - prefix[index]
        offered = len(z) - index
        macro += 2*tp/np.maximum(1, offered + prefix[-1])
    # Descending cutoffs break ties in favor of fewer proposals.
    best = int(np.argmax(macro))
    cut = int(cuts[best])
    summary = dict(cut=cut, thresholds=len(cuts), macro_f1=macro[best]/len(validation))
    for name, group, z in zip(TRAIN, validation, scores):
        target = group[:, 1].astype(bool)
        multi = group[:, 2].astype(bool)
        allow = z >= cut
        hit = int((allow & target).sum())
        sent, pos = int(allow.sum()), int(target.sum())
        measures = dict(val=len(group), positive=pos, accepted=sent, tp=hit,
                        precision=hit/max(1, sent), recall=hit/max(1, pos),
                        f1=2*hit/max(1, sent+pos), multi_fields=int(multi.sum()),
                        multi_accepted=int((multi & allow).sum()),
                        multi_tp=int((multi & allow & target).sum()))
        summary.update({name+"_"+key: value for key, value in measures.items()})
    return summary


def train(job):
    hp, seed, groups, validation = job
    h, steps, lr = hp
    data = np.concatenate(groups)
    weights = np.concatenate([np.full(len(g), 1/len(g)) for g in groups])
    net = fit(data[:, 4:], data[:, 1], weights, h, np.random.default_rng(seed), steps, lr)
    # Signed byte input and output weights, int16 hidden biases, int32 cutoff.
    row = dict(seed=seed, h=h, steps=steps, lr=lr, macs_per_field=9*h,
               packed_bytes=11*h+4, **calibrate(net, validation))
    for name, group in zip(TRAIN, groups):
        row[name+"_fit"] = len(group)
        row[name+"_fit_positive"] = int(group[:, 1].sum())
    return hp, row, net


def main(jobs):
    training, val = samples()
    grid = list(product((2, 4, 8), (48, 128), (.01, .04)))
    trials = {hp: [] for hp in grid}
    work = [(hp, seed, training[seed], val) for hp, seed in product(grid, SEEDS)]
    with ProcessPoolExecutor(jobs) as pool:
        for hp, row, net in pool.map(train, work):
            trials[hp].append((row, net))
    for group in trials.values():
        scores = [row["macro_f1"] for row, _ in group]
        for row, _ in group:
            row.update(mean_macro_f1=mean(scores), sd_macro_f1=stdev(scores))
    # Choose one configuration across seeds. Width and training length break ties.
    best = min(grid, key=lambda hp: (-trials[hp][0][0]["mean_macro_f1"], *hp))
    write(OUT/"field_sweep.csv", [r for group in trials.values() for r, _ in group])
    chosen = []
    for row, net in trials[best]:
        path = OUT/"models"/str(row["seed"])/"field.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(pack(net, row["cut"]))
        chosen.append(row)
    write(OUT/"field_selected.csv", chosen)
    print("field fits", len(work), "selected", best, "macro F1", chosen[0]["mean_macro_f1"])
    # Compare the smallest model within one initialization SD on early IPC.
    floor=chosen[0]["mean_macro_f1"]-chosen[0]["sd_macro_f1"]
    eligible=[hp for hp in grid if trials[hp][0][0]["mean_macro_f1"]>=floor]
    small=min(eligible,key=lambda hp:(hp[0],-trials[hp][0][0]["mean_macro_f1"],*hp[1:]))
    for row,net in trials[small]:
        path=OUT/"models"/str(row["seed"])/"compact.txt"
        path.write_text(pack(net,row["cut"]))
    write(OUT/"field_compact.csv",[r for r,_ in trials[small]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=5)
    main(parser.parse_args().jobs)
