"""Freeze one pair of integer heads per seed, then test later and on omitted algorithms."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from time import perf_counter

import numpy as np
from indicator_data import RAW
from indicator_train import kernel, later, quantize
from neural_data import (
    CFG,
    FEATURES,
    MAXIMUM,
    OUT,
    WORK,
    collect,
    features,
    load_window,
    names,
    subset,
    write,
)
from neural_model import SIGMOID_LUT
from neural_search import config, fit
from neural_select import coded, evaluate, infer


def shuffle(seq, indices, history):
    """Fisher–Yates on each valid suffix. Use event identity only to draw a permutation."""
    v = (np.asarray(indices, dtype=np.uint32) + 1) * np.uint32(2654435761)
    out = seq.copy()
    valid = out[:, -history:, 0].sum(1)
    for i in range(history, 1, -1):
        use = np.flatnonzero(valid >= i)
        t = v[use]
        t ^= t << 13
        t ^= t >> 17
        t ^= t << 5
        v[use] = t
        j = (t % i).astype(int) - i
        out[use, -i], out[use, j] = out[use, j], out[use, -i]
    return out


def export(path, fam, s, model):
    cols = FEATURES[s.inputs]
    with path.open("w") as f:

        def line(*data):
            print(*data, file=f)

        line(
            fam,
            s.history,
            s.kernel,
            s.depth,
            s.channels,
            s.hidden,
            2,
            3 + len(cols),
            8 if s.history else 0,
        )
        line(-1, -2, -3, *cols)
        line(1, 1, 1, *MAXIMUM[cols].astype(int))
        line(*(range(8) if s.history else []))
        line(*SIGMOID_LUT)
        if fam == "tree":
            obj = model.tree_
            line(obj.node_count)
            for i in range(obj.node_count):
                line(
                    obj.children_left[i],
                    obj.children_right[i],
                    obj.feature[i],
                    int(np.floor(obj.threshold[i])),
                    *quantize(obj.value[i, :, 0]),
                )
        else:
            line(len(model))
            for w, b, shift in model:
                line(*w.shape, shift)
                line(*w.ravel())
                line(*b)


def selected():
    return json.loads((OUT / "winners.json").read_text())


BLOCKS = {}


def prepare(tag, history):
    for win in names() + names(True):
        ids = np.fromfile(RAW / win / "sample.bin", "<u4")
        x, h, t = load_window(win, tag, "full")
        hp = shuffle(h, ids, history)
        for split in ["full"] if later(win) else ["full", "prefix"]:
            k = subset(win, split)
            BLOCKS[win, split] = (x[k], h[k], hp[k], {key: a[k] for key, a in t.items()})


def run(job, work=WORK, modeldir=OUT / "models"):
    family, row, seed, omit = job
    s = config(row)
    bits, epochs = row["bits"], row["epoch"]

    def block(w, split):
        x, h, hp, y = BLOCKS[w, split]
        return x, hp if family == "shuffled" else h, y

    train = [block(w, "prefix") for w in names(omit=omit)]
    x, h, y = collect(s, train)
    model, seconds = fit(s, x, h, y, seed, epochs, [epochs])[epochs]
    weights = coded(s, model, bits)
    info = dict(
        id=row["id"],
        family=family,
        seed=seed,
        **asdict(s),
        features=x.shape[1],
        seq_features=h.shape[2],
        heads=y.shape[1],
        nodes=model.tree_.node_count if s.arch == "tree" else 0,
        bits=bits,
        epoch=epochs,
        examples=len(x),
        seconds=seconds,
    )
    key = f"{row.get('name', family)}_{seed}"
    if not omit:
        export(modeldir / (key + ".txt"), family, s, weights)
    tests = []
    start = perf_counter()
    for w in names(True) + (names() if not omit else []):
        if omit and kernel(w) != omit:
            continue
        raw, seq, truth = block(w, "full")
        a, b = features(s, raw, seq)
        q = infer(s, weights, bits, a, b)
        if not omit:
            q.tofile(work / w / (key + ".check"))
        if not later(w):
            continue
        for group, mask in (
            ("all", slice(None)),
            ("cold", raw[:, 7] == 0),
            ("history", raw[:, 7] > 0),
            ("C", raw[:, 0] == 0),
            ("P", raw[:, 0] == 1),
            ("F", raw[:, 0] == 2),
            ("healthy_C", (raw[:, 0] == 0) & (raw[:, 8] == 0)),
        ):
            qs = q[mask]
            if len(qs) == 0:
                continue
            t = {k: v[mask] for k, v in truth.items()}
            tests.append(
                dict(
                    family=family,
                    seed=seed,
                    split="unseen" if omit else "later",
                    window=w,
                    group=group,
                    train_examples=len(x),
                    test_examples=len(qs),
                    gap_rate=t["gap"].mean(),
                    action_rate=t["observed"].mean(),
                    **evaluate(t, qs),
                )
            )
    print(key, omit, round(seconds, 2), round(perf_counter() - start, 2), flush=True)
    return info, tests


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--phase", choices=["later", "unseen", "both"], default="both")
    args = p.parse_args()
    winners = selected()
    (OUT / "models").mkdir(exist_ok=True)
    prepare(winners["tcn"]["tag"], winners["tcn"]["history"])
    with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("fork")) as pool:
        for mode in ("later", "unseen"):
            if args.phase not in (mode, "both"):
                continue
            folds = [None] if mode == "later" else sorted({kernel(w) for w in names()})
            jobs = [
                (f, winners[f], seed, omit)
                for omit in folds
                for seed in CFG["replicas"]
                for f in winners
            ]
            results = list(pool.map(run, jobs))
            write(mode + "_windows.csv", [r for _, tests in results for r in tests])
            if mode == "later":
                write("fitted.csv", [m for m, t in results])


if __name__ == "__main__":
    main()
