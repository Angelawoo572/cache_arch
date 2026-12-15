"""Withheld-program refits and abstention diagnostics for the fixed bank.

Keep the original reference bank, family settings, logged M13 feedback and
frozen Indicator throughout. These transfer probes hold a program out of
the encoder fit and threshold calibration only. The family settings were
chosen on the pooled early windows.
"""

import argparse
import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from address_data import EARLY, LATER
from distance_encoders import (
    DATA,
    REPORT,
    WORK,
    Model,
    decode,
    evaluate,
    extract,
    forward,
    train,
    write,
)


def load_windows():
    # Same concatenation order as distance_data.sample.
    for split in ("train", "dev", "test"):
        labels = []
        for window in LATER if split == "test" else EARLY:
            with np.load(WORK / window / (split + "_direct.npz")) as source:
                labels.extend([window.split("_")[1]] * len(source["ids"]))
        DATA["labels_" + split] = np.array(labels)
        assert len(labels) == len(DATA["y_" + split])


def filtered(split, omit):
    x, h, y = extract(split)
    if not omit:
        return x, h, y
    labels = DATA["labels_" + split]
    keep = labels == omit if split == "test" else labels != omit
    return x[keep], h[keep], y[keep]


def retention(z, y):
    # Equal value for keeping all available predicted credit and skipping all attempts.
    winner = z[:, :-1].argmax(1)
    i = np.arange(len(z))
    margin = z[i, winner] - z[:, -1]
    earned = y[i, winner]
    credits = np.bincount(margin + 256, weights=earned, minlength=514)[::-1].cumsum()
    n = np.bincount(margin + 256, minlength=514)[::-1].cumsum()
    return int(257 - np.argmax(credits / max(1e-9, credits[-1]) - n / len(z)))


def compare(task):
    r, omit = task
    spec = Model(r["kind"], int(r["width"]), int(r["channels"]))
    seed = int(r["seed"])
    if omit:
        _, img = next(
            train(spec, *filtered("train", omit), seed, float(r["lr"]), [int(r["epoch"])])
        )
    else:
        img = decode(r["image"])
    dx, dh, dy = filtered("dev", omit)
    dev, _ = forward(spec, img, dx, dh, True)
    tx, th, ty = filtered("test", omit)
    test, _ = forward(spec, img, tx, th, True)
    primary = evaluate(dev, dy)["cut"]
    if not omit:
        assert primary == int(r["cut"])
    result = []
    for objective, cut in [("oracle", primary), ("own", retention(dev, dy)), ("unmasked", -256)]:
        for split, z, y in [("dev", dev, dy), ("test", test, ty)]:
            result.append(
                dict(
                    kind=spec.kind,
                    seed=seed,
                    omit=omit or "none",
                    objective=objective,
                    split=split,
                    **evaluate(z, y, cut),
                )
            )
    return result


def controls():
    # A no-action control has no bin, so its ranking and sent-line precision are undefined.
    winner = extract("train")[-1][:, :-1].sum(0, dtype="d").argmax()
    records = []
    for split in ("dev", "test"):
        x, _, y = extract(split)
        scores = np.zeros_like(y, dtype="i2")
        base = evaluate(scores, y, 257)
        for metric in ("precision", "top1", "unmasked", "ap"):
            base[metric] = ""
        records.append({"kind": "no_send", "split": split, **base})
        scores[:, winner] = 1
        records.append({"kind": "frequent_bin", "split": split, **evaluate(scores, y, 1)})
        scores[:, :-1] = np.rint(127 * x[:, : y.shape[1] - 1]).astype("i2")
        records.append({"kind": "peak_nonempty", "split": split, **evaluate(scores, y, 1)})
    write("controls", records)


def main(jobs):
    with np.load(WORK / "architecture.npz") as data:
        DATA.update(dict(data))
    load_windows()
    with (REPORT / "encoders_weights.csv").open() as f:
        selected = list(csv.DictReader(f))
    programs = sorted(set(DATA["labels_train"]))
    controls()
    rows = []
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork")) as pool:
        for j, run in enumerate(pool.map(compare, product(selected, [None, *programs]))):
            rows.extend(run)
            if j % 20 == 0:
                print(j, flush=True)
    write("transfer", [r for r in rows if r["omit"] != "none"])
    write("calibration", [r for r in rows if r["omit"] == "none"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=10)
    main(parser.parse_args().jobs)
