"""Paired lower-width ablation with the same support and lead settings."""

import json

from address_data import SEEDS
from test_typed_b import parity, read
from typed_b_data import MODELS, OUT, build, dump
from typed_b_diagnostics import read as rows
from typed_b_fit import evaluate, export, fit, samples


def smaller():
    main = json.loads((OUT / "architecture.json").read_text())
    h = main["h"]
    d = main["d"] // 2
    label = main["label"]
    same = [
        r for r in rows("screen") if int(r["h"]) == h and int(r["d"]) == d and r["label"] == label
    ]
    best = max(same, key=lambda r: (float(r["f1"]), -int(r["epoch"])))
    rate = float(best["rate"])
    epoch = int(best["epoch"])
    for seed in SEEDS:
        for _, p in fit(samples("train"), seed, h, d, rate, epoch, label):
            pass
        dev = evaluate(samples("eval"), p)
        first = (MODELS / f"full_{seed}.txt").read_text().splitlines()[0].split()
        support, *leads = map(int, first[4:])
        out = MODELS / f"narrow_{seed}.txt"
        export(out, p, dev["cut"], support, leads)
        weights, cut, h = read(out)
        later = samples("test")
        parity(later, out, weights, h, cut)
        yield dict(
            seed=seed,
            h=h,
            d=d,
            label=label,
            rate=rate,
            epoch=epoch,
            development=dev["f1"],
            cpp_mismatches=0,
            **evaluate(later, weights, cut),
        )


if __name__ == "__main__":
    build("test_typed_b")
    dump("narrow", smaller())
