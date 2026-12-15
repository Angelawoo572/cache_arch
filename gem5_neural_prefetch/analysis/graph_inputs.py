"""Audit what the scalar commit interface actually knows about its producers.

The pointer PCs label report rows only. All comparisons use the frozen gate.
The earlier MLP ablation tests feature availability on sampled address ranking,
separate from the full feedback experiment and the new issuer replay.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from statistics import mean, stdev

import numpy as np
from address_data import EARLY, FROZEN, OUT, SEEDS, WINDOWS, boundary, samples
from address_history import GROUPS, NAMES, read_history
from address_model import Spec, columns, integer, pack, train, training
from address_search import measure
from frozen_indicator import RAW
from indicator_data import arrays, read

REPORT = OUT.parent / "feedback"
SIGNAL = np.dtype(
    [
        ("pc", "<u8"),
        ("va", "<u8"),
        ("consumer", "<u8"),
        ("value", "<u8"),
        ("service", "<u4"),
        ("flags", "u1"),
        ("width", "u1"),
        ("relations", "u1"),
        ("form", "u1"),
    ]
)
assert SIGNAL.itemsize == 40


def write(name, rows):
    with (REPORT / f"graph_{name}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def slot(pc):
    return (pc ^ (pc >> 5) ^ (pc >> 11)) & (FROZEN["state"]["slots"] - 1)


def inspect(w):
    meta, x, _ = read_history(w)
    anchors = arrays(w)
    sig = np.memmap(RAW / "m12" / w / "signals.bin", dtype=SIGNAL, mode="r")
    period = WINDOWS[w]["period"]
    # Match the first linked return in a cycle to its one-cycle write port.
    # Locate the strictly earlier write to each hashed entry, then check its tag.
    i = np.flatnonzero(anchors["tap"] == 1)
    times = anchors["tick"][i] // period
    i = i[np.r_[True, times[1:] != times[:-1]]]
    p = sig[i]
    clock = anchors["tick"][i] // period
    now = meta["tick"] // period
    stride = 1 + int(anchors["tick"][-1]) // period
    key = slot(p["consumer"]) * stride + clock
    order = np.argsort(key)
    q = slot(meta["pc"]) * stride + now
    pos = np.searchsorted(key[order], q, side="left")
    idx = order[np.maximum(pos, 1) - 1]
    good = (pos > 0) & (p["consumer"][idx] == meta["pc"])
    age = np.where(good, now - clock[idx], 0)
    assert (age[good] >= 1).all()
    assert np.array_equal(x[:, NAMES.index("producer_valid")], good)
    encoded = np.floor(np.log2(np.minimum(age, 4095) + 1))
    assert np.array_equal(x[:, NAMES.index("producer_age")], encoded)
    val = p["value"][idx]
    assert np.array_equal(x[:, NAMES.index("producer_low")], np.where(good, val & 255, 0))
    degree = x[:, NAMES.index("relations")]
    ce = sig[meta["event"]]
    assert np.array_equal(ce["relations"], degree)
    assert np.array_equal(ce["pc"], meta["pc"])
    splits = {"later": np.ones(len(x), bool)}
    if w in EARLY:
        horizon = period * FROZEN["horizon"]
        cut = boundary(w)
        splits = {
            "prefix": meta["tick"] + horizon < cut,
            "validation": (meta["tick"] >= cut)
            & (meta["tick"] + horizon < int(anchors["tick"][-1])),
        }
    # These named load addresses are retrospective views of recorded features.
    # The model and the extractor never look them up to make a choice.
    keys = {
        int(r["consumer"], 16): (
            int(r["producer"], 16),
            4 if int(r["plus4"]) == int(r["total"]) else 0,
        )
        for r in read(REPORT / "oracle_pointers.csv")
        if r["window"].split("_")[1] == w.split("_")[1] and r["cohort"] == "all"
    }
    rows = []
    for split, keep in splits.items():
        for pc in [None, *keys]:
            take = keep if pc is None else keep & (meta["pc"] == pc)
            if not take.any():
                continue
            n = int(take.sum())
            valid = take & good
            retained = int(valid.sum())
            counts = degree[take]
            times = age[valid]
            row = {
                "window": w,
                "split": split,
                "pc": "all" if pc is None else hex(pc),
                "events": n,
                "no_relation": int((counts == 0).sum()),
                "one_relation": int((counts == 1).sum()),
                "multiple": int((counts >= 2).sum()),
                "max_relations": int(counts.max()),
                "return_valid": retained,
                "both": int((valid & (degree > 0)).sum()),
                "valid_no_relation": int((valid & (degree == 0)).sum()),
                "source_pcs": len(np.unique(p["pc"][idx[valid]])),
                "age_p50": float(np.median(times)) if retained else "",
                "age_p90": float(np.percentile(times, 90)) if retained else "",
                "within_horizon": int((times <= FROZEN["horizon"]).sum()),
                "fraction_valid": retained / n,
                "fraction_multiple": float((counts >= 2).mean()),
                "fraction_both": int((valid & (degree > 0)).sum()) / n,
                "source_pc": "",
                "source_match": "",
                "current_va_match": "",
            }
            if pc is not None:
                source, offset = keys[pc]
                linked = valid & (p["pc"][idx] == source)
                row.update(
                    source_pc=hex(source),
                    source_match=int(linked.sum()),
                    current_va_match=int((linked & (val + offset == ce["va"])).sum()),
                )
            rows.append(row)
    return rows


def evaluate(task):
    # Compare the same model shape and random initialization when masking only
    # historical returns. The original no_relation ablation also removes form
    # and count and uses a smaller first layer.
    seed, head = task
    full = Spec(
        inputs="all",
        label="credit",
        output=head,
        width=128 if head == "dense" else 8,
        hidden=4,
        lr=0.006,
        epochs=10,
        bits=8,
    )
    previous = read(OUT / "screen_seeds.csv")
    results = []
    tests = [(name, samples(name)) for name in ["dev", "test"]]
    for version in ["all", "no_relation", "no_return"]:
        spec = replace(full, inputs="no_relation" if version == "no_relation" else "all")
        raw, _ = training(spec.label, None)
        hidden = [NAMES.index(k) for k in GROUPS["relation"][2:]] if version == "no_return" else []
        old = raw[:, hidden].copy()
        try:
            raw[:, hidden] = 0
            _, p, vocab = next(train(spec, seed))
        finally:
            raw[:, hidden] = old
        model = pack(spec, p, vocab)
        for split, data in tests:
            x = data["x"][:, columns(spec)].copy()
            x[:, hidden] = 0
            z = integer(x, model)
            scores = measure(data["y"], z, vocab)
            if split == "dev" and version != "no_return":
                (ref,) = [
                    r
                    for r in previous
                    if r["inputs"] == version
                    and r["label"] == spec.label
                    and r["output"] == head
                    and int(r["seed"]) == seed
                    and int(r["hidden"]) == spec.hidden
                    and int(r["bits"]) == spec.bits
                    and int(r["epochs"]) == spec.epochs
                    and float(r["lr"]) == spec.lr
                ]
                for k, v in scores.items():
                    assert float(ref[k]) == v
            results.append(
                dict(seed=seed, head=head, inputs=version, split=split, events=len(x), **scores)
            )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    jobs = parser.parse_args().jobs
    with ProcessPoolExecutor(jobs) as pool:
        rows = [r for batch in pool.map(inspect, WINDOWS) for r in batch]
        write("inputs", rows)
        print("Verified all producer ages, tags and low bytes", flush=True)
        metrics = [
            r
            for batch in pool.map(evaluate, [(s, h) for s in SEEDS for h in ["frequent", "dense"]])
            for r in batch
        ]
    write("fits", metrics)
    summary = []
    for scope in ["dev", "test"]:
        for head in ["frequent", "dense"]:
            rows = [r for r in metrics if r["split"] == scope and r["head"] == head]
            baseline = [r["utility"] for r in rows if r["inputs"] == "all"]
            for variant in ["all", "no_relation", "no_return"]:
                group = [r for r in rows if r["inputs"] == variant]
                delta = [u - r["utility"] for u, r in zip(baseline, group, strict=True)]
                summary.append(
                    {
                        "split": scope,
                        "head": head,
                        "inputs": variant,
                        "seeds": len(group),
                        "top1": mean(r["top1"] for r in group),
                        "utility": mean(r["utility"] for r in group),
                        "full_minus_variant": mean(delta),
                        "difference_sd": stdev(delta),
                    }
                )
    write("ablation", summary)


if __name__ == "__main__":
    main()
