"""Read frozen files only and audit the sparse later opportunities per stream."""

import argparse
import csv
import multiprocessing as mp

import numpy as np
from address_data import LATER, SEEDS
from brain_c_data import OUT
from brain_c_fit import FEATURES, build, hardware, read, scores
from brain_c_train import csvwrite, evaluate, gate, metrics


def load(fold, seed):
    with (OUT / "models.csv").open() as f:
        rec = next(r for r in csv.DictReader(f) if r["fold"] == fold and int(r["seed"]) == seed)
    prefix = "full" if fold == "full" else "omit_" + fold
    path = OUT / "models" / f"{prefix}_{seed}.txt"
    with path.open() as f:
        tag, *head = f.readline().split()
        n, h, shift, ttl, _, _ = map(int, head)
        macs, ii, delay, size, *cuts = map(int, f.readline().split())
        ix = list(map(int, f.readline().split()))
        features = rec["features"]
        assert tag == "brain1" and ix == FEATURES[features] and n == len(ix)
        assert [macs, ii, delay, size] == list(hardware(features, h).values())
        assert int(rec["ttl"]) == ttl
        w = np.array([list(map(int, f.readline().split())) for _ in range(h)], np.int32)
        v = np.array([list(map(int, f.readline().split())) for _ in range(6)], np.int32)
    q = w[:, 1:].T, w[:, 0], v[:, 1:].T, v[:, 0], shift
    return features, q, ttl, cuts, delay, int(rec["near"])


def audit(w):
    rows = read(w, 0, True)
    records = []

    def add(name, seed, a, b, queries=0, pending=0, **ap):
        m = metrics(rows, a, b)
        result = dict(window=w, model=name, seed=seed, queries=queries, pending=pending, **m)
        for k in ("apA", "apB", "apBoth", "apGap", "apNear"):
            result[k] = ap.get(k, "")
        for path, flag in (("A", a), ("B", b)):
            ids = rows[path.lower()]
            for delay in (1, 4, 8, 16, 32):
                x = ids[flag & (ids > 0) & (rows["slack" + path] >= delay)]
                result[f"{path}_plus{delay}"] = len(np.unique(x))
        records.append(result)

    add("all", 0, np.ones(len(rows), bool), rows["x"][:, 0] > 0)
    add("frozen", 811, rows["oldA"] > 0, rows["oldB"] > 0)
    for seed in SEEDS:
        for fold in ["full", w.split("_")[1]]:
            features, q, ttl, cut, delay, near = load(fold, seed)
            z = scores(rows, features, q)
            a, b, stat = gate(rows, z, cut, ttl, delay)
            add(
                "full" if fold == "full" else "omitted",
                seed,
                a,
                b,
                **stat,
                **evaluate(rows, z, near),
            )
            if fold != "full":
                a, b, stat = gate(rows, z, cut, 0, delay)
                add("omitted_fresh", seed, a, b, **stat)
                continue
            for mode in ("no_joint", "no_reuse", "constant_ttl"):
                local_cut = cut[:2] + [z[:, 2].min()] if mode == "no_joint" else cut
                a, b, stat = gate(
                    rows,
                    z,
                    local_cut,
                    0 if mode == "no_reuse" else ttl,
                    delay,
                    mode == "constant_ttl",
                )
                add(mode, seed, a, b, **stat)
    print("complete", w, len(records), flush=True)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    build()
    with mp.get_context("fork").Pool(parser.parse_args().jobs) as pool:
        csvwrite("later", [r for records in pool.map(audit, LATER) for r in records])
