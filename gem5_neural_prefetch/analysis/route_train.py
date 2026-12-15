"""Fit plan-conditioned risk and marginal utility on early windows only."""

import argparse
import csv
import json
import multiprocessing as mp
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from math import sqrt
from statistics import mean, stdev

import numpy as np
from address_data import CFG, EARLY, ROOT, SEEDS
from route_model import (
    FIELDS,
    GROUP,
    LAYOUT,
    PATHS,
    RECORD,
    Spec,
    calibrate,
    export,
    metrics,
    score,
    train,
)

REPORT = ROOT / "measurement/plan/c"
WEIGHTS = REPORT / "weights"
WORK = ROOT / "raw/plan/c"
ROWS = {}
LIMITS = {0: 32768, 1: 32768}


def write(name, records):
    rows = list(records)
    with (REPORT / f"{name}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def table(name):
    with (REPORT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def subset(w, split, cap=None):
    p = WORK.parent / w / "router.bin"
    rows = np.fromfile(p, RECORD)
    if rows.nbytes != p.stat().st_size:
        raise ValueError(f"Incomplete routing opportunities in {w}")
    ids = np.flatnonzero(rows["split"] == split)
    n = len(ids)
    if cap and n > cap:
        rng = np.random.default_rng(np.random.SeedSequence([CFG["seed"], EARLY.index(w), split]))
        ids = np.sort(rng.choice(ids, cap, replace=False))
    sample = rows[ids]
    assert np.isin(sample["risk"], [0, 1]).all()
    assert np.isfinite(sample["utility"]).all()
    assert (sample["kind"] < len(PATHS)).all()
    assert (sample["x"][:, :3].argmax(1) == sample["kind"]).all()
    return n, sample


def batches(wins, split, cap=None):
    chunks = []
    log = []
    for w in wins:
        n, r = subset(w, split, cap)
        chunks.append(r)
        for j, name in enumerate(PATHS):
            part = r[r["kind"] == j]
            u = part["utility"]
            log.append(
                {
                    "window": w,
                    "split": split,
                    "available": n,
                    "sample": len(r),
                    "kind": name,
                    "count": len(part),
                    "gap": int(part["risk"].sum()),
                    "gain": int((u > 0).sum()),
                    "loss": int((u < 0).sum()),
                    "positive_mass": float(np.maximum(u, 0).sum(dtype="d")),
                    "net": float(u.sum(dtype="d")),
                }
            )
    return chunks, log


def inputs():
    log = []
    for tag, cap in LIMITS.items():
        parts, rows = batches(EARLY, tag, cap)
        ROWS[tag] = parts
        log += rows
        print("split", tag, sum(map(len, parts)), flush=True)
    write("samples", log)


def collect(split, omit=""):
    return np.concatenate(
        [r for w, r in zip(EARLY, ROWS[split], strict=True) if w.split("_")[1] != omit]
    )


def build_check():
    WORK.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "analysis/test_route_mlp.cc",
            "-o",
            WORK / "check",
        ],
        check=True,
    )


def inference(path, x):
    out = subprocess.run([WORK / "check", path], input=x.tobytes(), capture_output=True, check=True)
    actual = np.frombuffer(out.stdout, "<i2").reshape(-1, 2)
    assert len(actual) == len(x)
    return actual


def verify(model, path, records, seed):
    rng = np.random.default_rng(seed)
    corners = rng.integers(-128, 128, (2048, len(FIELDS)), dtype="i1")
    corners[:3] = np.array([-128, 0, 127])[:, None]
    x = np.vstack([records["x"], corners])
    actual = inference(path, x)
    expected = score(model, x)
    if not np.array_equal(actual, expected):
        raise ValueError(f"Integer projection mismatch in {path.name}")
    return len(x)


def fit(job):
    spec, seed, epochs, tag, omit = job
    tr = collect(0, omit)
    dev = collect(1, omit)
    rows = []
    for epoch, model, rms in train(spec, tr, seed, epochs):
        pred = score(model, dev["x"])
        cuts = calibrate(dev["utility"], pred)
        rec = dict(
            seed=seed,
            risk=cuts[0],
            utility=cuts[1],
            **spec.cost(),
            **asdict(spec),
            epoch=epoch,
            rms=rms,
            omitted=omit or "none",
            **metrics(dev, pred, cuts),
        )
        if tag:
            dest = WEIGHTS / f"{tag}_{seed}.txt"
            export(model, dest)
            rec.update(
                policy=tag,
                file=str(dest.relative_to(ROOT)),
                verified=verify(model, dest, dev, seed),
            )
        rows.append(rec)
    return rows


def screen(pool):
    jobs = [
        (Spec(layout, width, rate), seed, CFG["stream_epochs"], "", "")
        for layout, width, rate, seed in product(
            ("small", "core", "full"), CFG["hidden"][:3], CFG["lr"], SEEDS
        )
    ]
    rows = []
    for i, run in enumerate(pool.map(fit, jobs), 1):
        rows.extend(run)
        if i % 15 == 0:
            print("screen", i, len(jobs), flush=True)
    write("fits", rows)
    return rows


def decide(rows):
    grouped = defaultdict(list)
    keys = ("layout", "hidden", "rate", "epoch")
    for r in rows:
        grouped[tuple(r[k] for k in keys)].append(r)
    summary = []
    for group in grouped.values():
        assert len(group) == len(SEEDS)
        base = {k: group[0][k] for k in keys + ("inputs", "ii", "latency", "macs", "model_bits")}
        for k in ["objective", "risk_ap", "utility_ap", "permits", "retained"]:
            base[k] = mean(r[k] for r in group)
            base[k + "_sd"] = stdev(r[k] for r in group)
        summary.append(base)
    peak = max(summary, key=lambda r: r["objective"])
    floor = peak["objective"] - peak["objective_sd"] / sqrt(len(SEEDS))
    # Prefer a faster scorer within one standard error of the best validation score.
    best = min(
        (r for r in summary if r["objective"] >= floor),
        key=lambda r: (r["ii"], r["model_bits"], -r["objective"]),
    )
    for r in summary:
        r.update(
            selected=int(r is best), peak=int(r is peak), within_one_se=int(r["objective"] >= floor)
        )
    return summary, best, peak


def params(best):
    spec = Spec(best["layout"], best["hidden"], best["rate"])
    return spec, [best["epoch"]]


def heads(chosen):
    """Calibrate each head separately to test whether two cutoffs help."""
    dev = collect(1)
    for row in chosen:
        pred = inference(ROOT / row["file"], dev["x"])
        for j, name in enumerate(("risk_only", "utility_only")):
            masked = pred.copy()
            masked[:, 1 - j] = 0
            cuts = calibrate(dev["utility"], masked)
            yield {
                **row,
                "policy": name,
                "risk": cuts[0],
                "utility": cuts[1],
                **metrics(dev, pred, cuts),
            }


def select(pool):
    trials = screen(pool)
    summary, best, peak = decide(trials)
    write("search", summary)
    print("selected", best, flush=True)
    spec, epochs = params(best)
    policy = {
        "fields": FIELDS,
        "layouts": LAYOUT,
        "groups": GROUP,
        "selected": best,
        "maximum": peak,
        "train_per_window": LIMITS[0],
        "dev_per_window": LIMITS[1],
        "seeds": SEEDS,
    }
    (REPORT / "policy.json").write_text(json.dumps(policy, indent=2) + "\n")
    chosen = [
        r
        for items in pool.map(fit, [(spec, i, epochs, "selected", "") for i in SEEDS])
        for r in items
    ]
    for result in chosen:
        assert any(all(original[k] == result[k] for k in original) for original in trials)
    write("selected", chosen)
    print("selected weights ready", flush=True)
    names = sorted({w.split("_")[1] for w in EARLY})
    jobs = [(spec, i, epochs, "omit_" + name, name) for name in names for i in SEEDS]
    write("omit", (r for items in pool.map(fit, jobs) for r in items))
    print("omitted weights ready", flush=True)
    write("heads", heads(chosen))
    full = replace(spec, layout="full")
    probes = {
        "full": full,
        "type_score": replace(spec, layout="type_score"),
        "gain": replace(spec, label="gain"),
    }
    probes.update({"no_" + k: replace(full, omit_group=k) for k in GROUP})
    jobs = [(s, i, epochs, name, "") for name, s in probes.items() for i in SEEDS]
    peak_spec, peak_epoch = params(peak)
    if peak != best:
        jobs += [(peak_spec, i, peak_epoch, "peak", "") for i in SEEDS]
    write("controls", (r for items in pool.map(fit, jobs) for r in items))
    print("controls ready", flush=True)


def main(jobs):
    REPORT.mkdir(parents=True, exist_ok=True)
    WEIGHTS.mkdir(exist_ok=True)
    build_check()
    inputs()
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("fork")) as pool:
        select(pool)
    print("PASS", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=5)
    main(p.parse_args().jobs)
