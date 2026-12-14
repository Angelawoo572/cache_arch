"""A second warning task, without conditioning the query on native Stride."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from warning_extract import HORIZONS, OUT, ROOT, write_rows
from warning_metrics import precision_area, priority_order
from warning_probe import SEED, SETS, fit, split, threshold


def sample(win, h, training):
    with np.load(ROOT / win / "control.npz") as d:
        ix = np.flatnonzero(d[f"valid{h}"])
        if training:
            ix = np.random.default_rng(SEED).choice(ix, min(len(ix), 40000), replace=False)
        # steps=1 for a future gap. Reuse the binary model training interface.
        return {
            "X": d["X"][ix],
            "steps": d[f"gap{h}"][ix].astype(int),
            "lead": d[f"lead{h}"][ix],
            "stall": d[f"stall{h}"][ix],
            "table": d[f"table{h}"][ix],
        }


def run(job):
    model, h, transfer = job
    with (OUT / "native.csv").open() as f:
        early, late = split([r["window"] for r in csv.DictReader(f)])
    train = {w: sample(w, h, True) for w in early}
    folds = sorted({w.split("_")[1] for w in late}) if transfer == "kernel" else ["all"]
    results = []
    for fold in folds:
        sets = [d for w, d in train.items() if w.split("_")[1] != fold]
        score = fit(sets, model, h, 7)
        tau, coin = threshold(np.concatenate([score(d["X"]) for d in sets]), 0.10)
        for index, win in enumerate(late):
            if fold != "all" and win.split("_")[1] != fold:
                continue
            d = sample(win, h, False)
            prediction = score(d["X"])
            tie = np.random.default_rng(SEED + index).random(len(prediction))
            order = priority_order(prediction, tie)
            gap = d["steps"] > 0
            early_gap = gap & (d["lead"] > 0)
            ap = precision_area(early_gap, prediction, order)
            fixed = (prediction > tau) | ((prediction == tau) & (tie < coin))
            rank = np.zeros(len(gap), bool)
            rank[order[: round(0.1 * len(rank))]] = True
            for policy, chosen in [("rank", rank), ("frozen", fixed)]:
                hit = chosen & early_gap
                ample = hit & (d["lead"] >= 144)
                results.append(
                    {
                        "model": model,
                        "horizon": h,
                        "transfer": transfer,
                        "window": win,
                        "policy": policy,
                        "queries": len(gap),
                        "alerts": int(chosen.sum()),
                        "gaps": int(gap.sum()),
                        "early": int(early_gap.sum()),
                        "hits": int(hit.sum()),
                        "room144": int(ample.sum()),
                        "still_gap": int((ample & d["table"]).sum()),
                        "stall": float(d["stall"].sum()),
                        "early_stall": float(d["stall"][early_gap].sum()),
                        "warned_stall": float(d["stall"][hit].sum()),
                        "room144_stall": float(d["stall"][ample].sum()),
                        "ap": ap,
                    }
                )
    print(job, flush=True)
    return results


def jobs():
    for h in HORIZONS:
        for m in ("random", "E0", "E3", "E7"):
            yield (m, h, "time")
        if h != 1:
            yield ("E7", h, "kernel")
        if h in (8, 32):
            for m in SETS:
                if m not in ("E0", "E3", "E7", "joint"):
                    yield (m, h, "time")


def summarize(rows):
    out = []
    for m, h, t in jobs():
        for pol in ("rank", "frozen"):
            group = [
                r
                for r in rows
                if (r["model"], r["horizon"], r["transfer"], r["policy"]) == (m, h, t, pol)
            ]
            total = {k: sum(r[k] for r in group) for k in list(group[0])[5:-1]}
            out.append(
                dict(
                    model=m,
                    horizon=h,
                    transfer=t,
                    policy=pol,
                    **total,
                    activation=total["alerts"] / total["queries"],
                    precision=total["hits"] / max(1, total["alerts"]),
                    early_recall=total["hits"] / max(1, total["early"]),
                    stall_share=total["room144_stall"] / max(1, total["stall"]),
                    mean_ap=np.mean([r["ap"] for r in group]),
                )
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for group in pool.map(run, jobs()) for r in group]
    write_rows(OUT / "control_windows.csv", rows)
    write_rows(OUT / "control.csv", summarize(rows))
