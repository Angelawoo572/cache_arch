"""Refit the ordered and shuffled temporal models at longer matched publication delays."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

from indicator_data import read
from indicator_train import kernel
from neural_data import CFG, OUT, collect, features, names, write
from neural_search import config, fit
from neural_select import coded, evaluate, infer
from neural_stream_cost import estimate
from neural_train import BLOCKS, prepare, selected


def refit(job):
    span, tag, family, row, seed = job
    spec = replace(config(row), tag=tag)
    if spec.arch == "tcn":
        spec = replace(spec, history=span, depth=span.bit_length() - 1)

    def block(window, split):
        x, h, shuffled, y = BLOCKS[window, split]
        return x, shuffled if family == "shuffled" else h, y

    x, h, y = collect(spec, [block(w, "prefix") for w in names()])
    epoch, bits = row["epoch"], row["bits"]
    model, _ = fit(spec, x, h, y, seed, epoch, [epoch])[epoch]
    weights = coded(spec, model, bits)
    cost = estimate(
        dict(
            id=f"{row['id']}-h{span}",
            family=family,
            seed=seed,
            **asdict(spec),
            features=x.shape[1],
            seq_features=h.shape[2],
            heads=y.shape[1],
            bits=bits,
            nodes=model.tree_.node_count if spec.arch == "tree" else 0,
        )
    )
    examples = len(x)
    del x, h, y
    rows = []
    for w in names(True):
        raw, seq, truth = block(w, "full")
        a, b = features(spec, raw, seq)
        scores = infer(spec, weights, bits, a, b)
        for group, mask in (
            ("all", slice(None)),
            ("healthy_C", (raw[:, 0] == 0) & (raw[:, 8] == 0)),
        ):
            labels = {key: v[mask] for key, v in truth.items()}
            rows.append(
                dict(
                    family=family,
                    seed=seed,
                    split="later",
                    window=w,
                    group=group,
                    train_examples=examples,
                    test_examples=len(scores[mask]),
                    gap_rate=labels["gap"].mean(),
                    action_rate=labels["observed"].mean(),
                    **evaluate(labels, scores[mask]),
                )
            )
    print("span", span, "seed", seed, family, flush=True)
    return cost, rows


def main(jobs):
    winners = selected()
    reference = winners["tcn"]
    scores, costs = [], []
    for depth in CFG["tcn_layers"]:
        span = reference["kernel"] ** depth
        tag = next(t for t, _, _, delay, _ in CFG["updates"] if delay == depth + 1)
        if span == reference["history"]:
            assert tag == reference["tag"]
            metrics = [
                r for r in read(OUT / "later_windows.csv") if r["group"] in ("all", "healthy_C")
            ]
            hardware = read(OUT / "stream_cost.csv")
        else:
            # prepare() shuffles only the valid suffix using the event ID before slicing.
            BLOCKS.clear()
            prepare(tag, span)
            trials = [
                (span, tag, family, row, seed)
                for seed in CFG["replicas"]
                for family, row in winners.items()
            ]
            with ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork")) as pool:
                results = list(pool.map(refit, trials))
            metrics = [m for _, rows in results for m in rows]
            hardware = [cost for cost, _ in results]
        assert len(hardware) == len(winners) * len(CFG["replicas"])
        assert len(metrics) == len(hardware) * len(names(True)) * 2
        scores.extend(dict(span=span, tag=tag, kernel=kernel(r["window"]), **r) for r in metrics)
        costs.extend(dict(span=span, **r) for r in hardware)
    write("order.csv", scores)
    write("order_cost.csv", costs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    main(parser.parse_args().jobs)
