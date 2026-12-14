"""Choose a matched dual-head experiment using earlier windows only."""

import argparse
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product

import numpy as np
from indicator_data import OUT as PRIOR
from indicator_data import read, windows
from indicator_train import kernel, metrics
from neural_data import CFG, OUT, collect, load_window, names, write
from neural_model import Spec, integer, pack
from neural_search import average, encode, fit, predict


def coded(s, model, bits):
    return (
        pack(model, bits, fusion_only=True) if s.arch in ("mlp", "flat") else encode(s, model, bits)
    )


def infer(s, encoded, bits, x, h):
    return (
        integer(s, encoded, x, h, fusion_only=True)
        if s.arch in ("mlp", "flat")
        else predict(s, encoded, bits, x, h)
    )


def evaluate(y, q):
    # Credit is a fractional target. Rank utility against actual binary actions.
    r = {}
    for key, head in (("fixed", 0), ("observed", 0), ("gap", 1)):
        r[key + "_ap"], r[key + "_brier"] = metrics(y[key], q[:, head])
    r["credit_mse"] = float(np.mean((y["credit"] - q[:, 0] / 255) ** 2))
    r["utility"] = (r["fixed_ap"] + r["observed_ap"]) / 2
    return r


def cadence():
    cycles = sum(
        (int(w["finish_tick"]) - int(w["enable_tick"])) / int(w["period"])
        for w in windows()
        if w["window"] in names()
    )
    events = sum(
        int(w["eligible"])
        for w in read(PRIOR / "labels.csv")
        if w["window"] in names() and w["tap"] == "all"
    )
    return cycles / events


def query_ii(x, spec):
    if spec.arch == "tree":
        return 1
    groups = CFG["mac_lanes"] // 8
    if spec.arch == "flat":
        x += 8 * spec.history
    return math.ceil((x + spec.channels) / 8) * math.ceil(spec.hidden / groups) + math.ceil(
        spec.hidden / 8
    ) * math.ceil(2 / groups)


def candidates():
    for d, c, h, rate in product(
        CFG["tcn_layers"], CFG["stream_channels"], CFG["hidden"][:3], CFG["lr"]
    ):
        yield Spec(
            "tcn",
            label="credit+gap",
            history=2**d,
            kernel=2,
            depth=d,
            channels=c,
            hidden=h,
            lr=rate,
            tag="u" + str(d + 1),
        )
    for tag, *_ in CFG["updates"]:
        for dep in CFG["tree_depth"]:
            yield Spec("tree", label="credit+gap", tag=tag, depth=dep, lr=0, hidden=0)
        for h, rate in product(CFG["hidden"][:3], CFG["lr"]):
            yield Spec("mlp", label="credit+gap", tag=tag, hidden=h, lr=rate)


BLOCKS = {}


def run(job):
    index, s, seed = job
    train, dev = BLOCKS[s.tag]
    x, h, y = collect(s, train)
    a, b, _ = collect(s, dev)
    bounds = np.cumsum([len(r[0]) for r in dev])[:-1]
    epochs = CFG["stream_epochs"]
    results = []
    for epoch, (model, seconds) in fit(s, x, h, y, seed, max(epochs), epochs).items():
        for bits in [8] if s.arch == "tree" else [k for k in CFG["bits"] if k <= 8]:
            q = infer(s, coded(s, model, bits), bits, a, b)
            scores = [evaluate(t, v) for (_, _, t), v in zip(dev, np.split(q, bounds), strict=True)]
            other = average([r for r, w in zip(scores, names()) if kernel(w) != "pr"])
            results.append(
                dict(
                    id=f"{index}e{epoch}q{bits}",
                    **asdict(s),
                    bits=bits,
                    epoch=epoch,
                    seed=seed,
                    seconds=seconds,
                    ii=query_ii(x.shape[1], s),
                    **average(scores),
                    nonpr_utility=other["utility"],
                    nonpr_gap=other["gap_ap"],
                )
            )
    return results


def select(rows):
    # Maximize action AP within sustainable mean query throughput. Keep the
    # MLP matched in width, publication delay, optimizer and training steps.
    pool = {}
    for r in rows:
        pool.setdefault(r["id"], []).append(r)
    summary = []
    rate = cadence()
    for trials in pool.values():
        assert len(trials) == len(CFG["replicas"])
        head = {k: v for k, v in trials[0].items() if k not in ("seed", "seconds")}
        head.update(
            average(
                [
                    {
                        k: r[k]
                        for k in (
                            "fixed_ap",
                            "observed_ap",
                            "gap_ap",
                            "utility",
                            "nonpr_utility",
                            "nonpr_gap",
                            "credit_mse",
                            "fixed_brier",
                            "observed_brier",
                            "gap_brier",
                        )
                    }
                    for r in trials
                ]
            )
        )
        head.update(eligible_spacing=rate, feasible=int(head["ii"] <= rate))
        summary.append(head)

    def choose(valid):
        return max(
            (r for r in summary if r["feasible"] and valid(r)),
            key=lambda r: (r["utility"], r["gap_ap"], -r["ii"]),
        )

    tcn = choose(lambda r: r["arch"] == "tcn")
    mlp = next(
        r
        for r in summary
        if r["arch"] == "mlp"
        and all(r[k] == tcn[k] for k in ["tag", "hidden", "lr", "epoch", "bits"])
    )
    tree = choose(lambda r: r["arch"] == "tree" and r["tag"] == tcn["tag"])
    write("stream_search.csv", summary)
    winners = {"tree": tree, "mlp": mlp, "tcn": tcn, "shuffled": tcn}
    (OUT / "winners.json").write_text(json.dumps(winners, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=12)
    args = p.parse_args()
    for tag, *_ in CFG["updates"]:
        BLOCKS[tag] = [[load_window(w, tag, split) for w in names()] for split in ["fit", "dev"]]
    jobs = [(i, s, k) for i, s in enumerate(candidates()) for k in CFG["replicas"]]
    rows = []
    with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("fork")) as pool:
        for i, group in enumerate(pool.map(run, jobs)):
            rows.extend(group)
            if i % 20 == 0:
                print(i, len(jobs), flush=True)
    write("stream_search_seeds.csv", rows)
    select(rows)


if __name__ == "__main__":
    main()
