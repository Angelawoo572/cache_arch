"""Does timing need to move the highest-scoring distance, or just its cutoff?"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from address_data import CFG, EARLY, LATER, SEEDS
from bitmap_a_fit import DEGREES, cap, patches, rewards
from brain_results import group, means
from list_trials import RESULT, freeze
from local_data import BASE, BINS, WORK
from online_runs import write

# A common readout plus a signed slope over distance. Each context channel
# is evaluated once for the entire list. The final component is a constant.
SLOPE = {"shared": (), "position": (3,), "service": (1, 3), "pace": (0, 1, 2, 3)}
LABELS = ("prior", "fast", "residual")
K = int(BASE["kernel"])
POSITION = 2 * np.arange(BINS, dtype="i4") + 1 - BINS


@lru_cache(maxsize=16)
def raw(window):
    with np.load(WORK / (window + ".npz")) as z:
        return dict(z)


def sample(split, seed, label, include=None, arrival=None):
    xs, ys, edges, known, valid = [], [], [], [], []
    offset = 0
    for n, window in enumerate(LATER if split == 2 else EARLY):
        if include is not None and window not in include:
            continue
        z = raw(window)
        use = z["part"] == split
        x = z["x"][use].astype("i4")
        xs.append(x)
        valid.append(z["available"][use])
        which = use[z["obs"]] & (z["arrives"] if arrival is None else arrival(window))
        # Every candidate is evaluated with one extra readout cycle, including
        # controls, so changes in the deadline cannot improve a model's rank.
        i = np.cumsum(use)[z["obs"][which]] - 1
        k = z["bins"][which]
        demand = z["demand"][which]
        assert z["n"] < 2**32
        target = demand.astype("i8") + (n << 32)
        residual = np.load(WORK / (window + f"_{seed}.npy"))[which]
        fast = (z["fast"][which] == 1) | (z["fast"][which] == 2)
        assert not (residual & ~fast).any()
        if split == 0:
            pos = {"prior": z["original"][which], "fast": fast, "residual": residual}[label]
            # Each sampled demand contributes one unit across its timely options.
            _, inv, count = np.unique(demand[pos], return_inverse=True, return_counts=True)
            y = np.zeros((len(x), BINS, 2), "f")
            np.add.at(y[:, :, 0], (i[pos], k[pos]), 1 / count[inv])
            np.add.at(y[:, :, 1], (i[pos], k[pos]), z["onset"][which][pos] / count[inv])
            ys.append(y)
        cohort = z["original_miss"][which]
        edges.append(
            np.column_stack((offset + i[residual], k[residual], target[residual], cohort[residual]))
        )
        known.append(np.column_stack((offset + i[fast & ~residual], k[fast & ~residual])))
        offset += len(x)
    return (
        np.concatenate(xs),
        np.concatenate(ys) if ys else None,
        np.concatenate(edges),
        np.concatenate(known),
        np.concatenate(valid),
    )


def inputs(x, mode):
    history = patches(x, BINS, K)
    common = x[:, BINS : BINS + 3]
    extra = np.column_stack((x[:, BINS + 1 :], np.full(len(x), 127, dtype="i4")))[:, SLOPE[mode]]
    return history, common, extra


def train(x, y, mode, seed):
    history, base, extra = [v.astype("f") / 127 for v in inputs(x, mode)]
    pos = POSITION.astype("f") / BINS
    # Same initial filter, context and intercept for every ablation.
    rng = np.random.default_rng(seed)
    w = np.zeros(K + 4 + len(SLOPE[mode]), "f")
    w[: K + 3] = rng.normal(0, np.sqrt(2 / (K + 1)), K + 3)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    t = 0
    price = y.mean()
    assert price > 0
    for epoch in range(1, max(CFG["stream_epochs"]) + 1):
        perm = rng.permutation(len(x))
        for start in range(0, len(x), CFG["batch"]):
            ids = perm[start : start + CFG["batch"]]
            h = history[ids].reshape(-1, K)
            u = base[ids]
            z = extra[ids]
            logits = (
                (h @ w[:K]).reshape(-1, BINS)
                + (u @ w[K : K + 3] + w[K + 3])[:, None]
                + (z @ w[K + 4 :])[:, None] * pos
            )
            error = ((y[ids] + price) / (1 + np.exp(-logits)) - y[ids]) / len(ids)
            common = error.sum(1)
            grad = np.r_[
                h.T @ error.ravel(), u.T @ common, common.sum(), z.T @ (error @ pos)
            ].astype("f")
            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            w -= float(BASE["lr"]) * np.sqrt(1 - 0.999**t) / (1 - 0.9**t) * m / (np.sqrt(v) + 1e-8)
        if epoch in CFG["stream_epochs"]:
            # A common intercept is absorbed by calibration. Keep the score
            # multiplied by BINS to implement the ramp with integer adds.
            p = np.delete(w, K + 3)
            yield epoch, np.rint(127 * p / np.max(np.abs(p))).astype("i4")


def scores(x, mode, w):
    history, base, extra = inputs(x, mode)
    local = (history.reshape(-1, K) @ w[:K]).reshape(-1, BINS)
    return (local + (base @ w[K : K + 3])[:, None]) * BINS + (extra @ w[K + 3 :])[
        :, None
    ] * POSITION


def evaluate(dataset, mode, w, degree, cut=None):
    return evaluate_scores(dataset, scores(dataset[0], mode, w), degree, cut)


def evaluate_scores(dataset, value, degree, cut=None):
    x, _, targets, other, valid = dataset
    order = np.argsort(-value, axis=1, kind="stable")[:, :degree]
    ranks = np.take_along_axis(value, order, axis=1)
    # A blocked bin consumes its rank, never an issue or a place in the cap.
    available = np.take_along_axis(valid, order, axis=1)
    if cut is None:
        limit = int(cap() * len(x))
        pool = ranks[available]
        cut = (
            int(np.partition(pool, -limit - 1)[-limit - 1]) + 1
            if len(pool) > limit
            else int(pool.min(initial=0))
        )
    take = np.zeros_like(value, dtype=bool)
    np.put_along_axis(take, order, (ranks >= cut) & available, axis=1)
    i, k, tag, cohort = targets.T
    assert np.all(valid[i, k])
    match = take[i, k]
    credited = np.unique(tag[match])
    hit = np.unique(i[match] * BINS + k[match])
    nonresidual = np.unique(other[:, 0] * BINS + other[:, 1])
    # An earlier line can serve several demands. Count an unnecessary match
    # only when this proposal earned no distinct residual target.
    covered = np.setdiff1d(nonresidual, hit, assume_unique=True)
    return {
        "cut": cut,
        "decisions": len(x),
        "proposals": int(take.sum()),
        "useful": len(hit),
        "targets": len(credited),
        "reachable": len(np.unique(tag)),
        "original_miss_targets": len(np.unique(tag[match & (cohort == 1)])),
        "original_miss_reachable": len(np.unique(tag[cohort == 1])),
        "top_one": len(np.unique(tag[order[i, 0] == k])),
        "match_only_outside_target": int(take.ravel()[covered].sum()),
    }


def worker(seed):
    calibration = sample(1, seed, "residual")
    candidates = []
    for label in LABELS:
        x, y, *_ = sample(0, seed, label)
        reward = rewards(y, BASE["label"])
        for mode in SLOPE if label == "residual" else ["shared"]:
            for ep, w in train(x, reward, mode, seed):
                for degree in DEGREES:
                    result = evaluate(calibration, mode, w, degree)
                    candidates.append(
                        dict(
                            seed=seed,
                            label=label,
                            mode=mode,
                            epoch=ep,
                            degree=degree,
                            weights=" ".join(map(str, w)),
                            macs=BINS * K + 3 + max(0, len(SLOPE[mode]) - 1),
                            **result,
                        )
                    )
    return candidates


def lock(screen):
    """Choose a common epoch and degree across the five seeds for each family."""
    families = []
    for (label, mode, epoch, degree), items in group(
        screen, "label", "mode", "epoch", "degree"
    ).items():
        assert len(items) == len(SEEDS)
        families.append(
            {
                "label": label,
                "mode": mode,
                "epoch": epoch,
                "degree": degree,
                "targets": sum(r["targets"] for r in items),
                "proposals": sum(r["proposals"] for r in items),
                "macs": items[0]["macs"],
            }
        )
    ranking = sorted(
        families, key=lambda r: (-r["targets"], r["proposals"], r["macs"], r["epoch"], r["degree"])
    )
    write(RESULT / "local_ranking.csv", ranking)
    keys = ("label", "mode", "epoch", "degree")
    take = {tuple(items[0][k] for k in keys) for items in group(ranking, "label", "mode").values()}
    freeze(RESULT / "local_choice.json", {k: ranking[0][k] for k in keys})
    return [r for r in screen if tuple(r[k] for k in keys) in take]


def report_seed(settings):
    seed = settings[0][1]["seed"]
    test = sample(2, seed, "residual")
    for version, row in settings:
        w = np.fromstring(row["weights"], sep=" ", dtype="i4")
        stats = evaluate(test, row["mode"], w, row["degree"], row["cut"])
        yield dict(
            setting=version,
            **{k: row[k] for k in ("seed", "label", "mode", "epoch", "degree", "weights", "macs")},
            **stats,
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        screen = [r for batch in pool.map(worker, SEEDS) for r in batch]
    winners = lock(screen)
    matched = [
        r for r in screen if r["epoch"] == int(BASE["epoch"]) and r["degree"] == int(BASE["degree"])
    ]
    report = []
    for s in SEEDS:
        settings = [
            (tag, row)
            for tag, table in (("calibrated", winners), ("matched", matched))
            for row in table
            if row["seed"] == s
        ]
        report.extend(report_seed(settings))
    for _, cases in group(report, "setting", "seed").items():
        control = next(r for r in cases if r["mode"] == "shared" and r["label"] == "residual")
        for r in cases:
            r["vs_shared"] = r["targets"] - control["targets"]
            r["top_one_vs_shared"] = r["top_one"] - control["top_one"]
    totals = list(
        means(
            report,
            ["setting", "label", "mode"],
            [
                "macs",
                "decisions",
                "proposals",
                "useful",
                "targets",
                "reachable",
                "original_miss_targets",
                "original_miss_reachable",
                "top_one",
                "match_only_outside_target",
                "vs_shared",
                "top_one_vs_shared",
            ],
        )
    )
    write(RESULT / "local_screen.csv", screen)
    write(RESULT / "local_by_seed.csv", report)
    write(RESULT / "local_summary.csv", totals)
    for r in totals:
        print(
            r["setting"],
            r["label"],
            r["mode"],
            *[round(r[k], 2) for k in ("targets", "targets_sd", "top_one", "proposals")],
        )


if __name__ == "__main__":
    main()
