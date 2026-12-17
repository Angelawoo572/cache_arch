"""Expand the original early B price sweep with cheaper root grants."""

import numpy as np
from brain_c_eval import load
from brain_c_fit import read as samples
from brain_c_fit import scores
from dual_data import EARLY, OUT, SEEDS
from list_gate import PRICES, counts
from route_trials import LISTS, PAIR, freeze, read, write


def candidates(logits, target, prices):
    # Select the highest integer cutoff at a tie. Maximize fraction of
    # distinct reachable demands minus price times fraction of grants.
    order = np.argsort(-logits, kind="stable")
    value = logits[order]
    end = np.r_[np.flatnonzero(value[1:] != value[:-1]), len(order) - 1]
    keys = target[order]
    ids, where = np.unique(keys, return_index=True)
    reward = np.zeros(len(order), "i8")
    reward[where[ids > 0]] = 1
    reached = reward.cumsum()[end]
    grants = end + 1
    for price in prices:
        best = int(np.argmax(reached / reached[-1] - price * grants / len(order)))
        yield {
            "price": price,
            "cut": int(value[end[best]]),
            "allowed": int(grants[best]),
            "eligible": len(order),
            "targets": int(reached[best]),
            "total": int(reached[-1]),
        }


def main():
    old = read(LISTS / "thresholds.csv")
    data = np.concatenate([samples(w, k, True) for k, w in enumerate(EARLY)])
    eligible = data["x"][:, 0] > 0
    data = data[eligible]
    price = float(PAIR["price"])
    spacing = PRICES[1] / PRICES[0]
    grid = [price * spacing**e for e in (1, 0, -1, -2, -3, -4)]
    results = []
    for seed in SEEDS:
        feat, q, *_ = load("full", seed)
        score = scores(data, feat, q)[:, 1]
        rows = list(candidates(score, data["b"], grid))
        for r in rows:
            assert r["targets"] == counts(data["b"], score >= r["cut"])
            if r["price"] in PRICES:
                match = {
                    int(x["cut_b"])
                    for x in old
                    if x["split"] == "early"
                    and int(x["seed"]) == seed
                    and x["price"] != "frozen"
                    and float(x["price"]) == r["price"]
                }
                assert match == {r["cut"]}, (match, r)
        results.extend(dict(seed=seed, **r) for r in rows)
    write(OUT / "root_screen.csv", results)
    # Locate the elbow between the deployed policy and saturation. Compare
    # fractions of the additional targets and grants within each seed, then
    # average across seeds. The final grid point is the recall ceiling here.
    lower = [p for p in grid if p <= price]
    lookup = {(r["seed"], r["price"]): r for r in results}
    gaps = []
    for seed in SEEDS:
        path = [lookup[seed, p] for p in lower]

        def fraction(key):
            y = np.array([a[key] for a in path])
            assert np.all(y[1:] >= y[:-1]) and y[-1] > y[0]
            return (y - y[0]) / (y[-1] - y[0])

        gaps.append(fraction("targets") - fraction("allowed"))
    gain = np.mean(gaps, axis=0)
    assert gain.max() > 0
    freeze(
        OUT / "root_prices.json",
        {
            "elbow": lower[int(gain.argmax())],
            "broad": lower[-1],
            "gain": dict(zip(map(str, lower), gain.tolist(), strict=True)),
        },
    )


if __name__ == "__main__":
    main()
