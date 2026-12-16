"""Refit the best eight-input local gate from the frozen feature sweep."""

from route_fit import INPUTS, KEYS, PRICES, SEEDS, data, export, metrics, score, train
from route_trials import OUT, freeze, read, write


def main():
    folder = OUT / "attention"
    (folder / "models").mkdir(exist_ok=True, parents=True)
    # Smallest input bank compared on the same calibration target and prices.
    groups = INPUTS["local"]
    size = min(map(len, groups.values()))
    pick = next(
        r
        for r in read(OUT / "ranking.csv")
        if r["head"] == "local" and len(groups[r["features"]]) == size
    )
    rows = [r for r in read(OUT / "sweep.csv") if all(r[k] == pick[k] for k in KEYS)]
    assert sorted(int(r["seed"]) for r in rows) == sorted(SEEDS)
    tr, dev = data("local", 0), data("local", 1)
    ix = groups[pick["features"]]
    cuts = {}
    for r in rows:
        s = int(r["seed"])
        ((_, q),) = train(
            tr, s, ix, r["label"], int(r["hidden"]), float(r["lr"]), [int(r["epochs"])]
        )
        pred = score(dev, ix, q)
        stats = metrics(dev, pred)
        cuts[str(s)] = {k: int(r[k + "_cut"]) for k in PRICES}
        assert all(cuts[str(s)][k] == stats[k + "_cut"] for k in PRICES)
        export(folder / "models" / f"lean_{s}.txt", ix, q, cuts[str(s)]["middle"], dev, pred)
    freeze(folder / "lean.json", cuts)
    write(folder / "lean.csv", rows)


if __name__ == "__main__":
    main()
