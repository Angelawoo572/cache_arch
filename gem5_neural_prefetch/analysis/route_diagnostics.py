"""Measure sensitivity to distance evidence without changing any labels or weights."""

import numpy as np
from route_fit import MODELS, PRICES, SEEDS, data, score
from route_trials import OUT, load, read, write


def parameters(seed):
    header, features, *layers = (MODELS / f"local_{seed}.txt").read_text().splitlines()
    _, n, h, shift, *_ = header.split()
    w = np.array([line.split() for line in layers[:-1]], dtype="i4")
    v = np.array(layers[-1].split(), dtype="i4")
    assert w.shape == (int(h), int(n) + 1)
    return list(map(int, features.split())), (w[:, 1:].T, w[:, 0], v[1:], v[0], int(shift))


def main():
    rows = data("local", 1)
    config = load("architecture.json")["local"]
    sweep = read(OUT / "sweep.csv")
    cuts = load("cuts.json")["local"]
    targets = rows["target"]
    results = []
    for s in SEEDS:
        features, q = parameters(s)
        (expected,) = [
            r
            for r in sweep
            if int(r["seed"]) == s and all(r[k] == str(v) for k, v in config.items())
        ]
        for variant, indices in (
            ("observed", []),
            ("zero_peak", [11]),
            ("zero_occupancy", [12]),
            ("empty", [11, 12]),
        ):
            x = rows.copy()
            x["x"][:, indices] = 0
            z = score(x, features, q)
            out = {"seed": s, "state": variant, "rows": len(rows), "min": z.min(), "max": z.max()}
            for price in PRICES:
                cut = cuts[str(s)][price]
                mask = z >= cut
                out[price + "_cut"] = cut
                out[price + "_admit"] = int(mask.sum())
                out[price + "_targets"] = np.unique(targets[mask & (targets > 0)]).size
                if not indices:
                    assert out[price + "_admit"] == int(expected[price + "_admit"])
                    assert out[price + "_targets"] == int(expected[price + "_reach"])
            results.append(out)
    write(OUT / "state_sensitivity.csv", results)


if __name__ == "__main__":
    main()
