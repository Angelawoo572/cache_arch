"""Test convergence of a convex readout without changing the selected head."""

import numpy as np
from address_data import CFG, EARLY, FROZEN, LATER, WINDOWS, boundary
from address_history import read_history
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from third_output import hidden, quantize, score, stats
from third_output_extract import WORK, write


def subset(w, split):
    d = WORK / w
    h = hidden(w)
    y = np.fromfile(d / "dictionary_label.u8", "u1")
    if split == "train":
        meta = read_history(w)[0]
        fit = np.flatnonzero(meta["tick"] + WINDOWS[w]["period"] * FROZEN["horizon"] < boundary(w))
        rng = np.random.default_rng(CFG["seed"] + EARLY.index(w))
        mask = np.sort(rng.choice(fit, min(CFG["screen_per_window"], len(fit)), replace=False))
    elif split == "dev":
        mask = np.fromfile(d / "third_dev.u8", "u1") > 0
    else:
        mask = slice(None)
    return h[mask], y[mask]


def main():
    x, y = map(np.concatenate, zip(*(subset(w, "train") for w in EARLY)))
    lr = LogisticRegression(solver="lbfgs", max_iter=1000, tol=1e-10)
    lr.fit(x / 32, y)
    params = np.r_[lr.coef_[0], lr.intercept_]
    model = quantize(params, 8)
    rows = []
    for split, wins in [("dev", EARLY), ("later", LATER)]:
        h, y = map(np.concatenate, zip(*(subset(w, split) for w in wins)))
        quantized = score(h, model)
        point = stats(quantized, y, 0)
        rows.append(
            dict(
                split=split,
                events=len(h),
                positive=int(y.sum()),
                iterations=lr.n_iter_[0],
                real_ap=average_precision_score(y, lr.decision_function(h / 32)),
                byte_ap=point["ap"],
                byte_brier=point["brier"],
                **model,
            )
        )
    write("convergence", rows)
    print(rows, flush=True)


if __name__ == "__main__":
    main()
