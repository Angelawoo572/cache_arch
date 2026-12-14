"""Spend one or more bytes per leaf on forecasting the first Fast gap."""

import json

import numpy as np
from indicator_data import M11, RAW, save, windows
from indicator_train import CFG, PORTABLE, later, metrics, quantize
from indicator_timing import timing_score
from sklearn.tree import DecisionTreeRegressor


def load(win):
    d = RAW / win
    ids = np.fromfile(d / "sample.bin", "<u4")
    x = np.fromfile(d / "sample32.bin", "<u2").reshape(len(ids), 32)
    y = np.memmap(d / "risk.bin", dtype="<u4", mode="r").reshape(-1, 2)[ids].astype(np.int64)
    a = np.memmap(d / "labels.bin", dtype="<u4", mode="r").reshape(-1, 8)[ids, 2] > 0
    return x[:, PORTABLE], y, a


def cuts(lead, horizon):
    edges = np.quantile(lead[lead > 0], np.arange(1, 8) / 8, method="inverted_cdf")
    return np.append(edges, horizon)


def targets(lead, edges):
    # Zero encodes no gap. Such an event is negative at every deadline.
    return (lead[:, None] > 0) & (lead[:, None] <= edges)


def mass(q):
    return np.diff(q.astype(np.int32), axis=1, prepend=0)


def decoder(tap, y, edges, deadlines, feasible):
    """Training-only fractions for each tap and interval, including service."""
    group = np.searchsorted(edges, y[:, 0])
    truth = np.column_stack((targets(y[:, 0], deadlines), feasible))
    table = np.empty((3, len(edges), truth.shape[1]), np.uint8)
    for t in range(3):
        for j in range(len(edges)):
            flags = (tap == t) & (y[:, 0] > 0) & (group == j)
            assert np.any(flags)
            table[t, j] = quantize(truth[flags].mean(axis=0))
    return table


def decode(tap, q, table):
    # Adjacent CDF differences give integer masses. The unused mass is no gap.
    out = np.empty((len(q), table.shape[2]), np.uint8)
    for t in range(3):
        sel = tap == t
        out[sel] = (mass(q[sel]) @ table[t] + 127) // 255
    return out


def run():
    design = json.loads((M11 / "design.json").read_text())
    cfg = design["reference"]
    names = [r["window"] for r in windows()]

    def collect(test):
        data = [load(w) for w in names if later(w) == test]
        return tuple(np.concatenate(col) for col in zip(*data))

    x, y, action = collect(False)
    z, yt, at = collect(True)
    feasible = timing_score(y, x[:, 0], cfg) >= 0
    ft = timing_score(yt, z[:, 0], cfg) >= 0
    deadlines = cuts(y[:, 0], design["horizon"])
    actual = targets(yt[:, 0], deadlines)
    groups = {"pooled": np.arange(len(z))}
    groups.update({t: np.flatnonzero(z[:, 0] == i) for i, t in enumerate("CPF")})
    groups.update(zip((w for w in names if later(w)), np.split(groups["pooled"], len(names) // 2)))
    records = []
    tasks = [(f"cdf{k}", deadlines[8 // k - 1 :: 8 // k], None) for k in (1, 2, 4, 8)]
    for name, edges, label in tasks + [
        ("budget", [], feasible),
        ("action", [], action),
    ]:
        if label is None:
            label = targets(y[:, 0], edges)
        model = DecisionTreeRegressor(max_depth=6, min_samples_leaf=128, random_state=CFG["seed"])
        model.fit(x, label)
        q = quantize(model.predict(z)).reshape(len(z), -1)
        if len(edges):
            table = decoder(x[:, 0], y, edges, deadlines, feasible)
            scores = decode(z[:, 0], q, table)
            gap, score = scores[:, -2], scores[:, -1]
            assert np.array_equal(gap, q[:, -1])
        else:
            gap = score = q[:, 0]
        for key, ix in groups.items():
            ap, brier = metrics(ft[ix], score[ix])
            g_ap, g_brier = metrics(actual[ix, -1], gap[ix])
            a_ap, a_brier = metrics(at[ix], score[ix])
            errors = []
            if len(edges):
                errors = [metrics(actual[ix, j], scores[ix, j])[1] for j in range(7)]
            records.append(
                {
                    "group": key,
                    "model": name,
                    "queries": len(ix),
                    "gaps": int(actual[ix, -1].sum()),
                    "feasible": int(ft[ix].sum()),
                    "actions": int(at[ix].sum()),
                    "edges_cycles": "/".join(map(str, edges)),
                    "leaves": model.get_n_leaves(),
                    "output_bytes": q.shape[1] * model.get_n_leaves(),
                    "budget_lut_bytes": 3 * len(edges),
                    "when_brier": np.mean(errors) if errors else "",
                    "gap_ap": g_ap,
                    "gap_brier": g_brier,
                    "budget_ap": ap,
                    "budget_brier": brier,
                    "action_ap": a_ap,
                    "action_brier": a_brier,
                }
            )
        print(name, len(x), len(z), flush=True)
    save("bins.csv", records)


if __name__ == "__main__":
    run()
