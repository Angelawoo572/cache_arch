"""Lead available at the earliest sampled commit for each held-out first gap."""

import csv

import numpy as np
from warning_extract import OUT, ROOT, write_rows


def first_gap_timing(data, horizon):
    steps = data["first_steps"]
    valid = data[f"valid{horizon}"] & (data["history"][:, 0] == 0)
    idx = np.flatnonzero(valid & (steps > 0) & (steps <= horizon))
    # The anchors are in commit order. The earliest also has the most lead.
    first = idx[np.unique(data["first_id"][idx], return_index=True)[1]]
    return np.column_stack((steps[first], data["first_lead"][first], data["first_weight"][first]))


def summarize(window, values):
    step, lead, weight = values.T
    for lo, hi in ((1, 32), (1, 1), (2, 4), (5, 8), (9, 16), (17, 32)):
        keep = (lo <= step) & (step <= hi)
        if not np.any(keep):
            continue
        cycles = lead[keep]
        quartiles = np.quantile(cycles, [0.25, 0.50, 0.75])
        yield {
            "window": window,
            "min_step": lo,
            "max_step": hi,
            "targets": int(keep.sum()),
            "issued": int((cycles <= 0).sum()),
            "short": int(((cycles > 0) & (cycles < 144)).sum()),
            "possible": int((cycles >= 144).sum()),
            "p25_cycles": quartiles[0],
            "median_cycles": quartiles[1],
            "p75_cycles": quartiles[2],
            "stall_weight": weight[keep].sum(),
            "possible_weight": weight[keep & (lead >= 144)].sum(),
        }


if __name__ == "__main__":
    with (OUT / "captures.csv").open() as f:
        wins = [r["window"] for r in csv.DictReader(f) if not r["window"].endswith("__o0")]
    rows, pooled = [], []
    for win in wins:
        with np.load(ROOT / win / "fast_history.npz") as d:
            values = first_gap_timing(d, 32)
        rows.extend(summarize(win, values))
        pooled.append(values)
    write_rows(OUT / "fast_timing.csv", list(summarize("all", np.concatenate(pooled))) + rows)
