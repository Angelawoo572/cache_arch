"""Follow-up controls for gate storage and training-derived width."""

import argparse

import indicator_train as probe
import numpy as np
from indicator_data import RAW, save, windows
from indicator_sweep import run_study

# No prior line, delta/run, ratio, queue ports, relation form or raw PC/value features.
LEAN = [0, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 23, 31]


def fit():
    probe.SETS["lean"] = LEAN
    for row in windows():
        w = row["window"]
        probe.CACHE[w] = probe.sampled(w, "32")
    results = []
    for model, goal in zip(probe.EXTRA, ("blend", "credit")):
        for holdout in (False, True):
            results.extend(probe.trial((model, "lean", goal, 6, "32", holdout)))
    save("compact_probes.csv", probe.summarize(results))
    save("compact_probe_windows.csv", results)
    rows = []
    for w in probe.CACHE:
        omit = None if probe.later(w) else probe.kernel(w)
        train = [u for u in probe.CACHE if not probe.later(u) and probe.kernel(u) != omit]
        widths = []
        for i, tap in enumerate("CPF"):
            total = positive = 0
            for u in train:
                x, y = probe.CACHE[u]
                mask = (x[:, 0] == i) & (y["fixed"] > 0)
                positive += np.count_nonzero(mask)
                total += 4 * y["lanes"][mask].sum()
            mean = total / max(1, positive)
            k = int(np.clip(np.rint(mean), 1, 4))
            widths.append(k)
            rows.append(
                {
                    "window": w,
                    "tap": tap,
                    "positive": positive,
                    "mean_capped_targets": mean,
                    "width": k,
                }
            )
        (RAW / w / "widths.txt").write_text(" ".join(map(str, widths)) + "\n")
    save("widths.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    if not args.reuse:
        fit()
    if not args.fit_only:
        run_study(args.jobs, compact=True)
