"""Isolate threshold, capacity, output width and local-path use at L2."""

import argparse
import json

from brain_results import change, group, means, number
from list_results import check, exact, key, pooled
from list_trials import POLICY, RESULT, ROOT, SEEDS, read
from online_runs import windows, write


def contrasts(policy):
    enabled = policy["config"][2] >= 0
    on, off = ("l2", "toggle_a") if enabled else ("toggle_a", "l2")
    if not enabled:
        raise ValueError("the one-output control must have A enabled for this factorial comparison")
    return {
        "threshold": ("recut", "b_only"),
        "capacity": ("retained", "recut"),
        "list_without_a": (off, "retained"),
        "a_with_list": (on, off),
        "a_without_list": ("one_line", "retained"),
        "list_with_a": (on, "one_line"),
        "combined": (on, "b_only"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    runs = check("ablation", args.audit) + read(RESULT / "later.csv")
    original = [r for r in read(ROOT / "full.csv") if r["arm"] == "b_only"]
    index = exact(runs + original)
    outcomes = exact(
        read(RESULT / "coverage.csv")
        + read(RESULT / "ablation_coverage.csv")
        + [r for r in read(ROOT / "coverage.csv") if r["arm"] == "b_only"]
    )
    settings = json.loads(POLICY.read_text())
    rows = []
    for effect, (new, base) in contrasts(settings).items():
        for seed in map(str, SEEDS):
            for scope in ["all", "no_pr", "no_bc", *windows()]:
                subset = [
                    w
                    for w in windows()
                    if scope in ("all", w)
                    or (scope == "no_pr" and "_pr_" not in w)
                    or (scope == "no_bc" and "_bc_" not in w)
                ]
                this, previous = ([index[arm, seed, w] for w in subset] for arm in (new, base))
                row = {
                    "effect": effect,
                    "new": new,
                    "base": base,
                    "seed": seed,
                    "scope": scope,
                    "ipc_pct": change(this, previous, "ipc"),
                    "dram_pct": change(this, previous, "dram_bytes_per_ki"),
                    "windows_won": sum(
                        number(x, "ipc") > number(y, "ipc")
                        for x, y in zip(this, previous, strict=True)
                    ),
                }
                a, b = pooled(this), pooled(previous)
                for k in (
                    "ipc",
                    "dram_ki",
                    "macs",
                    "local_sent",
                    "roots_sent",
                    "children_sent",
                    "issued_btu",
                    "mac_util_pct",
                    "indicator_drops",
                    "list_children",
                ):
                    row[k] = a[k]
                    row[k + "_diff"] = a[k] - b[k]
                for k in ("net", "gained", "lost", "residual_now"):
                    row[k + "_diff"] = sum(
                        int(outcomes[key(x)][k]) - int(outcomes[key(y)][k])
                        for x, y in zip(this, previous, strict=True)
                    )
                rows.append(row)
    for _, items in group(rows, "scope", "seed").items():
        by = {r["effect"]: r for r in items}
        for m in ("ipc_pct", "dram_pct"):
            for route in [("list_without_a", "a_with_list"), ("a_without_list", "list_with_a")]:
                ratio = 1.0
                for step in ("threshold", "capacity", *route):
                    ratio *= 1 + by[step][m] / 100
                assert abs(ratio - 1 - by["combined"][m] / 100) < 1e-9
    measures = list(rows[0])[5:]
    summary = list(means(rows, ["effect", "new", "base", "scope"], measures))
    write(RESULT / "effects_by_seed.csv", rows)
    write(RESULT / "effects.csv", summary)
    for r in summary:
        if r["scope"] == "all":
            print(
                r["effect"],
                *(round(r[k], 4) for k in ("ipc_pct", "ipc_pct_sd", "dram_pct", "net_diff")),
            )


if __name__ == "__main__":
    main()
