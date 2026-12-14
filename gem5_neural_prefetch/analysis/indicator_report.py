"""Read the checked-in results for matched indicator policies. No trace files needed."""

import argparse
import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "measurement" / "indicator"
NAMES = {
    "all": "No filter",
    "react": "Reactive",
    "gap": "Future gap",
    "credit": "Shared credit",
    "lean_credit": "Lean credit",
}


def select(table, cycles, service, choice):
    with (RESULTS / table).open(encoding="utf-8") as f:
        return [
            r
            for r in csv.DictReader(f)
            if int(r["decision"]) == cycles
            and int(r["service"]) == service
            and r["choice"] == choice
        ]


def report(cycles, service, choice, by_window):
    rows = select("same_paired.csv", cycles, service, choice)
    eligible = {}
    with (RESULTS / "verify.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            eligible[r["window"]] = int(r["eligible"])
    windows = select("same_paired_windows.csv", cycles, service, choice)
    later = {r["window"] for r in windows}
    total = sum(eligible[w] for w in later)
    label = "observed" if service < 0 else str(service) + " cycles"
    rule = "fixed address rules" if choice == "preset" else "ideal line choice"
    print(f"Fast trace replay | {cycles} decision cycles | {label} service | {rule}")
    print(
        f"{len(later)} later windows | {total:,} eligible events | {int(rows[0]['gaps']):,} Fast gaps"
    )
    print("Gate             Launch   Reservations    Reached    Gained      Lost        Net")
    for row in rows:
        gains, losses = int(row["gained"]), int(row["lost"])
        coverage = (int(row["common"]) + gains) / int(row["gaps"])
        print(
            f"{NAMES[row['gate']]:<15} {int(row['accepted']) / total:7.2%}"
            f" {int(row['reserved']):14,} {coverage:10.2%}"
            f" {gains:9,} {losses:9,} {gains - losses:+10,}"
        )
    print(
        "Gains and losses compare the same loads against no filter. Reservations include empty slots."
    )
    if by_window:
        print("\nNet loads vs. no filter")
        print(f"{'Window':<33}{'Future gap':>13}{'Shared credit':>16}")
        for w in sorted(later):
            net = {
                r["gate"]: int(r["gained"]) - int(r["lost"]) for r in windows if r["window"] == w
            }
            print(f"{w:<33}{net['gap']:+13,}{net['credit']:+16,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, choices=(8, 16), default=16)
    parser.add_argument("--service", choices=("observed", "128"), default="observed")
    parser.add_argument(
        "--ideal", action="store_true", help="grant ideal line selection after reservation"
    )
    parser.add_argument(
        "--by-window", action="store_true", help="also show net changes by workload"
    )
    args = parser.parse_args()
    report(
        args.cycles,
        -1 if args.service == "observed" else 128,
        "packed" if args.ideal else "preset",
        args.by_window,
    )
