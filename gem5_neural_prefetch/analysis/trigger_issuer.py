"""Reserve the Fast handoffs charged by NpM9::issue in each aligned epoch.

issuer.bin contains only occupied epochs, as little-endian uint64 pairs
(absolute epoch, used credits). First/last ROI epochs can be partial.
This is retrospective reservation of all Fast credits, not online arbitration.
"""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from traversal_lifecycle import blocks
from warning_extract import STUDY, write_rows

# m9::Meter divides the absolute L2 cycle number by 16.
EPOCH_CYCLES = 16


def usage(events, period, budget, start, end):
    counts = {
        "issued_stride": 0,
        "issued_spp": 0,
        "post_issue_squashes": 0,
        "conventional_redundant": 0,
    }
    occupied = []
    previous = start
    for rows in events:
        ticks, code = rows[:, 0], rows[:, 1]
        if ticks[0] < previous or ticks[-1] > end or np.any(ticks[1:] < ticks[:-1]):
            raise ValueError("S7 timestamps outside the ROI or out of order")
        previous = ticks[-1]
        source, stage, reason = code & 255, (code >> 8) & 255, code >> 16
        if np.any((source != 1) & (source != 2)):
            raise ValueError("expected only Stride and SPP in the Fast run")
        # Cache rejections precede the handoff. A later squash gives no refund.
        sent = stage == 4
        counts["issued_stride"] += int(np.count_nonzero(sent & (source == 1)))
        counts["issued_spp"] += int(np.count_nonzero(sent & (source == 2)))
        counts["post_issue_squashes"] += int(np.count_nonzero((stage == 10) & (reason == 1)))
        rejected = (stage == 2) & ((reason == 1) | (reason == 2))
        counts["conventional_redundant"] += int(np.count_nonzero(rejected))
        occupied.append(ticks[sent] // (period * EPOCH_CYCLES))

    epochs, issued = np.unique(np.concatenate(occupied), return_counts=True)
    if np.any(issued > budget):
        raise ValueError("observed handoffs exceed the shared cap")
    packed = np.column_stack((epochs, issued.astype(np.uint64))).astype("<u8", copy=False)
    first, last = (tick // (period * EPOCH_CYCLES) for tick in (start, end))
    # Avoid inferring free slots at the boundaries. Warmup can use the same epoch.
    interior = issued[(epochs > first) & (epochs < last)]
    n = max(0, last - first - 1)
    counts.update(
        first_epoch=first,
        last_epoch=last,
        occupied_epochs=len(epochs),
        peak_credits=int(issued.max(initial=0)),
        interior_epochs=n,
        interior_full=int(np.count_nonzero(interior == budget)),
        interior_empty=n - len(interior),
        interior_used=int(interior.sum()),
        interior_free=budget * n - int(interior.sum()),
    )
    return packed, counts


def extract(row):
    window = row["window"]
    m5out = STUDY / "raw/m10" / window / "m5out"
    run = json.loads((m5out / "run_info.json").read_text())
    stats = json.loads((m5out / "m9.json").read_text())
    config = run["prefetchers"]["m9"]
    period, budget = run["clock_period_ticks"], config["budget"]
    if config["starts"] or stats["issued_btu"] or not budget:
        raise ValueError(f"{window} requires a capped Fast execution")
    with (m5out / "s7.u64le.gz").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != row["s7_sha256"]:
            raise ValueError(f"{window} S7 differs from the M10 ledger")
    packed, counts = usage(
        blocks(m5out, stats["s7_rows"]),
        period,
        budget,
        int(row["enable_tick"]),
        int(row["finish_tick"]),
    )
    for key in ("issued_stride", "issued_spp", "post_issue_squashes", "conventional_redundant"):
        if counts[key] != stats[key]:
            raise ValueError(f"{window} {key}: S7 {counts[key]} vs gem5 {stats[key]}")
    path = STUDY / "raw/m11" / window / "issuer.bin"
    path.parent.mkdir(parents=True, exist_ok=True)
    packed.tofile(path)
    print(window, counts["occupied_epochs"], "occupied epochs", flush=True)
    return {
        "window": window,
        "period": period,
        "epoch_cycles": EPOCH_CYCLES,
        "budget": budget,
        **counts,
        "issuer_sha256": hashlib.sha256(packed).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    with (STUDY / "measurement/warnings/captures.csv").open() as f:
        windows = list(csv.DictReader(f))
    with ProcessPoolExecutor(args.jobs) as pool:
        write_rows(STUDY / "measurement/triggers/issuer.csv", list(pool.map(extract, windows)))
