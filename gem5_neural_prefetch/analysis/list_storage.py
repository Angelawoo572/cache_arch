"""Logical storage above Fast for shared roots and selective local prediction.

Run python -B analysis/list_storage.py from the study. Each row sizes the
relation bank and maximum issued list for that design. The full build column
instead keeps the largest supported list and the LLC port for every arm.
These are field counts, not the sizes of C++ objects or physical SRAM macros.
"""

import csv
import json
from math import ceil

import brain_storage as base
from brain_runs import selection
from list_trials import GRID, PLACES, POLICY, RESULT, SEEDS
from online_runs import write

FANOUT = base.constant(base.B, r"MaxFanout\s*=\s*(\d+)")
WITNESS = base.constant(base.C, r"e\.local\s*=.*?&\s*(\d+)\s*;").bit_length()
DISTANCE = base.constant(
    base.ROOT / "analysis/distance_core.hh", r"\(bins-1\)\*stride\+width>(\d+)"
)
assert FANOUT == 1 + base.constant(base.PATH, r"Relation,\s*(\d+)>\s*extra")
assert FANOUT == base.constant(base.PATH, r"Relation,\s*(\d+)>\s*next")
assert FANOUT == 1 + base.constant(base.ENGINE, r"Branch,\s*(\d+)>\s*entries")


def original(config, packing):
    """Retain the same A hardware on a bypass. Verify the historical bit boundary."""
    wide = packing == "wide"
    rows, timing = base.ledger(config, wide, SEEDS[0])
    for seed in SEEDS[1:]:
        assert base.ledger(config, wide, seed) == (rows, timing)
    with (base.OUT / "storage.csv").open() as f:
        prior = {
            r["component"]: int(r["bits"])
            for r in csv.DictReader(f)
            if int(r["depth"]) == config["depth"] and r["packing"] == packing
        }
    assert prior == {r["component"]: r["bits"] for r in rows}
    return rows


def extension(rows, slots, width, placement):
    """Additional physical fields. Zero counts denote resources a build can omit."""
    entry = {r["component"]: r["entry_bits"] for r in rows}
    stages = next(r["entries"] for r in rows if r["component"] == "job_links") // base.JOBS
    link = entry["job_links"]
    extra = []

    def add(group, name, n, bits, control=0):
        extra.append(
            {
                "group": group,
                "component": name,
                "entries": n,
                "entry_bits": bits,
                "control_bits": control,
                "bits": n * bits + control,
            }
        )

    # typed_b::Learner shares a producer tag across the way. Every sibling
    # retains its own root, operand, transform, support, margin, lag and time.
    # Width zero marks an empty record. Selection uses existing timestamps.
    add(
        "Attention B",
        "sibling_records",
        base.LINKS * (slots - 1),
        entry["published_links"] - base.PC,
    )

    # Cache identity covers all authorized first edges. Work contains that
    # key plus the continuation of each authorized edge, held until dispatch.
    # Stride, lead, producer and payload width agree within one list. Keep
    # the same descriptor layout as the first edge, including its width.
    route = "Indicator"
    add(route, "cache_siblings", base.ROWS * (width - 1), link)
    add(route, "decision_siblings", base.Q * (width - 1) * stages, link)
    add(route, "decision_local_enable", base.Q, 1)
    add(route, "witness_history", base.ROWS, WITNESS)
    # The local mask uses delayed writes already in C. Consumer need reads
    # the existing gap mask. No per-lane MLP or threshold array is added.
    # Retain the local mask even on bypass. A range of zero disables learning.
    add(route, "witness_control", 0, 0, WITNESS.bit_length() + DISTANCE.bit_length())
    # Counts encoded as fanout-1 and width-1, plus a need-order bit.
    add(route, "list_control", 0, 0, 2 * (FANOUT - 1).bit_length() + 1)

    engine = "Issuer and traversal"
    # The list occupies one existing job per branch while the root waits.
    # The job VA field can hold its transformed result during reduction.
    # A next-index including null chains those jobs. Existing active_jobs
    # accounts for occupancy. No extra full job array or free list is charged.
    add(engine, "sibling_next", base.JOBS if width > 1 else 0, base.JOBS.bit_length())
    # Both ports pull from the same ready FIFO and meter. Retain one terminal
    # bit per packet and the destination selector even for single-port arms.
    add(engine, "packet_terminal", base.Q, 1, (len(PLACES) - 1).bit_length())
    # The third level uses its own finite tag/source/fill map. The passive
    # sink has no predictor, issue FIFO or private MSHRs. Native cache ports,
    # requestor IDs, statistics and unbounded observation maps are excluded.
    add(
        "Feedback and ownership",
        "llc_sources",
        base.FAST if placement != "L2" else 0,
        entry["cache_sources"],
    )
    return extra


def configurations():
    yield from GRID.items()
    if POLICY.exists():
        policy = json.loads(POLICY.read_text())
        slots, width, witness, order = policy["config"]
        yield "selected", (slots, width, witness, order)
        yield "toggle_a", (slots, width, policy["alternate_witness"], order)
        yield "one_line", (slots, 1, witness, order)


def bit_sum(rows):
    return sum(r["bits"] for r in rows)


def main():
    config = selection()["settings"]
    totals, detail = [], []
    for packing in ("packed", "wide"):
        historical = original(config, packing)
        baseline = bit_sum(historical)
        shared = baseline + bit_sum(extension(historical, FANOUT, FANOUT, "LEAF"))
        for arm, (slots, width, witness, order) in configurations():
            assert 1 <= width <= slots <= FANOUT and -1 <= witness <= WITNESS
            for placement in PLACES:
                key = {
                    "arm": arm,
                    "placement": placement,
                    "packing": packing,
                    "slots": slots,
                    "width": width,
                    "witness": witness,
                    "need_first": order,
                }
                new = extension(historical, slots, width, placement)
                added = bit_sum(new)
                total = baseline + added
                assert total <= shared
                # Round once for each build. The byte difference can differ
                # from rounding the added fields in isolation.
                totals.append(
                    {
                        **key,
                        "baseline_bits": baseline,
                        "extra_bits": added,
                        "total_bits": total,
                        "baseline_bytes": ceil(baseline / 8),
                        "extra_bytes": ceil(total / 8) - ceil(baseline / 8),
                        "total_bytes": ceil(total / 8),
                        "total_kib": ceil(total / 8) / 1024,
                        "full_build_bits": shared,
                        "full_build_bytes": ceil(shared / 8),
                    }
                )
                for part, components in (("baseline", historical), ("extra", new)):
                    detail.extend({**key, "part": part, **r} for r in components)
    RESULT.mkdir(parents=True, exist_ok=True)
    write(RESULT / "storage.csv", totals)
    write(RESULT / "storage_detail.csv", detail)


if __name__ == "__main__":
    main()
