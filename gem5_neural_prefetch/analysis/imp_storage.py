"""Incremental packed capacity for Fast plus the shared-issuer IMP adaptation."""

import csv
from math import ceil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "measurement/brain"


def storage():
    with (ROOT / "lists/storage_detail.csv").open() as f:
        issuer = [
            r for r in csv.DictReader(f)
            if (r["arm"], r["placement"], r["packing"]) == ("pair", "L2", "packed")
            and r["group"] == "Issuer and traversal"
        ]
    assert {r["component"] for r in issuer} == {
        "jobs", "job_links", "packets", "ports_and_meter", "sibling_next", "packet_terminal"
    }
    for r in issuer:
        yield r["component"], int(r["entries"]), int(r["entry_bits"]), int(r["control_bits"])
    # Full PC, previous VA, previous delta, stride, consumer PC, base, index.
    # The root PC or the previous consumer supplies the producer tag.
    role_owner_width_scale = 2 + 4 + 2 + 2
    enabled_hits_matched = 1 + 3 + 1
    retry = 2 * (3 + 8)
    yield "prefetch_table", 16, 7 * 64 + role_owner_width_scale + enabled_hits_matched + retry + 4, 0
    yield "pattern_detector", 4, (2 + 4 * 4) * 64 + 5 + 1 + 1 + 2 + 3 + 2, 0
    # Rebased sequence tag (low bits index the array), valid and L1 miss.
    yield "demand_tags", 256, (32 - 8) + 2, 0
    # Ready time, PC, virtual address, returned value, width, L1 miss.
    yield "delayed_updates", 8, 32 + 64 + 47 + 64 + 4 + 1, 3 + 3 + 4


def main():
    path = ROOT / "imp/storage.csv"
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["component", "entries", "entry_bits", "control_bits", "bits"])
        bits = 0
        for name, n, width, extra in storage():
            size = n * width + extra
            writer.writerow([name, n, width, extra, size])
            bits += size
    print("Packed capacity above Fast", bits, "bits", ceil(bits / 8), "bytes")


if __name__ == "__main__":
    main()
