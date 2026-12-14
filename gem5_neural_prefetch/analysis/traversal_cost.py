#!/usr/bin/env python3
"""Illustrative packed-field budget for the M9 implementation, not RTL area."""
import argparse
import csv
import io
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "measurement/traversal/hardware.csv"

# Keep full byte addresses on the virtual side. The study board has 2 GiB
# starting at PA 0. Trace-only id and dynamic sequence are omitted.
def entries():
    yield "history", 64, dict(pc=64, value=64, width=2, valid=1)
    yield "contexts", 16, dict(pc=64, va=64, stamp=32, cursor=6, validate=4, valid=1)
    yield "relations", 16, dict(pcs=128, base=64, width=2, form=3, serial=32,
                                 lag=6, confidence=7, use=3, sketch=16, delta=8, flags=2)
    yield "detector_control", 1, dict(clock=32, serial=32)
    yield "root_streams", 32, dict(pc=64, va=64, ppn=19, delta=64, bytes=4, flags=2)
    yield "scheduled_jobs", 96, dict(valid=1, op=4, pc=64, va=64, pa=31, value=64,
                                     relation_id=32, expires=64, due=64, bytes=4,
                                     hop=2, source=3, lanes=5)
    yield "ready_queue", 32, dict(valid=1, line=25, relation_id=32, expires=64, ready=64,
                                 hop=2, source=3)
    yield "feedback", 128, dict(physical_line_tag=18, relation_id=32, filled=1)
    yield "control", 1, dict(port_timestamps=8*64, epoch=64, budget=5, used=5, arbiter=1,
                             starts=4, distance=8, depth=2, width=5, lifetime=11,
                             fifo_indices=10, fifo_size=6, active_jobs=7)


def build():
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["component", "entries", "bits_per_entry", "bits", "packed_bytes", "fields"])
    total = 0
    for name, n, fields in entries():
        width = sum(fields.values())
        size = n * width
        total += size
        writer.writerow([name, n, width, size, size / 8,
                         " ".join(f"{k}={v}" for k, v in fields.items())])
        if name == "detector_control":
            assert total == 15520
    writer.writerow(["total", "", "", total, total / 8, ""])
    return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    body = build()
    if args.check:
        if not PATH.exists() or PATH.read_text() != body:
            raise SystemExit(f"stale estimate in {PATH}")
    else:
        PATH.parent.mkdir(exist_ok=True, parents=True)
        PATH.write_text(body)
    print(body, end="")
