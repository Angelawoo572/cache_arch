"""Packed state estimates, independent of the host-side event graph."""

import csv
import math

from warning_extract import write_rows
from trigger_replay import REPORT, read


def budget(profile, params, m9):
    def entries(key):
        return int(params[key])

    compact = profile.startswith("compact")
    queue, pages, outputs = map(entries, ("queue", "pages", "outputs"))
    flights = math.ceil((2 + entries("decision") + 10 + outputs) / entries("interval"))
    components = [
        (
            "M9 detector",
            1,
            sum(
                int(m9[k]["bits"]) for k in ("history", "contexts", "relations", "detector_control")
            ),
            "ring, contexts, relations, control",
        ),
        (
            "Observation pipeline",
            65 + 4,
            64 + 64 + 64 + 2 + 1,
            "PC, VA, value, width, valid. 65 waiting and 4 in flight",
        ),
        (
            "Producer tags" if compact else "Producer stream state",
            32,
            64 + 19 + 2 + 1 if compact else int(m9["root_streams"]["bits_per_entry"]) + 64,
            "PC, PPN, width, valid" if compact else "M9 stream state and latest 64-bit value",
        ),
        ("Recent pages", pages, 52 + 1, "virtual page, valid"),
        ("Page pointer", 1, math.ceil(math.log2(max(1, pages))), "circular insertion position"),
        (
            "Pending outputs",
            queue,
            int(m9["scheduled_jobs"]["bits_per_entry"]),
            "one M9 task per output through handoff",
        ),
        (
            "Fill snapshots",
            flights,
            512 + 25 + 1,
            "line, physical tag, valid, one copy per outstanding field query",
        ),
        (
            "Control allowance",
            1,
            int(m9["control"]["bits"]),
            "M9 control proxy for rates and queues",
        ),
    ]
    for name, n, width, desc in components:
        yield {
            "profile": profile,
            "component": name,
            "entries": n,
            "bits_each": width,
            "bits": n * width,
            "packed_bytes": n * width / 8,
            "assumption": desc,
        }


def main():
    with (REPORT.parent / "traversal/hardware.csv").open() as f:
        m9 = {r["component"]: r for r in csv.DictReader(f)}
    rows = []
    for params in read("options"):
        name = params["name"]
        if name == "cap_all_AB" or name.startswith("compact_") and name.split("_")[1].isdigit():
            detail = list(budget(name, params, m9))
            total = sum(r["bits"] for r in detail)
            rows.extend(detail)
            rows.append(
                {
                    "profile": name,
                    "component": "total",
                    "entries": "",
                    "bits_each": "",
                    "bits": total,
                    "packed_bytes": math.ceil(total / 8),
                    "assumption": "No weights, neural activations, SRAM rounding, or ports",
                }
            )
    write_rows(REPORT / "hardware.csv", rows)


if __name__ == "__main__":
    main()
