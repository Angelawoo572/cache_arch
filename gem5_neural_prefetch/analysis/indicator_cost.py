"""Logical bits for a one-query-per-cycle design. This is not synthesis."""

import json
import math

from indicator_data import M11, OUT, RAW, STUDY, read, save, windows

# One full tag. Valid is implied by nonzero sample count.
ENTRY = 64 + 58 + 32 * 2 + 5 + 8 + 4 + 16 * 4 + 12 * 5
# A scheduled update carries its commit cycle and ready cycle.
UPDATE = 64 + 58 + 32 * 2 + 12 + 4 + 1


def config_entries():
    sizes = set()
    for r in windows():
        assert int(r["finish_tick"]) // int(r["period"]) < 2**32
        lines = (STUDY / "raw/m10" / r["window"] / "m5out/config.ini").read_text().splitlines()
        sizes.update(int(x.split("=")[1]) for x in lines if x.startswith("LQEntries="))
    assert len(sizes) == 1
    return sizes.pop()


def budget(row, slots, fifo, lq, base):
    # Uniform-width nodes with two next-state indices. Threshold and data are uint16.
    nodes = int(float(row["nodes"]))
    depth = int(row["depth"])
    ptr = max(1, (nodes - 1).bit_length())
    branch = 1 + ptr * 2 + 5 + 16
    leaf = 1 + 8 + (2 if row["model"] == "joint" else 0)
    used = int(float(row["used_features"]))
    lean = row["model"] in ("lean", "lean_credit")
    return {
        "inherited": base,
        "history": slots * (ENTRY - (58 + 8 + 4 + 36 if lean else 0)),
        "feedback_fifo": fifo * (UPDATE - (58 if lean else 0))
        + 2 * (fifo - 1).bit_length()
        + fifo.bit_length(),
        "clocks_and_pressure": 32 * 2 + (0 if lean else 4 * 8),
        "load_tracking": lq * (32 + 12 + 4 + 1),
        "tree": nodes * max(branch, leaf),
        # One feature vector and node identity at each comparison stage.
        "compare_pipeline": depth * (16 * used + ptr + 1),
        # Reserve an entire triggering line through lookup and gate decision.
        # Upper envelope for a line or {PC, VA, value, relation bitmap}.
        "held_events": (2 + depth) * (512 + 64 + 16 + 2 + 1),
    }


def main():
    base = int(
        next(
            r
            for r in read(M11 / "hardware.csv")
            if r["profile"] == "compact_4" and r["component"] == "total"
        )["bits"]
    )
    cfg = json.loads((OUT / "design.json").read_text())
    states = {p[0]: p for p in cfg["state"]}
    tags = int(
        next(
            r
            for r in read(M11 / "hardware.csv")
            if r["profile"] == "compact_4" and r["component"] == "Producer tags"
        )["entries"]
    )
    rule_bits = tags * (64 + 64 + 1)
    lq = config_entries()
    models = []
    for r in read(OUT / "probes.csv") + read(OUT / "compact_probes.csv"):
        if r["split"] != "later" or (r["model"] == "joint" and r["objective"] != "gap"):
            continue
        _, slots, shift, delay, fifo = states[r["slots"]]
        costs = budget(r, slots, fifo, lq, base)
        total = sum(costs.values())
        models.append(
            dict(
                model=r["model"],
                slots=slots,
                shift=shift,
                delay=delay,
                fifo=fifo,
                depth=r["depth"],
                nodes=int(float(r["nodes"])),
                used=int(float(r["used_features"])),
                **costs,
                incremental_bytes=math.ceil((total - base) / 8),
                total_bytes=math.ceil(total / 8),
                with_fixed_step_bytes=math.ceil((total + rule_bits) / 8),
            )
        )
    save("hardware.csv", models)
    # Portable images for rechecking split directions without fitting again.
    images = {}
    for gate in ("lean_credit", "credit", "gap", "joint", "portable"):
        lines = (RAW / "trees" / (gate + ".txt")).read_text().splitlines()
        count, outputs = map(int, lines[0].split())
        nodes = [list(map(int, x.split())) for x in lines[1:]]
        assert len(nodes) == count and all(len(n) == outputs + 4 for n in nodes)
        images[gate] = nodes
    (OUT / "gates.json").write_text(
        "{\n"
        + ",\n".join(
            '  "' + name + '": [\n' + ",\n".join("    " + json.dumps(n) for n in nodes) + "\n  ]"
            for name, nodes in images.items()
        )
        + "\n}\n"
    )


if __name__ == "__main__":
    main()
