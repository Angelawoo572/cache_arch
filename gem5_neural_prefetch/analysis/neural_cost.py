"""Count logical storage and issue schedules for the fitted neural and tree gates."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

from indicator_cost import ENTRY, UPDATE
from indicator_data import M11, OUT, STUDY, read
from neural_model import Spec, layers

REPORT = STUDY / "measurement/neural"
PROFILES = {str(p[0]): p for p in json.loads((OUT / "design.json").read_text())["state"]}
ENGINE = {r["component"]: r for r in read(M11 / "hardware.csv") if r["profile"] == "compact_4"}
BASE = int(ENGINE["total"]["bits"])
RULE = int(ENGINE["Producer tags"]["entries"]) * (64 + 64 + 1)
TRACKING = int(read(OUT / "hardware.csv")[0]["load_tracking"])
TRIGGER = 512 + 64 + 16 + 2 + 1
STEP = 5 + 4 + 4 + 8
LANES = (32, 64, 128, 256)
GROUP = 8


def ceil_div(n, d):
    return (n + d - 1) // d


@dataclass(frozen=True)
class Layer:
    fan: int
    outputs: int
    positions: int
    side: int

    @property
    def dots(self):
        return self.positions * self.outputs

    @property
    def groups(self):
        return ceil_div(self.fan, GROUP)

    @property
    def scratch(self):
        # Keep inputs, the static bypass for temporal layers, and partial sums.
        return (self.fan * self.positions + self.side) * 8 + self.dots * 32

    def ticks(self, lanes):
        return self.groups * ceil_div(self.dots, lanes // GROUP)


def shapes(r):
    spec = Spec(
        arch=r["arch"],
        hidden=int(r["hidden"]),
        history=int(r["history"]),
        depth=int(r["depth"]),
        kernel=int(r["kernel"]),
        channels=int(r["channels"]),
    )
    features = int(r["features"])
    for i, (fan, outputs) in enumerate(
        layers(spec, features, int(r["seq_features"]), int(r["heads"]))
    ):
        temporal = spec.arch == "tcn" and i < spec.depth
        positions = spec.history // spec.kernel ** (i + 1) if temporal else 1
        yield Layer(fan, outputs, positions, features if temporal else 0)


def estimate(r):
    """Estimate a single fitted configuration. All sizes are unrounded bits until export."""
    tag = r["tag"]
    _, slots, shift, delay, fifo = PROFILES[tag]
    span, bits, depth, heads = (int(r[k]) for k in ("history", "bits", "depth", "heads"))
    features = int(r["features"]) + span * int(r["seq_features"])
    order = slots * span * STEP
    table = slots * ENTRY + order
    updates = fifo * UPDATE + (fifo - 1).bit_length() * 2 + fifo.bit_length()
    state = table + updates + 32 * 2 + 8 * 4 + TRACKING
    tree = r["arch"] == "tree"
    points = [] if tree else list(shapes(r))
    weights = sum(p.fan * p.outputs for p in points)
    biases = sum(p.outputs for p in points)
    macs = sum(p.fan * p.dots for p in points)
    nodes = int(r["nodes"]) if tree else 0
    prefix = {k: r[k] for k in ("id", "arch", "inputs", "tag", "history", "bits")}
    if tree:
        ptr = max(1, (nodes - 1).bit_length())
        word = 1 + max(2 * ptr + (features - 1).bit_length() + 16, heads * 8)
        model = nodes * word
        read_bits = (depth + 1) * word
        mode = "tree"
    else:
        # One signed shift per layer and one shared multiport sigmoid table.
        model = weights * bits + biases * 32
        read_bits = macs * bits + sum(p.dots for p in points) * 32
        if bits != 32:
            model += 8 * len(points) + 257 * 8
            read_bits += 8 * (len(points) + heads)
        mode = "float_reference" if bits == 32 else "integer"
    static = BASE + RULE + 6 + state + model
    result = dict(
        **prefix,
        mode=mode,
        slots=slots,
        shift=shift,
        update_delay=delay,
        fifo=fifo,
        weights=weights,
        biases=biases,
        parameters=weights + biases,
        nodes=nodes,
        macs=macs,
        max_fan=max((p.fan for p in points), default=0),
        tag_read_bits=ENTRY + span * STEP,
        full_history_bits=table,
        ordered_bits=order,
        feedback_fifo_bits=updates,
        state_bytes=ceil_div(state, 8),
        model_bytes=ceil_div(model, 8),
        coeff_read_bits=read_bits,
        engine_bits=BASE + RULE + 6,
        static_bytes=ceil_div(static, 8),
        pipe_lanes=""
        if mode == "float_reference"
        else sum(p.groups * p.dots * GROUP for p in points),
        pipe_comparators=depth if tree else 0,
    )
    for size in (*LANES, "pipe"):
        if mode == "float_reference":
            for key in ("cycles", "ii", "scratch_bits", "held_events", "bytes"):
                result[f"{key}_{size}"] = ""
            continue
        if tree:
            # A node read per stage, then a leaf score. Tree needs no MAC lanes.
            compute = depth
            ii = 1
            scratch = (features * 16 + ptr + 1) * depth + features * 16 + 8 * heads
        else:
            if size == "pipe":
                compute = sum(p.groups for p in points)
                ii = 1
                scratch = sum(p.scratch * p.groups for p in points)
            else:
                compute = sum(p.ticks(size) for p in points)
                ii = compute
                scratch = max(p.scratch for p in points)
            scratch += features * 8 + heads * 9
        cycles = compute + 2
        held = ceil_div(2 + cycles, ii)
        result.update(
            {
                f"cycles_{size}": cycles,
                f"ii_{size}": ii,
                f"scratch_bits_{size}": scratch,
                f"held_events_{size}": held,
                f"bytes_{size}": ceil_div(static + held * TRIGGER + scratch, 8),
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REPORT / "search.csv")
    parser.add_argument("--out", type=Path, default=REPORT / "hardware.csv")
    args = parser.parse_args()

    models = {}
    for row in read(args.source):
        costs = estimate(row)
        if models.setdefault(row["id"], costs) != costs:
            raise ValueError(f"Conflicting hardware for {row['id']}")
    with args.out.open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(next(iter(models.values()))), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(models.values())


if __name__ == "__main__":
    main()
