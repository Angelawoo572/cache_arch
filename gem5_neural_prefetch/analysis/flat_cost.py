"""Price the same dual-head MLP with or without concatenated commit history."""

import argparse
import csv
from pathlib import Path

from neural_cost import REPORT, ceil_div, read
from neural_stream_cost import cost

OUT = REPORT / "flat"


def estimate(row):
    """Compute logical storage in bits and reuse the original MLP query schedule."""
    span = int(row["history"])
    seq = int(row["seq_features"])
    if row["arch"] == "flat":
        if not 1 <= span <= 16 or seq != 8:
            raise ValueError("Expected up to 16 published steps with eight fields each.")
    elif row["arch"] != "mlp" or span or seq:
        raise ValueError("Expected a scalar or flattened MLP.")

    # At the first layer a flattened sequence is just a wider feature vector.
    # Price the Q3.5 input registers, partial sums and dot products at that width.
    width = int(row["features"]) + span * seq
    dense = cost(
        {**row, "features": width, "arch": "mlp", "family": "mlp", "history": 0, "seq_features": 0}
    )
    # Four outcome masks and the valid length are already in the scalar entry.
    # Each publication shifts two log time codes and a line step into the row.
    extra = span * (4 + 4 + 8)
    history_bits = dense["slots"] * extra
    result = {
        key: row[key]
        for key in (
            "name",
            "seed",
            "id",
            "family",
            "arch",
            "tag",
            "features",
            "history",
            "seq_features",
            "hidden",
            "heads",
            "bits",
        )
    }
    for key in (
        "slots",
        "shift",
        "fifo",
        "weights",
        "biases",
        "parameters",
        "model_bits",
        "model_bytes",
        "feedback_fifo_bits",
        "engine_bits",
        "update_cycles",
        "update_ii",
        "update_macs",
        "query_macs",
        "query_lanes_32",
        "pipe_lanes",
    ):
        result[key] = dense[key]
    result.update(
        query_inputs=width,
        temporal_row_bits=extra,
        history_bits=history_bits,
        table_row_bits=dense["table_row_bits"] + extra,
        table_bits=dense["table_bits"] + history_bits,
        state_bits=dense["state_bits"] + history_bits,
        state_bytes=ceil_div(dense["state_bits"] + history_bits, 8),
    )
    for name in ("32", "pipe"):
        for field in ("cycles", "ii", "scratch_bits", "held_events"):
            result[f"{field}_{name}"] = dense[f"{field}_{name}"]
        for prefix in ("indicator_", ""):
            bits = dense[f"{prefix}bits_{name}"] + history_bits
            result[f"{prefix}bits_{name}"] = bits
            result[f"{prefix}bytes_{name}"] = ceil_div(bits, 8)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUT / "fitted.csv")
    parser.add_argument("--out", type=Path, default=OUT / "cost.csv")
    args = parser.parse_args()
    rows = [estimate(r) for r in read(args.source)]
    with args.out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
