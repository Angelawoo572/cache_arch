"""Account separately for commit updates and trigger queries in the two-score study."""

import argparse
import csv
import json
from pathlib import Path

from neural_cost import (
    BASE,
    ENTRY,
    GROUP,
    PROFILES,
    REPORT,
    RULE,
    STEP,
    TRACKING,
    TRIGGER,
    UPDATE,
    ceil_div,
    read,
    shapes,
)

CONFIG = json.loads((REPORT / "design.json").read_text())
STATES = {**PROFILES, **{p[0]: p for p in CONFIG["updates"]}}
LANES = CONFIG["mac_lanes"]
ENGINE = BASE + RULE + 6


def temporal_cost(layers, channels, span, slots, weight_bits):
    """One new activation per layer. Delay rings hold previous activations per PC."""
    depth = len(layers)
    latency = depth + 1
    cursor = (span // 2 - 1).bit_length()
    row = STEP + cursor + 8 * channels * (span - 1)
    macs = sum(p.fan * p.outputs for p in layers)

    # The token identifies a slot, ring position, replacement and valid update.
    # Keep speculative scalar writes private until the final temporal stage.
    token = (slots - 1).bit_length() + cursor + 2
    staging = latency * (ENTRY + token) + depth * channels * 8
    staging += STEP + channels * 32
    pad = depth * channels * 8

    # Two taps. Each reads one 32-row flag ROM and two 13-row time ROMs.
    product = 127 * ((1 << (weight_bits - 1)) - 1)
    flags = 1 + (5 * product).bit_length()
    time = 1 + product.bit_length()
    lut = 2 * channels * (32 * flags + 2 * 13 * time)
    read_width = 2 * channels * (flags + 2 * time)
    replaced = 2 * 7 * channels
    # First stage now latches ROM sums plus the two signed line-step products.
    staging_lut = staging - channels * 32 + read_width + 2 * channels * time
    return {
        "temporal_row_bits": row,
        "pad_bits": pad,
        "forwarding_bits": latency * ENTRY,
        "update_staging_bits": staging,
        "update_staging_lut_bits": staging_lut,
        "update_macs": macs,
        "update_lut_macs": macs - replaced,
        "update_lut_bits": lut,
        "update_lut_ports": 6,
        "update_lut_read_bits": read_width,
        "replaced_weight_bits": replaced * weight_bits,
    }


def query_cost(dense, features, heads, tree, lanes):
    """One group consumes up to eight products. A small residual array can use four."""
    if tree:
        depth, ptr = tree
        scratch = (features * 16 + ptr + 1) * depth + features * 16 + heads * 8
        return depth + 2, 1, scratch
    if lanes is None:
        ticks = sum(p.groups for p in dense)
        ii = 1
        scratch = sum(p.scratch * p.groups for p in dense)
    else:
        group = min(GROUP, lanes)
        ticks = sum(ceil_div(p.fan, group) * ceil_div(p.dots, lanes // group) for p in dense)
        ii = ticks
        scratch = max(p.scratch for p in dense)
    return ticks + 2, ii, scratch + features * 8 + heads * 9


def cost(row, ordered=False):
    family = "tcn" if ordered else row["family"]
    arch = row["arch"]
    tag = row["tag"]
    _, slots, shift, delay, fifo = STATES[tag]
    temporal = family == "tcn"
    shuffle = family == "shuffled"
    tree = family == "tree"
    depth, span, channels, features, heads, bits = (
        int(row[k]) for k in ("depth", "history", "channels", "features", "heads", "bits")
    )
    if temporal or shuffle:
        if not (
            arch == "tcn"
            and int(row["kernel"]) == 2
            and span == 2**depth
            and int(row["seq_features"]) == 8
            and delay == depth + 1
        ):
            raise ValueError(f"Expected a two-tap TCN with matched publication delay: {row['id']}")
    elif family not in ("mlp", "tree") or arch != family or span:
        raise ValueError(f"Unknown scalar configuration: {row['id']}")
    if bits not in (4, 8):
        raise ValueError("Stream schedules require quantized weights.")

    points = [] if tree else list(shapes(row))
    query = points[depth:] if temporal else points
    weights = sum(p.fan * p.outputs for p in points)
    biases = sum(p.outputs for p in points)
    nodes = int(row["nodes"]) if tree else 0
    ptr = max(1, (nodes - 1).bit_length())
    if tree:
        model = nodes * (1 + max(2 * ptr + (features - 1).bit_length() + 16, heads * 8))
    else:
        model = weights * bits + biases * 32 + len(points) * 8 + 257 * 8
    if temporal or shuffle:
        filters = temporal_cost(points[:depth], channels, span, slots, bits)
    if temporal:
        update = filters
        features += channels
    else:
        # The shuffled diagnostic reuses the four outcome masks and the sample count.
        # The supplied permutation and its generation logic are outside this bound.
        update = {
            "temporal_row_bits": 16 * span if shuffle else 0,
            "pad_bits": 0,
            "forwarding_bits": 0,
            "update_staging_bits": 0,
            "update_staging_lut_bits": 0,
            "update_macs": 0,
            "update_lut_macs": 0,
            "update_lut_bits": 0,
            "update_lut_ports": 0,
            "update_lut_read_bits": 0,
            "replaced_weight_bits": 0,
        }
        if shuffle:
            features += span * int(row["seq_features"])

    feedback = fifo * UPDATE + (fifo - 1).bit_length() * 2 + fifo.bit_length()
    row_bits = ENTRY + update["temporal_row_bits"]
    state = slots * row_bits + feedback + 2 * 32 + 4 * 8 + TRACKING
    model += update["pad_bits"]
    model_lut = model
    if temporal or shuffle:
        model_lut += filters["update_lut_bits"] - filters["replaced_weight_bits"]
    static = state + model + update["update_staging_bits"]
    static_lut = state + model_lut + update["update_staging_lut_bits"]
    macs = sum(p.fan * p.dots for p in query)
    positions = span // 2 if shuffle else 0
    # For the shuffled diagnostic also count the exact Tap::operator() lookup
    # alternative. Keep the 2-cycle first layer and add its temporary latches.
    lut_macs = macs - positions * channels * 14
    read_ports = 6 * min(positions, LANES // GROUP // channels) if shuffle else 0
    if shuffle:
        static_lut += positions * (
            filters["update_staging_lut_bits"] - filters["update_staging_bits"]
        )
    result = {
        k: row[k]
        for k in (
            "id",
            "seed",
            "family",
            "arch",
            "tag",
            "history",
            "bits",
            "depth",
            "features",
            "seq_features",
            "hidden",
            "heads",
            "channels",
        )
    }
    result.update(
        slots=slots,
        shift=shift,
        fifo=fifo,
        nodes=nodes,
        weights=weights,
        biases=biases,
        parameters=weights + biases,
        model_bits=model,
        model_bytes=ceil_div(model, 8),
        model_lut_bits=model_lut,
        table_row_bits=row_bits,
        table_bits=row_bits * slots,
        feedback_fifo_bits=feedback,
        state_bits=state,
        state_bytes=ceil_div(state, 8),
        engine_bits=ENGINE,
        **update,
        update_lut_bytes=ceil_div(update["update_lut_bits"], 8),
        update_lanes=update["update_macs"],
        update_lut_lanes=update["update_lut_macs"],
        update_cycles=delay,
        update_ii=1,
        update_serial_ii_32=delay if temporal else 1,
        query_macs=macs,
        query_lut_macs=lut_macs,
        query_lut_bits=filters["update_lut_bits"] if shuffle else 0,
        query_lut_reads=6 * positions,
        query_lut_ports_32=read_ports,
        query_lut_ports_pipe=6 * positions,
        query_lanes_32=0 if tree else LANES,
        pipe_lanes=sum(GROUP * p.groups * p.dots for p in query),
        pipe_comparators=depth if tree else 0,
    )

    def schedule(name, lanes, fixed):
        if lanes == 0:
            for field in (
                "cycles",
                "ii",
                "scratch_bits",
                "held_events",
                "indicator_bits",
                "indicator_bytes",
                "bits",
                "bytes",
            ):
                result[f"{field}_{name}"] = ""
            return
        timing = (depth, ptr) if tree else None
        cycles, ii, scratch = query_cost(query, features, heads, timing, lanes)
        held = ceil_div(cycles + 2, ii)
        indicator = fixed + scratch + held * TRIGGER
        total = ENGINE + indicator
        result.update(
            {
                f"cycles_{name}": cycles,
                f"ii_{name}": ii,
                f"scratch_bits_{name}": scratch,
                f"held_events_{name}": held,
                f"indicator_bits_{name}": indicator,
                f"indicator_bytes_{name}": ceil_div(indicator, 8),
                f"bits_{name}": total,
                f"bytes_{name}": ceil_div(total, 8),
            }
        )

    schedule("32", LANES, static)
    schedule("pipe", None, static)
    # Same query datapath with a different first update layer.
    for name in ("32", "pipe"):
        diff = static_lut - static
        result[f"bits_{name}_lut"] = result[f"bits_{name}"] + diff
        result[f"bytes_{name}_lut"] = ceil_div(result[f"bits_{name}_lut"], 8)
        result[f"indicator_bits_{name}_lut"] = result[f"indicator_bits_{name}"] + diff
        result[f"indicator_bytes_{name}_lut"] = ceil_div(result[f"indicator_bits_{name}_lut"], 8)
    # An alternative caps the combined number of multipliers. Reserve the
    # update engine first. Whole spare groups then serve queries. No queuing.
    spare = max(0, LANES - result["update_lut_lanes"])
    result["split_query_lanes"] = spare if not tree else 0
    schedule("split", spare, static_lut)
    return result


def estimate(row):
    result = cost(row)
    matched = cost(row, ordered=True) if row["family"] == "shuffled" else result
    for key in (
        "cycles_32",
        "ii_32",
        "bits_32",
        "bytes_32",
        "cycles_pipe",
        "ii_pipe",
        "bytes_pipe",
        "update_macs",
        "query_macs",
    ):
        result["matched_" + key] = matched[key]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REPORT / "fitted.csv")
    parser.add_argument("--out", type=Path, default=REPORT / "stream_cost.csv")
    args = parser.parse_args()
    rows = [estimate(r) for r in read(args.source)]
    with args.out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
