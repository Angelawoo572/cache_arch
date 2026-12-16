"""Incremental state and commit-relative readiness for one scaled producer.

All costs start at pooled_root. Only a granted scaled edge uses this extension.
One score chooses a position for the shared read, independent of sibling count.
The fallback columns give the original root schedule before external stalls.
"""

import hashlib
from math import ceil

import brain_storage as hw
from route_cost import measured_heads
from route_field_fit import FEATURE
from route_field_model import HEADS, HIDDEN, KEY, QUERY, cost, parse
from route_trials import OUT, SEEDS, read, write

DEST = OUT / "positions"
BASE = "pooled_root"


def images():
    """Use the actual integer image and require a common schedule across seeds."""
    rows = read(DEST / "check.csv")
    expected = {(kind, s) for kind in HEADS for s in SEEDS} | {("fixed", 0)}
    assert len(rows) == len(expected) and {(r["kind"], int(r["seed"])) for r in rows} == expected
    assert len({(r["rows"], r["input_sha256"]) for r in rows}) == 1
    specs = {}
    grids = set()
    for r in rows:
        assert int(r["rows"]) > 0 and int(r["mismatches"]) == 0
        payload = (DEST / r["path"]).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == r["image_sha256"]
        header, body = payload.decode().split("\n", 1)
        tag, count, default, *values = header.split()
        n = int(count)
        assert tag == "positions1" and len(values) == n + 3
        leads = tuple(map(int, values[:n]))
        assert min(leads) > 0 and max(leads) <= 255 and int(default) in leads
        grids.add((int(default), leads))
        kind = r["kind"]
        if kind == "fixed":
            version, value = body.split()
            assert version == "fixed1" and int(value) in leads
            spec = {"fixed_lead": int(value), "macs": 0, "ii": 0, "latency": 0}
        else:
            model = parse(body)
            assert model.kind == kind
            spec = cost(model, k=n)
        for k, v in zip(("macs", "ii", "latency"), values[n:], strict=True):
            assert int(v) == int(r[k]) == spec[k]
        specs.setdefault(kind, spec)
        assert specs[kind] == spec
    ((default, leads),) = grids
    return default, len(leads), specs


def ledger(base, design, n, spec):
    kind, mode = design["kind"], design["mode"]
    active = kind != "fixed"
    heads = HEADS.get(kind, 0)
    clock = 32 if base["packing"] == "packed" else 64
    old = int(base["bits"])
    # The existing typed B image already contains the default lead. A fixed
    # override leaves that default intact for root scoring and queue fallback.
    # Only four columns of base[] are constants. Rebuild columns 3..6 on use.
    bits = {
        "mode_bits": 2,
        "fixed_bits": 8 * int(not active),
        "lead_bits": 8 * n * active,
        "static_key_bits": 8 * 4 * n * active,
        "edge_queue_bits": 8 * (QUERY + 1) * hw.Q * active,
        "cache_bits": (8 + clock) * hw.ROWS if mode == "reuse" else 0,
    }
    # The MLP stores four 32-bit biases. Other trainable entries are bytes.
    # One head skips the monotone softmax but still carries its three shifts.
    bias = HIDDEN if kind == "mlp" else 0
    model = {
        "weight_bits": (spec.get("parameters", 0) - bias) * 8,
        "bias_bits": 32 * bias,
        "shift_bits": 8 * (3 * heads + (kind == "mlp")),
        "lut_bits": 8 * spec.get("lut_bytes", 0),
    }
    assert sum(model.values()) == 8 * spec.get("model_bytes", 0)
    # A dedicated input buffer and one working set. The projected offset in
    # the first feature stage can occupy the slot for its eight-byte key.
    # The queue already owns the trigger VA and stride. No new cache tags.
    inputs = (QUERY + n * KEY) * active
    buffers = {
        "query_bits": 8 * QUERY * active,
        "key_bits": 8 * n * KEY * active,
        "scratch_bits": 8 * (spec.get("working_bytes", 0) - inputs),
    }
    assert sum(buffers.values()) == 8 * spec.get("working_bytes", 0)
    extra = sum(bits.values()) + sum(model.values()) + sum(buffers.values())
    total = old + extra
    return {
        **design,
        "packing": base["packing"],
        "candidates": n if active else 1,
        "fixed_lead": spec.get("fixed_lead", ""),
        "macs": spec["macs"],
        "ii": spec["ii"],
        "latency": spec["latency"],
        "feature_cycles": FEATURE * active,
        "extra_cycles": (FEATURE + spec["latency"]) * active,
        "mix_macs": spec.get("mix_macs", 0),
        "lut_reads": spec.get("lut_reads", 0),
        "parameters": spec.get("parameters", 0),
        "model_bytes": sum(model.values()) // 8,
        "working_bytes": sum(buffers.values()) // 8,
        "base_bits": old,
        **bits,
        **model,
        **buffers,
        "added_bits": extra,
        "added_bytes": ceil(total / 8) - ceil(old / 8),
        "bits": total,
        "bytes": ceil(total / 8),
        "kib": ceil(total / 8) / 1024,
    }


def schedule(base, design, spec, local_ii):
    """A fresh local gate reserves before B. Feature latency does not occupy MAC lanes."""
    local = int(base["local_eligible"])
    grant = int(base["root_grant"])
    reusable = design["mode"] == "reuse" and int(base["reused"])
    # Even with a reusable root grant the chosen lead may not yet be visible.
    # A hit requires a matching grant and a lead ready before the trigger.
    cases = ["fixed"] if design["kind"] == "fixed" else ["fresh"]
    if reusable:
        # A pending lead blocks recomputation. Send the default immediately.
        cases.extend(["hit", "pending"])
    for case in cases:
        compute = case == "fresh"
        start = grant + local * local_ii
        delay = start - grant + FEATURE + spec["latency"] if compute else 0
        cnn_wait = max(0, start + spec["ii"] - int(base["local_grant"])) if local and compute else 0
        row = {
            **base,
            **design,
            "lead_state": case,
            "lead_hit": int(case == "hit"),
            "position_start": start if compute else "",
            "position_ready": grant + delay,
            "position_macs": spec["macs"] if compute else 0,
            "position_ii": spec["ii"] if compute else 0,
            "root_delay": delay,
            "cnn_wait": cnn_wait,
            "fallback_root_ready": base["root_ready"] if compute or case == "pending" else "",
        }
        for field in ("root_ready", "resident_field", "children_ready"):
            row[field] = int(base[field]) + delay
        if local:
            row["local_ready"] = int(base["local_ready"]) + cnn_wait
        row["total_macs"] = sum(
            int(row[k])
            for k in ("root_macs", "local_gate_macs", "address_macs", "child_macs", "position_macs")
        )
        yield row


def adaptive():
    from route_adaptive import choices

    default, _, _ = images()
    local_ii = measured_heads()["local"]["ii"]
    budget = [r for r in read(OUT / "storage.csv") if r["arm"] == BASE]
    events = [r for r in read(OUT / "timing.csv") if r["arm"] == BASE and int(r["consumers"])]
    rows = read(OUT / "blocks/check.csv")
    assert sorted(int(r["seed"]) for r in rows) == sorted(SEEDS)
    specs = []
    for row in rows:
        path = OUT / "blocks" / (row["seed"] + ".txt")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["image_sha256"]
        header, body = path.read_text().split("\n", 1)
        n = int(header.split()[1])
        spec = cost(parse(body), k=n)
        assert all(int(row[k]) == spec[k] for k in ("macs", "ii", "latency"))
        specs.append(spec)
    assert all(s == spec for s in specs)
    costs, timing = [], []
    for arm, p in choices("adaptive_early").items():
        if p["kind"] == "base":
            continue
        design = {
            "arm": arm,
            **p,
            "mode": "reuse" if p["reuse"] else "fresh",
            "default_lead": default,
        }
        for base in budget:
            line = ledger(base, design, n, spec)
            bits = p["on_return"] * (
                hw.ROB + hw.Q + 1 + (32 if base["packing"] == "packed" else 64)
            )
            line["return_bits"] = bits
            line["bits"] += bits
            line["added_bits"] += bits
            line["bytes"] = ceil(line["bits"] / 8)
            line["added_bytes"] = line["bytes"] - ceil(line["base_bits"] / 8)
            line["kib"] = line["bytes"] / 1024
            costs.append(line)
        for event in events:
            timing.extend(schedule(event, design, spec, local_ii))
    write(OUT / "blocks/cost.csv", costs)
    write(OUT / "blocks/timing.csv", timing)


def main():
    default, n, specs = images()
    local_ii = measured_heads()["local"]["ii"]
    budget = [r for r in read(OUT / "storage.csv") if r["arm"] == BASE]
    assert {r["packing"] for r in budget} == {"packed", "wide"}
    events = [r for r in read(OUT / "timing.csv") if r["arm"] == BASE and int(r["consumers"])]
    assert events and all(not int(r["child_macs"]) for r in events)
    costs, timing = [], []
    for kind in ("fixed", *HEADS):
        for mode in ["fixed"] if kind == "fixed" else ["fresh", "reuse"]:
            arm = "pos_fixed" if kind == "fixed" else f"pos_{kind}_{mode}"
            design = {"arm": arm, "kind": kind, "mode": mode, "default_lead": default}
            costs.extend(ledger(b, design, n, specs[kind]) for b in budget)
            for event in events:
                timing.extend(schedule(event, design, specs[kind], local_ii))
    write(DEST / "cost.csv", costs)
    write(DEST / "timing.csv", timing)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptive", action="store_true")
    if parser.parse_args().adaptive:
        adaptive()
    else:
        main()
