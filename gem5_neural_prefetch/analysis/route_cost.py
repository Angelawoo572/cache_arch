"""Logical bits above Fast and ready cycles for one isolated commit.

A timing row assumes all eligible paths pass, the root is resident, translation
hits and no external traffic is present. MAC reservations made by the same query
still serialize. Ready times precede the shared launch port and packet budget.
"""

import json
from math import ceil

import brain_storage as hw
from route_trials import CONFIG, LISTS, OUT, PAIR, SEEDS, choices, read, write


def ledger(name, p, baseline, heads, wide):
    bits = {"initial": baseline}
    if p.get("temporal"):
        # Keep the legacy CNN in the ledger. The experiment loads the new
        # spatial filter, extra temporal rows, model image and division state.
        bits["address_model"] = p["a_bytes"] * 8
    size = PAIR["config"][1]
    # Keep the old A weights, histories and queues even in bypass mode. A
    # mixed-feedback gate still needs the B mask to publish its use history.
    if p.get("separate") or p.get("local") or p.get("child"):
        # In mixed mode the first credit register holds the latest time.
        bits["split_sources"] = hw.ROB * (2 + 32 * int(p.get("separate", False)))
    if p.get("a") in {"position", "service"}:
        bits["ramp"] = 16 + 32  # two byte weights and a slope accumulator
    if p.get("local") or p.get("child"):
        bits["recent_b"] = hw.ROWS * 8 + hw.WRITES
    if p.get("local"):
        bits["local_model"] = p.get("gate_bytes", heads["local"]["model_bytes"]) * 8
        bits["local_queue"] = hw.Q * (16 * 8 + 1)
    if p.get("child"):
        bits["edge_queue"] = hw.Q * size * 16 * 8
        # Each sibling holds a first-hop mask and ready time in its own job.
        # Continuations inherit the decision. No second mask is applied there.
        bits["edge_masks"] = (65 if wide else 33) * hw.JOBS
        if p.get("mask") == 1:
            bits["rule"] = 8
        else:
            bits["child_model"] = heads["child"]["model_bytes"] * 8
    if p.get("pool"):
        bits["pool"] = 6  # temporary max of the normalized need count
    # Split, suppress, pool, two child mode bits, local head, A2 and two observation policy bits.
    # The baseline is a fixed design. The new heads include their own cutoffs.
    bits["switches"] = 9 if len(bits) > 1 or p.get("suppress") else 0
    total = sum(bits.values())
    return dict(
        arm=name,
        packing="wide" if wide else "packed",
        **bits,
        bits=total,
        bytes=ceil(total / 8),
        added_bytes=ceil(total / 8) - ceil(baseline / 8),
        kib=ceil(total / 8) / 1024,
    )


def measured_heads():
    conf = json.loads((OUT / "architecture.json").read_text())
    sweep = read(OUT / "sweep.csv")
    heads = {}
    for head, desc in conf.items():
        runs = [r for r in sweep if all(r[k] == str(v) for k, v in desc.items())]
        assert sorted(int(r["seed"]) for r in runs) == sorted(SEEDS)
        for row in runs:
            image = OUT / "models" / f"{head}_{row['seed']}.txt"
            version, n, h, shift, ii, latency, cut = image.read_text().splitlines()[0].split()
            assert version == "route1" and int(shift) > 0 and cut == row["middle_cut"]
            assert h == row["hidden"] and ii == row["ii"] and latency == row["latency"]
            assert int(row["macs"]) == (int(n) + 1) * int(h)
            costs = {k: int(row[k]) for k in ("model_bytes", "macs", "ii", "latency")}
            heads.setdefault(head, costs)
            assert heads[head] == costs
    return heads


def schedule(name, p, heads, t, read_cycles):
    _, width, _, by_need = PAIR["config"]
    lookup = hw.constant(hw.PATH, r"Lookup\s*=\s*(\d+)")
    hit = hw.constant(hw.ENGINE, r"HitCycles\s*=\s*(\d+)")
    link = hw.constant(hw.ENGINE, r"LinkCycles\s*=\s*(\d+)")
    local, child = p.get("lean_cost", heads["local"]), heads["child"]
    a = p.get("a", "original")
    for n in range(width + 1):
        for eligible in (False, True):
            if (eligible and a == "off") or (not eligible and not n):
                continue
            fresh_local = bool(eligible and p.get("local"))
            root_model = bool(n or not fresh_local)
            extra = max(0, n - 1) + (n > 1) * (by_need + int(p.get("pool", False)))
            start = lookup + extra + fresh_local
            for reuse in [False, True] if root_model else [False]:
                fresh = root_model and not reuse
                grant = start + fresh * t["clat"]
                # Path::route reserves fresh local compute before child scoring.
                after_local = grant + fresh_local * local["ii"]
                local_done = grant + fresh_local * local["latency"]
                masks = n if n > 1 and p.get("child") else 0
                rank = masks if p.get("mask") != 1 else 0
                mask_done = 0
                if rank:
                    mask_done = after_local + (rank - 1) * child["ii"] + child["latency"]
                elif masks:
                    mask_done = grant + 1
                cnn_start = max(local_done, after_local + rank * child["ii"])
                # A2 adds one cycle even on the zero-slope refits.
                a_done = cnn_start + p.get("a_latency", t["alat"] + (a != "original")) + 1
                field = grant + 1 + 1 + hit + read_cycles
                yield {
                    "arm": name,
                    "local_eligible": int(eligible),
                    "consumers": n,
                    "reused": int(reuse),
                    "lookup": start,
                    "root_grant": grant if n else "",
                    "local_grant": local_done if eligible else "",
                    "local_ready": a_done if eligible and not p.get("suppress") else "",
                    "root_ready": grant + 1 if n else "",
                    "last_mask": mask_done or "",
                    "resident_field": field if n else "",
                    "children_ready": max(field, mask_done) + link + n - 1 if n else "",
                    "root_macs": fresh * t["cmac"],
                    "local_gate_macs": fresh_local * local["macs"],
                    "child_macs": rank * child["macs"],
                    "address_macs": eligible * p.get("a_mac", t["amac"] + (a == "service")),
                }


def main():
    heads = measured_heads()
    policies = {
        **choices("control"),
        **choices("held"),
        **choices("paired"),
        "provisioned": {
            "separate": True,
            "a": "service",
            "local": True,
            "pool": True,
            "child": True,
        },
    }
    policies = {arm: p for arm, p in policies.items() if arm not in ("fast", "conventional")}
    if (OUT / "attention/live.json").exists():
        models = {r["family"]: r for r in read(OUT / "attention" / "selected.csv")}
        small = read(OUT / "attention" / "lean.csv")[0]
        for arm, p in choices("attention").items():
            if "temporal" not in p:
                policies[arm] = p
                continue
            addr = models[p.get("charge", p["temporal"])]
            # same_cost is a timing-only control, charged as a provisioned head.
            p.update(
                a_bytes=int(addr["bytes"]), a_latency=int(addr["latency"]), a_mac=int(addr["macs"])
            )
            if p.get("lean"):
                p["gate_bytes"] = int(small["model_bytes"])
                p["lean_cost"] = {k: int(small[k]) for k in ("ii", "macs", "latency")}
            policies[arm] = p
    table = []
    for wide in (False, True):
        (row,) = [
            r
            for r in read(LISTS / "storage.csv")
            if r["arm"] == "selected"
            and r["placement"] == "L2"
            and r["packing"] == ("wide" if wide else "packed")
        ]
        assert int(row["width"]) == PAIR["config"][1]
        for arm, p in policies.items():
            table.append(ledger(arm, p, int(row["total_bits"]), heads, wide))
    write(OUT / "storage.csv", table)

    (cycles,) = {int(r["ml_read_cycles"]) for r in read(OUT / "bank.csv")}
    _, t = hw.ledger(CONFIG, False, SEEDS[0])
    timing = [row for arm, p in policies.items() for row in schedule(arm, p, heads, t, cycles)]
    write(OUT / "timing.csv", timing)


if __name__ == "__main__":
    main()
