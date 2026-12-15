"""Bit ledger for the joint A/B/Indicator path, including bounded operands in flight."""

import csv
import json
import re
import sys
from math import ceil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "sim"
SRC = SIM / "np_ext"
OUT = ROOT / "measurement/brain"
sys.path.insert(0, str(SIM))


def constant(path, pattern):
    return int(re.search(pattern, path.read_text())[1])


def header(unit, seed):
    rows = (OUT / unit / "models" / f"full_{seed}.txt").read_text().splitlines()
    return [r.split() for r in rows]


def fifo(n):
    return 2 * (n - 1).bit_length() + n.bit_length()


def idx(n):
    assert n and not n & (n - 1)
    return (n - 1).bit_length()


PATH = SRC / "brain_path.hh"
ENGINE = SRC / "m9_engine.hh"
B = ROOT / "analysis/typed_b.hh"
C = ROOT / "analysis/brain_c.hh"
JOBS = constant(ENGINE, r"Slots\s*=\s*(\d+)")
Q = constant(PATH, r"Queue\s*=\s*(\d+)")
ROB = constant(PATH, r"array<Demand,\s*(\d+)")
DIRECTORY = constant(PATH, r"array<Prefetch,\s*(\d+)")
ANCHORS = constant(PATH, r"array<Anchor,\s*(\d+)")
PREVIOUS = constant(PATH, r"array<Prev,\s*(\d+)")
FAST = constant(SRC / "online_feedback.hh", r"Entries\s*=\s*(\d+)")
ROWS = constant(C, r"Slots\s*=\s*(\d+)")
WRITES = constant(C, r"Writes\s*=\s*(\d+)")
RING = constant(B, r"Ring\s*=\s*(\d+)")
CONTEXTS = constant(B, r"Rows\s*=\s*(\d+)")
LINKS = constant(B, r"array<Record,\s*(\d+)")
PENDING = constant(B, r"Pending\s*=\s*(\d+)")
FEATURES = constant(B, r"Features\s*=\s*(\d+)")
LANES = 32
PC = 64
PA = 31
with (OUT.parent / "traversal/hardware.csv").open() as f:
    M9 = {r["component"]: int(r["bits"]) for r in csv.DictReader(f)}


def ledger(config, wide, seed):
    a, b, c = [header(unit, seed) for unit in ("a", "b", "c")]
    assert (a[0][0], b[0][0], c[0][0]) == ("A1", "typed1", "brain1")
    bins, width, _stride, depth, decay, slots, _horizon, taps, degree, amac, aii, alat, _acut = map(
        int, a[0][1:]
    )
    h, d, _bcut, support, *leads = map(int, b[0][1:])
    features, hidden, _shift, _ttl, delay, smooth = map(int, c[0][1:])
    cmac, cii, clat, cbytes, *_cuts = map(int, c[1])
    nlinks = config["depth"]
    assert nlinks in (1, 2) and 0 <= config["degree"] <= degree
    assert slots == PREVIOUS and amac == taps * bins + len(a[2])
    assert (
        cmac == hidden * (features + 6)
        and cbytes == cmac + 4 * (hidden + 6) + ceil(5 * features / 8) + 13
    )
    assert max(leads) <= 255 and len(leads) == 3 and sum(map(len, b[1:])) == (2 * FEATURES + 1) * d
    assert max([h, d, support, delay, smooth, config["spacing"]]) <= 255
    va, seq, clock = (64, 64, 64) if wide else (47, 32, 32)
    line = va - 6
    # Chain entries are not generic detector records. The producer is implicit
    # and the serial field is always zero. Width zero encodes no continuation.
    link = PC + 64 + 4 + 3
    key = PC + link + 16 + 8 + 1
    outcome = 2 + 2 + 32 + 3 * 32
    records = []

    def row(group, name, n, bits, control=0):
        records.append(
            {
                "group": group,
                "component": name,
                "entries": n,
                "entry_bits": bits,
                "control_bits": control,
                "bits": n * bits + control,
            }
        )

    engine = "Issuer and traversal"
    # Reuse the original M9 job slots. Generic operands and metadata stay
    # provisioned, as do the seven displacement bits of the older live path.
    job = 1 + 4 + PC + va + PA + 64 + 32 + 2 * clock + 4 + 2 + 3 + 5
    packet = 1 + (PA - 6) + 32 + 2 * clock + 2 + 3
    if wide:
        assert job * JOBS == M9["scheduled_jobs"] and packet * 32 == M9["ready_queue"]
    row(engine, "jobs", JOBS, job + seq + 7)
    row(engine, "job_links", JOBS * nlinks, link)
    row(engine, "packets", Q, packet + seq + va)
    row(engine, "ports_and_meter", 1, M9["control"] + 2 * clock + 11 + 8 + 11 + 6)
    shared = "Feedback and ownership"
    row(shared, "demand", ROB, seq - idx(ROB) + 1 + clock + 8 + 32)
    row(shared, "cache_sources", 2 * FAST, PA - 6 - idx(FAST) + 2 + 1)
    row(shared, "learned_tags", DIRECTORY, PA - 6 - idx(DIRECTORY) + 32 + 2)
    row(shared, "published_evidence", Q, PC + line + 4 * 32 + 2, fifo(Q))
    row(shared, "anchors", ANCHORS, seq - idx(ANCHORS) + 1 + PC + idx(depth) + 32)
    route = "Indicator"
    row(route, "route_weights", 1, 8 * cbytes)
    row(route, "route_history", ROWS, PC + line + 2 * 32 + 2 * 12 + 2 * 4 + 4 * 8 + 8)
    row(
        route,
        "route_writes",
        WRITES,
        PC + line + 2 * 32 + 32 + 5,
        idx(WRITES) + WRITES.bit_length() + 32,
    )
    row(route, "cache_key", ROWS, key)
    row(route, "cache_result", ROWS, outcome + 3 * 32)
    row(
        route,
        "decisions",
        Q,
        key + (nlinks - 1) * link + seq + va + 2 * 32 + 32 * 8 + outcome + 1,
        fifo(Q),
    )
    # 64-bit origin, 32-bit ordinal, A geometry and schedule fields (12),
    # C lifetime, smoothing, publication and dimensions (5), routing flags (8).
    row(route, "control", 1, 64 + 32 + 32 * (12 + 5) + 8)
    local = "Spatial A"
    row(local, "spatial_weights", 1, (taps + len(a[2])) * 8 + 32)
    stamp = line + 2 * 32 + 8 + 1
    row(
        local,
        "distance",
        slots,
        PC + 8 * bins + 2 * depth.bit_length() + decay.bit_length() + depth * stamp,
    )
    row(local, "previous_address", PREVIOUS, PC + va)
    row(local, "recent_lines", 4, line, 2)
    relation = "Attention B"
    row(relation, "attention_weights", 1, (2 * FEATURES + 1) * d * 8)
    row(relation, "operating_parameters", 1, 32 + 8 * (3 + 1 + 1 + 1 + 1 + 1))
    row(relation, "committed_values", RING, PC + va + 64 + 32 + 3 + 5 + 4)
    row(relation, "stream_contexts", CONTEXTS, PC + va + 32 + 3 + 16 + 4)
    record = PC + va + 64 + link + 8 + 8 + 5 + 32
    row(relation, "published_links", LINKS, record)
    row(relation, "verified_writes", PENDING, record, fifo(PENDING))
    # A shared physical MAC port needs input snapshots even though the
    # simulator computes eagerly. Include the query's consumer PC since the
    # B-only case may have no held indicator decision for that commit.
    compute = "Shared compute"
    candidate = PC + va + 64 + 64 + 4 + 3 + 5 + FEATURES * 8
    bundle = h * candidate + FEATURES * 8 + PC + 32 + 8
    row(compute, "waiting_operands", Q, max(bundle, 32 * 8, (bins + 3) * 8))
    row(compute, "mac_calendar", Q, 32, fifo(Q) + 32)
    # Projected B keys may exceed int8. Use 16 bits for projections and
    # 32-bit scores. Give each multiplier a 32-bit accumulation register.
    row(compute, "accumulators", LANES, 32)
    row(compute, "scratch", 1, max((h + 1) * (16 * d + 32), hidden * 8 + 6 * 32, bins * 32))
    # The ranked reduction can still be busy when another MAC job starts.
    row(compute, "rank_pipeline", degree, bins * (32 + 1) + degree * idx(bins))

    def bwork(n):
        project = (n + 1) * FEATURES * d
        rank = (n + 1) * d
        return project + rank, ceil(project / LANES) + ceil(rank / LANES)

    first = constant(PATH, r"Lookup\s*=\s*(\d+)")
    hit = 1 + 1 + constant(ENGINE, r"HitCycles\s*=\s*(\d+)") + 1
    timing = {
        "cmac": cmac,
        "cii": cii,
        "clat": clat,
        "amac": amac,
        "aii": aii,
        "alat": alat,
        "h": h,
        "d": d,
        "bmin": bwork(1),
        "bmax": bwork(h),
        "cached_b": first + hit,
        "cached_a": first + hit + alat,
        "b": first + hit + clat,
        "a": first + hit + clat + alat,
        "width": width,
        "bins": bins,
        "degree": config["degree"] or degree,
        "hidden": hidden,
        "inputs": features,
    }
    return records, timing


def render(config, designs, t, locked):
    by_depth = {
        depth: {mode: ceil(sum(r["bits"] for r in rows) / 8) for mode, rows in modes.items()}
        for depth, modes in designs.items()
    }
    modes = designs[config["depth"]]
    totals = by_depth[config["depth"]]
    removed = {
        mode: sum(r["bits"] for r in rows if r["component"] in ("cache_key", "cache_result")) // 8
        for mode, rows in modes.items()
    }
    assert removed["packed"] == removed["wide"]
    no_cache = removed["packed"]
    depth_delta = by_depth[2]["packed"] - by_depth[1]["packed"]
    assert depth_delta == (JOBS + Q) * 135 // 8
    groups = list(dict.fromkeys(r["group"] for r in modes["packed"]))

    def bits(name, mode):
        return sum(r["bits"] for r in modes[mode] if r["group"] == name)

    table = "\n".join(
        f"| {group} | {bits(group, 'packed'):,} | {bits(group, 'wide'):,} |" for group in groups
    )
    status = (
        "The [locked configuration](lock.json)"
        if locked
        else "The two-link reference configuration"
    )
    return f"""# Hardware budget for the joint prefetcher

{status} uses **{totals["packed"]:,} B ({totals["packed"] / 1024:.2f} KiB)** above the always-on Fast pair with packed addresses and clocks. The wide estimate is **{totals["wide"]:,} B ({totals["wide"] / 1024:.2f} KiB)**. Both estimates include waiting operands, decision reuse, delayed evidence, physical ownership, translation jobs and the shared issue path. Both retain all three learned paths.

These settings use depth {config["depth"]}, up to {t["degree"]} A lines, {config["spacing"]}-cycle launch spacing, passive anchors {config["passive"]}, router `{config["router"]}` and decision lifetime `{config["ttl"]}` with a {config["cycles"]}-cycle base. The same storage stays provisioned across bypasses and issue clamps. Removing the decision cache physically saves {no_cache:,} B. Setting lifetime to zero only bypasses reuse in the provisioned design.

| Build | Packed B | Wide B | Bytes saved vs. two links |
|---|---:|---:|---:|
| Two links | {by_depth[2]["packed"]:,} | {by_depth[2]["wide"]:,} | 0 |
| One link | {by_depth[1]["packed"]:,} | {by_depth[1]["wide"]:,} | {depth_delta:,} |
| Two links without reuse storage | {by_depth[2]["packed"] - no_cache:,} | {by_depth[2]["wide"] - no_cache:,} | {no_cache:,} |
| One link without reuse storage | {by_depth[1]["packed"] - no_cache:,} | {by_depth[1]["wide"] - no_cache:,} | {depth_delta + no_cache:,} |

| Incremental resource | Packed bits | Wide bits |
|---|---:|---:|
{table}
| **Total** | **{sum(r["bits"] for r in modes["packed"]):,}** | **{sum(r["bits"] for r in modes["wide"]):,}** |

[Field breakdown](storage.csv) gives entry counts, payload and separate control bits. Round to bytes once per design. The packed boundary assumes 47-bit user addresses, 41-bit virtual lines, 32-bit sequence numbers and rebased 32-bit clocks. It requires an execution epoch without wrap while any dependent record is live. Wide uses 64-bit addresses, sequence numbers and absolute clocks with 58-bit virtual lines. Explicit 32-bit relative times retain their width. Both keep full 64-bit PC tags, operands and modular bases. Physical addresses need 31 bits in this 2 GiB machine. Indexed tags omit physical index bits. FIFO control allows head, tail and occupancy unless the live object uses fewer fields.

## Where the bits go

- **Traversal.** The [original job schema](../traversal/hardware.csv) retains its generic operand, relation and displacement resources, plus the live owner sequence. Each of {JOBS} jobs holds a snapshot of each allowed hop. Each descriptor has a 64-bit consumer PC, 64-bit base, four-bit width including invalid, and a three-bit form. The job PC or preceding consumer identifies the producer. The learned link's serial is always zero. The optional second descriptor adds {(JOBS + Q) * 135 // 8:,} B across the jobs and {Q} held decisions. The output FIFO keeps {Q} physical lines, owner sequences, original VAs and deadlines. Port state includes the prior control allowance, launch interval, capacity, quota and epochs. Legacy stream detection is disabled.
- **Feedback.** {ROB} demand slots track sequence, completion, eight outcome and fragment flags, and issue credit. Two sets of {FAST} cache tags mark source and fill status. A {DIRECTORY}-entry learned directory associates physical lines with handoff times and sources. The {Q} delayed observations carry PC, line, publication, issue, deadline and credit cycles plus two fragment bits. {ANCHORS} anchors store sequence, PC, stamp index and trigger time. The first issued line records the stamp's reward. The later lines still consume bandwidth.
- **Indicator.** {ROWS} histories include PC, line, two relative clocks, two 12-bit smoothed measurements, occupancy, run length, signed step and four eight-event masks. Its {WRITES} pending writes also keep a full service time and five feedback bits. The image includes signed weights, biases, feature indices, shift and three cutoffs. Each decision-cache key includes the triggering PC, need bit, consumer, base, width, transform, signed 16-bit stride and eight-bit lead. Each cached result holds two enables, two timing bits, lifetime, three full scores, decision epoch, expiry and publication cycle. The {Q} held decisions retain key, optional next descriptor, owner, VA, trigger and due times, all 32 input bytes, complete output and a scored flag.
- **Spatial A.** The table keeps a PC, eight counters, decay and circular-buffer control, and sixteen anchors per row. Each stamp carries a virtual line, trigger and handoff times, signed guess and useful bit. The previous byte address has its own full PC tag. The recent filter holds four virtual lines and a two-bit cursor. The 12 B image includes the cutoff. Earlier A-only replay estimates used a shared byte-offset sidecar. This ledger charges the live tagged previous-address table.
- **Attention B.** The committed ring stores the full producer value, PC, VA, relative time, encoded width, five-bit log service and strength. The stream table stores PC, VA, ordinal, width, stride and strength. Published and pending links keep the producer, root, operand, immutable descriptor, support, margin, lag and publication time. Confidence and age are derived. The image contains query, key and null projections. Its operating words include the cutoff, minimum support, three leads and geometry.
- **Shared compute.** The live simulator evaluates arithmetic eagerly and delays visibility. The ledger also reserves {Q} private operand bundles. Each fits {t["h"]} candidates with PC, root, operand, base, width, transform, lag and eight key features, plus a query, consumer PC, time and count. The same slots can hold A or Indicator inputs. Charge {LANES} 32-bit accumulation registers, scratch for the largest active model and a pipelined masked reduction for A. A priority queue is assumed to maintain due order with stable ties by moving entries.

## Timing assumptions

| Operation | MACs | MAC issue cycles | Uncontended completion |
|---|---:|---:|---|
| Indicator, {t["inputs"]} → {t["hidden"]} → 6 | {t["cmac"]} | {t["cii"]} | {t["clat"]} cycles after lookup |
| A, shared spatial kernel | {t["amac"]} | {t["aii"]} | {t["alat"]} cycles after permission |
| B, one to {t["h"]} candidates plus null | {t["bmin"][0]}–{t["bmax"][0]} | {t["bmin"][1]}–{t["bmax"][1]} | issue cycles + 1, then four verification cycles |

A commit looks up histories and reusable decisions in two cycles. With a free port and translation hit, one dispatch, one translation entry, two service cycles and one packet handoff give five more cycles. A fresh Indicator decision permits an earliest A handoff at **+{t["a"]} cycles** and B root at **+{t["b"]}**. When a cached decision is eligible the corresponding bounds are **+{t["cached_a"]}** and **+{t["cached_b"]}**. Those are individual path minima. Concurrent plans compete for shared MAC time, the launch permit, finite queues and the Fast plus learned budget of two packet handoffs per aligned 16 cycles.

A ready B edge comes from a previously verified observation. Discovering a new edge can contend with the Indicator but its result cannot affect the current lookup. The learner publishes only on a later commit, and a previously supported single candidate may bypass ranking. A translation miss adds 30 cycles. A resident root needs a ten-cycle data read and a two-cycle link stage before child translation. Missing data incurs real service time and 16-cycle rechecks. All descendants inherit the original 1,024-cycle lifetime.

This is a logical capacity and schedule estimate. The sim charges a common 32-lane throughput for byte projections and wider attention dot products. A physical implementation must support the wider products or remeasure the schedule. The estimate excludes ports, tag comparators, candidate matching across seven shift forms, arithmetic area, timing closure, SRAM padding, ECC, power and frequency. Native caches, TLBs, conventional prefetchers, statistics and simulation containers are outside the incremental boundary. Use the live counters to measure actual stalls and useful traffic.

Run `python3 -B analysis/brain_storage.py` from the study root to regenerate both estimates. The script checks the full image sizes and schedules for all five seeds.
"""


def main():
    from brain_runs import SEEDS, grid

    lock = OUT / "lock.json"
    config = json.loads(lock.read_text())["settings"] if lock.exists() else grid()["d2_256"]
    designs = {}
    results = []
    for depth in (1, 2):
        designs[depth] = {}
        for wide in (False, True):
            mode = "wide" if wide else "packed"
            params = {**config, "depth": depth}
            records, timing = ledger(params, wide, SEEDS[0])
            for seed in SEEDS[1:]:
                assert ledger(params, wide, seed) == (records, timing)
            designs[depth][mode] = records
            for row in records:
                results.append(
                    dict(
                        depth=depth,
                        selected=int(depth == config["depth"]),
                        packing=mode,
                        cache_only=int(row["component"] in ("cache_key", "cache_result")),
                        **row,
                    )
                )
    with (OUT / "storage.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    (OUT / "storage.md").write_text(render(config, designs, timing, lock.exists()))


if __name__ == "__main__":
    main()
