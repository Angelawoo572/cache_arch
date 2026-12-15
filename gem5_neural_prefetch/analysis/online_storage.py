"""Estimate logical capacities of the online gem5 design. No trace or simulator required."""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEAS = ROOT / "measurement"
OUT = MEAS / "online"
CONFIGS = OUT / "configs"
SRC = ROOT / "sim/np_ext"


def read(path):
    with (MEAS / path).open() as f:
        return list(csv.DictReader(f))


def constant(file, pattern):
    return int(re.search(pattern, file.read_text())[1])


def qctl(n):
    # Head, tail and occupancy. Valid entries follow FIFO order.
    return 2 * (n - 1).bit_length() + n.bit_length()


@dataclass(frozen=True)
class Widths:
    name: str
    va: int
    seq: int
    clock: int

    @property
    def line(self):
        return self.va - 6


WIDTHS = (Widths("packed", 47, 32, 32), Widths("wide", 64, 64, 64))
PRIOR = {r["component"]: int(r["bits"]) for r in read("traversal/hardware.csv")}
NARROW = next(r for r in read("neural/flat/cost.csv") if r["name"] == "narrow")
REPLAY = next(r for r in read("plan/storage_bits.csv") if r["variant"] == "B_query")
PATH = SRC / "online_path.hh"
ENGINE = SRC / "m9_engine.hh"
GATE = ROOT / "analysis/b_indicator.hh"
CLOCK = ROOT / "analysis/discover_stream.hh"
LINK = ROOT / "analysis/discover_online.hh"

# The fixed x86 SE configuration has a 2 GiB physical address space.
PA = 31
PC = 64
JOBS = constant(ENGINE, r"Slots\s*=\s*(\d+)")
TRACKERS = constant(PATH, r"array<Demand,\s*(\d+)")
DIRECTORY = constant(PATH, r"array<Prefetch,\s*(\d+)")
ANCHORS = constant(PATH, r"array<Anchor,\s*(\d+)")
FAST = constant(SRC / "online_feedback.hh", r"Entries\s*=\s*(\d+)")
ROWS = constant(GATE, r"array<Entry,\s*(\d+)")
UPDATES = constant(GATE, r"array<Update,\s*(\d+)")
COMPUTE = constant(CLOCK, r"pending.size\(\)\s*==\s*(\d+)")
PUBLISH = constant(LINK, r"pending.size\(\)\s*>=\s*(\d+)")
BROWS = constant(LINK, r"TagSets\s*=\s*(\d+)") * constant(LINK, r"Ways\s*=\s*(\d+)")
RING = constant(LINK, r"MaxHistory\s*=\s*(\d+)")


def idx(entries):
    assert not entries & (entries - 1)
    return (entries - 1).bit_length()


def model_cost(file, schedule, w):
    """Load the same shape metadata used to produce the fixed stream A images."""
    if file in ("off", "counts"):
        return (0 if file == "off" else 16), 0, 0, 0
    is_conv = "conv_" in file
    table = (
        "routing/a/conv.csv"
        if is_conv
        else ("routing/a/selected.csv" if "routing/a" in file else "plan/a/scalar.csv")
    )
    row = next(r for r in read(table) if r["file"] == file)
    assert tuple(int(row[k]) for k in ("latency", "ii")) == schedule[:2]
    assert int(row["read_mac"]) + int(row["update_mac"]) == schedule[2]
    header = (ROOT / file).read_text().splitlines()[0]
    bins, steps, channels, hidden, _, slots, cap, _, _, current, history = map(int, header.split())
    assert slots == ROWS and bins == int(row["bins"])
    # Prior model bytes include a signed threshold, shifts and biases. The wide
    # sensitivity includes the dense matrix that the simulator loads for Conv.
    weights = 8 * int(row["model_bytes"])
    if w.name == "wide" and is_conv:
        weights = 8 * (current * (bins + 1) + 4 * (bins + 1) + 1 + 2)
    # Fixed input selectors. Keep a byte per column in the index map.
    columns = 8 * (current + (history if steps else 0))
    expected = slots * (history + (steps - 1) * channels) if steps else 0
    assert int(row["history_bytes"]) == expected
    temporal = 8 * (int(row["history_bytes"]) + int(row["queue_bytes"]))
    # Include one reusable zero-prefix template used to initialize a tag.
    if steps:
        assert int(row["queue_bytes"]) == cap * (6 + channels)
        temporal += 8 * (history + (steps - 1) * channels)
    readout = 8 * (current + channels + history) + 32 * max(hidden, bins + 1)
    return weights, columns, temporal, readout


def estimate(path, w):
    header, bank, schedule, resources, tests = path.read_text().splitlines()
    version, gate, local, keys = header.split()
    assert version == "online1" and (ROOT / gate).is_file()
    bins, width, stride, depth, decay, slots, horizon = map(int, bank.split())
    cutoff, latency, ii, macs, step, support, beta, shift, delay = map(int, schedule.split())
    gmac, gii, glat, queue, limit = map(int, resources.split())
    thresholds = list(map(int, tests.split()))
    assert len(thresholds) == 4 and max(thresholds) <= 256 and -(1 << 15) <= cutoff < (1 << 15)
    assert slots == ROWS and horizon == 1024 and (gmac, gii, glat) == (92, 4, 6)
    assert step and support and delay and shift and width and stride and limit < 2048
    assert 'MEMORY = "2GiB"' in (ROOT / "sim/configs/np_machine.py").read_text()
    has_a = local != "off"
    has_b = keys != "off"
    bits = {}
    # Start from the M9 dynamic job and output schemas. Both retain the generic
    # 64-bit operand and 32-bit relation serial where applicable. Host-only
    # request serial numbers remain outside the physical budget.
    job = 1 + 4 + PC + w.va + PA + 64 + 32 + 2 * w.clock + 4 + 2 + 3 + 5
    output = 1 + (PA - 6) + 32 + 2 * w.clock + 2 + 3
    if w.name == "wide":
        assert job * JOBS == PRIOR["scheduled_jobs"] and output * 32 == PRIOR["ready_queue"]
    bits["engine_jobs"] = JOBS * (job + w.seq + 7)
    bits["engine_output"] = queue * (output + w.seq + w.va)
    # Keep the entire M9 control allowance, including arbitration and FIFO
    # pointers. Add next launch, quota epoch, count, II, limit and queue size.
    bits["engine_control"] = PRIOR["control"] + 2 * w.clock + 11 + 8 + 11 + 6

    # Rebuild live gate state. Remove the old replay tracker, pressure bytes
    # and generic fill snapshots to prevent double charging.
    bits["indicator_model"] = int(NARROW["model_bits"])
    bits["indicator_codes"] = 21 * (6 + 8)
    bits["indicator_history"] = ROWS * (PC + w.line + 2 * w.clock + 5 + 8 + 4 + 6 + 4 * 16 + 2 * 12)
    bits["indicator_updates"] = (
        UPDATES * (PC + w.line + 2 * w.clock + 12 + 4 + 6) + qctl(UPDATES) + w.clock
    )

    # Demand completion timestamps are absolute in C++. The packed scenario
    # would store a relative cycle. Issue credit always uses a 32-bit offset.
    bits["demand"] = TRACKERS * (w.seq - idx(TRACKERS) + 1 + w.clock + 8 + 32)
    bits["provenance"] = 2 * FAST * (PA - 6 - idx(FAST) + 2 + 1)
    bits["handoff"] = DIRECTORY * (PA - 6 - idx(DIRECTORY) + 32 + 2)
    bits["feedback"] = queue * (PC + w.line + 4 * 32 + 2) + qctl(queue)
    bits["recent"] = 4 * w.line + 2
    bits["anchors"] = (
        ANCHORS * (w.seq - idx(ANCHORS) + 1 + PC + idx(depth) + 32 + 7) if has_a else 0
    )

    # Decisions are carried until the scheduled score becomes visible. The
    # byte stride also selects A/B. Store all fields, even on one-path arms.
    service_bits = 12 if w.name == "packed" else 32
    decision = w.seq + PC + w.va + 3 * 32 + service_bits + 4 + 4 + 8 + 16 + 7 + 16
    bits["decisions"] = queue * decision + qctl(queue)
    # Bank descriptor (7), A and B timing/geometry (8) and resource fields (5).
    # Readout cutoff lives with the model. Four gates can each disable with 256.
    bits["path_control"] = 20 * 32 + 4 * 9 + 3 + 64 + 32
    bits["mac_clock"] = COMPUTE * 32 + qctl(COMPUTE) + 32

    # Reuse the previous distance bank encoding. The recent filter and byte
    # offsets are already included in the common tables above.
    bank_row = (
        PC
        + bins * 8
        + 2 * depth.bit_length()
        + decay.bit_length()
        + depth * (w.line + 32 + 32 + 8 + 1)
    )
    bits["a_bank"] = slots * bank_row if has_a else 0
    weights, columns, temporal, readout = model_cost(local, (latency, ii, macs), w)
    bits["a_model"] = weights
    bits["a_selectors"] = columns
    bits["a_history"] = temporal

    h = d = 0
    if has_b:
        h, d, _ = map(int, (ROOT / keys).read_text().splitlines()[0].split())
        assert h <= RING
    bits["b_model"] = 8 * ((16 + h + 1) * d) + 32 if has_b else 0
    # Keep original full-width B tag and root fields in both scenarios.
    bits["b_table"] = BROWS * (4 * 64 + 2 * 32 + 16 + 4 + 7 + 8 + 4 + 3 + 5 + 8 + 7) if has_b else 0
    bits["b_matrix"] = BROWS * 4 * 4 * 16 if beta and has_b else 0
    capacity = h if w.name == "packed" else RING
    stamp = 3 * 64 + 32 + 2 + 16 * d
    bits["b_history"] = (
        capacity * (stamp + (32 if w.name == "wide" else 0)) + qctl(capacity) if has_b else 0
    )
    bits["b_updates"] = PUBLISH * (3 * 64 + 32 + 7 + 2 + 5 + 8) + qctl(PUBLISH) if has_b else 0
    bits["b_edge"] = 32 * 8 if has_b else 0
    # A hardware MAC FIFO needs private inputs. The simulator eagerly computes
    # results and retains only timing. Share one payload store across all jobs.
    snapshot = max(21 * 8 + 32, readout + 32, 192 * 8 if has_b else 0)
    bits["mac_payload"] = COMPUTE * snapshot
    bits["scratch"] = max(int(NARROW["scratch_bits_32"]), readout, 768 if has_b else 0)

    total = sum(bits.values())
    return dict(
        variant=path.stem,
        packing=w.name,
        **bits,
        bits=total,
        bytes=(total + 7) // 8,
        kib=round(total / 8192, 3),
        gate_macs=gmac,
        gate_ii=gii,
        gate_cycles=glat,
        a_macs=macs,
        a_ii=ii,
        a_cycles=latency,
        a_ideal_hit=glat + latency + 7 if has_a else 0,
        b_key_macs=8 * d,
        b_query_max_macs=d * (8 + h + 1),
        delta=bool(beta and has_b),
        b_ideal_hit=glat + 7 + int(bool(d)) + int(bool(beta)) if has_b else 0,
    )


GROUPS = {
    "Jobs, translation and issuer": ("engine_jobs", "engine_output", "engine_control"),
    "Indicator, including histories and pending writes": (
        "indicator_model",
        "indicator_codes",
        "indicator_history",
        "indicator_updates",
    ),
    "Demand tracking": ("demand",),
    "Cache provenance and learned issue tags": ("provenance", "handoff"),
    "Delayed feedback, recent lines and anchors": ("feedback", "recent", "anchors"),
    "Held decisions and path control": ("decisions", "path_control"),
    "A distance bank": ("a_bank",),
    "A weights, selectors and temporal state": ("a_model", "a_selectors", "a_history"),
    "B projection weights and scored history": ("b_model", "b_history"),
    "B relation table, updates and current edge": ("b_table", "b_matrix", "b_updates", "b_edge"),
    "Shared compute timing, queued inputs and scratch": ("mac_clock", "mac_payload", "scratch"),
}


def report(rows):
    packed = {r["variant"]: r for r in rows if r["packing"] == "packed"}
    wide = {r["variant"]: r for r in rows if r["packing"] == "wide"}
    p, w = packed["neural"], wide["neural"]
    changes = packed["delta"]["bits"] - p["bits"]
    assert changes == BROWS * 4 * 4 * 16
    variants = []
    for name in sorted(packed):
        r = packed[name]
        a = f"{r['a_macs']} / {r['a_cycles']} / {r['a_ii']}" if r["a_cycles"] else "—"
        ah = r["a_ideal_hit"] or "—"
        bh = r["b_ideal_hit"] or "—"
        variants.append(
            f"| {name} | {r['bytes']:,} | {wide[name]['bytes']:,} | {a} | {ah} | {bh} |"
        )
    details = []
    for label, keys in GROUPS.items():
        x, y = (sum(r[k] for k in keys) for r in (p, w))
        details.append(f"| {label} | {x:,} | {y:,} | {100 * x / p['bits']:.1f}% |")
    for row in rows:
        assert sum(row[k] for keys in GROUPS.values() for k in keys) == row["bits"]
    old = PRIOR["total"] - PRIOR["scheduled_jobs"] - PRIOR["ready_queue"] - PRIOR["control"]
    assert p["a_bank"] + p["recent"] + 6 * (ROWS + UPDATES) == 7911 * 8 - 2
    return f"""# Storage and timing of the live online path

The scalar A plus attention B configuration needs **{p["bytes"]:,} B ({p["kib"]:.2f} KiB)** in a packed implementation above the always-on Fast baseline. A wider implementation needs **{w["bytes"]:,} B ({w["kib"]:.2f} KiB)**. These are logical capacities of the configured design. They include private input slots for queued inference. They exclude simulator bookkeeping and SRAM implementation overhead.

The {TRACKERS} demand records and A's {ROWS} × 16 distance history account for {(p["demand"] + p["a_bank"]) * 100 / p["bits"]:.1f}% of packed bits. The three model images together take {(p["a_model"] + p["b_model"] + p["indicator_model"]) // 8:,} B. Turning on the Delta transform adds {changes // 8:,} B for its matrices and extra compute on qualifying events.

## Alternatives

| Config | Packed B | Wide B | A MACs / cycles / II | A handoff | B root handoff |
|---|---:|---:|---:|---:|---:|
{chr(10).join(variants)}

Handoffs are earliest eligible cycles relative to commit, assuming a new line, a translation hit, free resources and a permit. A forced block can make the handoff unreachable. Its column gives the path timing if enabled. The counts comparator takes one cycle outside the MAC engine. The controls that change thresholds keep their provisioned resources. The A-only and B-only estimates remove unused networks and private state. B-only retains the common feedback FIFO, directories and recent-line filter used by the live hooks. In A-only the input slots shrink with the largest remaining operand bundle.

## Scalar A and attention B

| Component | Packed bits | Wide bits | Packed share |
|---|---:|---:|---:|
{chr(10).join(details)}
| **Total** | **{p["bits"]:,}** | **{w["bits"]:,}** | **100%** |

Each component from `engine_jobs` to `scratch` in [storage.csv](storage.csv) is in bits. Round up to whole bytes once per design. Fields after `kib` describe work and timing. Zero handoff denotes an absent path.

### Accounting boundaries

* Packed assumes lower-half 47-bit user VAs, 41-bit virtual line IDs, rebased 32-bit cycles and instruction sequence numbers. This requires a bounded execution epoch with no counter wrap while records are live. Wide carries 64-bit VAs, 58-bit lines, 64-bit sequence tags and 64-bit absolute clocks. Both keep 64-bit PC keys, the 31 physical address bits of this 2 GiB SE machine, 32-bit relative timestamps where the code uses them, and a 64-bit base. Direct maps reconstruct index bits. FIFO control reserves head, tail and occupancy. No C++ padding or pointers enter either estimate.
* The [traversal ledger](../traversal/hardware.csv) provided {PRIOR["total"]:,} bits. The live configuration runs with legacy starts disabled. Retain {JOBS} jobs with due and expiry times, the generic operand and relation fields, a signed 7-bit displacement and the owner sequence. Retain eight output entries with owner sequence and VA, plus launch spacing, epoch and quota state. A 3-bit source code can represent the seven possible sources and invalid. A dual-mode implementation retaining the old detector, streams and feedback needs another {old:,} bits plus capacity for 24 more output entries if it preserves the 32-entry legacy FIFO.
* The [earlier Indicator estimate](../neural/flat/cost.csv) assigned {int(NARROW["indicator_bits_32"]):,} bits to the narrow design and {int(NARROW["engine_bits"]):,} to its replay engine. The [B query replay](../plan/storage_bits.csv) reported {int(REPLAY["bytes"]):,} B for its full combination. Those totals include different resources. The live path reads real cache contents and omits replay staging peaks, copied root lines, offline labels, generic fill snapshots, the previous observation queue and the separate advance network. This ledger recomputes live tables and queues from their capacities.
* The frozen 21 → 4 → 2 Indicator reuses {p["indicator_model"] // 8} B of weights, biases, shifts and LUT, plus 21 selector and scale pairs. Each of {ROWS} rows holds PC, line, two times, occupancy, step, run, byte offset, four 16-bit outcome masks and two 12-bit smoothed times. Its {UPDATES} pending writes include the byte offset and a service time clipped to 4,095. The gate can accept one history write per cycle and publishes only after the scheduled three-cycle delay has elapsed.
* Each demand slot carries valid, upper sequence tag, completion time, eight outcome and split-line flags, and a 32-bit handoff credit until commit or replacement. Each level gets {FAST} physical tags with two source bits including invalid, and a fill bit. A separate {DIRECTORY}-entry learned directory keeps upper physical tags, handoff cycles and two source bits. Capacity conflicts can lose feedback. The eight delayed observations keep PC, line, publication, issue, deadline and credit times plus a two-bit fragment mask. Four recent lines suppress repeats. The {ANCHORS} issue anchors link a sequence to a saved PC, stamp index, trigger time and chosen distance until handoff or overwrite.
* Eight held decisions retain sequence, PC, VA, ordinal, trigger and ready cycles, service, flags, interval, byte step, stride, displacement and both scores. Packed can clip service to 12 bits before the final log encoding. Wide keeps 32. Control includes 20 configuration words, four 9-bit cutoffs, mode bits, base and ordinal. A permit is checked on retirement of the decision. Subsequent jobs carry owner and deadline.
* A's {ROWS} rows each store PC, eight byte counters, 13 control bits and 16 stamps. Each stamp has a line, trigger and handoff times, an eight-bit guess and a useful bit. Counting recent lines and the byte offsets already budgeted with the gate recovers the earlier 7,911 B distance state. Scalar weights use 132 B. Conv uses a 12 B tied kernel image, or 129 B with expanded weights in wide. Both use the modeled 26-MAC tied schedule. TCN adds a 310 B model, 768 B of per-PC history, 80 B for pending writes and a 24 B zero-prefix template. Input selectors are separate.
* B stores four active projected candidates, each with three 64-bit fields, timestamp, context and four signed 16-bit key elements. Wide retains all {RING} ring positions and the diagnostic ordinal. Both keep {BROWS} full-tag relation rows, {PUBLISH} pending evidence writes, one 32 B edge register and 84 signed byte weights plus a 32-bit cutoff. Only Delta adds a 4 × 4 matrix of signed 16-bit entries per relation.
* One {COMPUTE}-slot compute queue serves all networks. The timing model stores completion stamps and evaluates arithmetic eagerly. A hardware implementation needs operands while work waits. Reserve 192 B per slot for four B records, a query and control, sharing those slots with smaller A and Indicator inputs. This is a design allowance, as is the 96 B shared scratch minimum when B is present. The estimates exclude native cache, TLB, Stride and SPP storage, logs, counters used only for reporting, host-side container capacity, unselected maximum shapes, ports, ECC and physical circuit overhead. Neither variant establishes area, energy, clock frequency or SRAM port feasibility.

### Timing model

The online clock admits at most {COMPUTE} pending jobs to 32 shared MAC lanes. Each accepted Indicator query needs {p["gate_macs"]} MACs, II {p["gate_ii"]} and latency {p["gate_cycles"]} cycles after two lookup cycles. Service stalls and other queries can delay it. A waits for approval before starting. A permitted address uses one dispatch cycle, one translation-entry cycle, two hit cycles and one FIFO handoff cycle. Thus the uncontended A cost is 13 plus its readout latency. A miss adds 30 cycles to the modeled translation service. TCN's 220 MACs include 128 incremental update MACs and 92 readout MACs.

For B, an eligible pointer needs {p["b_key_macs"]} key MACs. A consumer with an exact candidate needs up to {p["b_query_max_macs"]} query and ranking MACs split across two rounds, including the null score. A verified observation waits four more cycles and becomes visible only on a later commit. Support must reach two and the producer needs a stable nonzero step. Delta adds two 16-MAC rounds per verified update and one 16-MAC round on a supported producer read. With a ready relation, the root uses the producer VA plus eight strides. Its ideal handoff includes one key cycle, the Indicator path and dispatch through translation. Delta adds one cycle.

A root handoff is only the first memory request. A resident line requires a ten-cycle read and a two-cycle link before child translation. A missing or pending root is probed every 16 cycles until available or expired. All learned requests inherit the trigger's 1,024-cycle lifetime, with four-cycle launch spacing and a shared Fast plus learned limit of two packet handoffs per aligned 16 cycles. Actual cache service, misses, backpressure, queue drops and blocked plans determine realized timeliness.

### Reproduce

From the study directory run `python3 analysis/online_storage.py`. The script reads the live source capacities, [descriptors](configs), weight headers and prior component tables. It checks available additional seed descriptors against the same shape and schedule. It requires no traces or gem5 build.
"""


def main():
    paths = sorted(CONFIGS.glob("*.txt")) + sorted((CONFIGS / "probe").glob("*.txt"))
    assert len({p.stem for p in paths}) == len(paths)
    other = [p for p in CONFIGS.iterdir() if p.is_dir() and p.name.isdecimal()]
    rows = []
    for p in paths:
        for w in WIDTHS:
            row = estimate(p, w)
            for seed in other:
                alternate = seed / p.relative_to(CONFIGS)
                if alternate.exists():
                    assert estimate(alternate, w) == row, alternate
            rows.append(row)
    body = report(rows)
    with (OUT / "storage.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "storage.md").write_text(body)
    print(f"Wrote {len(rows)} capacity estimates for {len(paths)} designs.")


if __name__ == "__main__":
    main()
