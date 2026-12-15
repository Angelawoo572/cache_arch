# Storage and timing of the live online path

The scalar A plus attention B configuration needs **22,784 B (22.25 KiB)** in a packed implementation above the always-on Fast baseline. A wider implementation needs **29,173 B (28.49 KiB)**. These are logical capacities of the configured design. They include private input slots for queued inference. They exclude simulator bookkeeping and SRAM implementation overhead.

The 256 demand records and A's 32 × 16 distance history account for 48.1% of packed bits. The three model images together take 595 B. Turning on the Delta transform adds 512 B for its matrices and extra compute on qualifying events.

## Alternatives

| Config | Packed B | Wide B | A MACs / cycles / II | A handoff | B root handoff |
|---|---:|---:|---:|---:|---:|
| a_only | 20,432 | 25,676 | 76 / 9 / 5 | 22 | — |
| b_delta | 14,754 | 19,927 | — | — | 15 |
| b_only | 14,242 | 19,415 | — | — | 14 |
| b_open | 14,242 | 19,415 | — | — | 14 |
| block_a | 22,784 | 29,173 | 76 / 9 / 5 | 22 | 14 |
| block_b | 22,784 | 29,173 | 76 / 9 / 5 | 22 | 14 |
| conv | 22,664 | 29,170 | 26 / 6 / 3 | 19 | 14 |
| counts | 22,644 | 29,033 | 0 / 1 / 0 | 14 | 14 |
| delta | 23,296 | 29,685 | 76 / 9 / 5 | 22 | 15 |
| neural | 22,784 | 29,173 | 76 / 9 / 5 | 22 | 14 |
| open_b | 22,784 | 29,173 | 76 / 9 / 5 | 22 | 14 |
| shared | 22,784 | 29,173 | 76 / 9 / 5 | 22 | 14 |
| tcn | 23,846 | 30,235 | 220 / 13 / 9 | 26 | 14 |

Handoffs are earliest eligible cycles relative to commit, assuming a new line, a translation hit, free resources and a permit. A forced block can make the handoff unreachable. Its column gives the path timing if enabled. The counts comparator takes one cycle outside the MAC engine. The controls that change thresholds keep their provisioned resources. The A-only and B-only estimates remove unused networks and private state. B-only retains the common feedback FIFO, directories and recent-line filter used by the live hooks. In A-only the input slots shrink with the largest remaining operand bundle.

## Scalar A and attention B

| Component | Packed bits | Wide bits | Packed share |
|---|---:|---:|---:|
| Jobs, translation and issuer | 36,948 | 48,764 | 20.3% |
| Indicator, including histories and pending writes | 13,824 | 17,096 | 7.6% |
| Demand tracking | 24,832 | 41,216 | 13.6% |
| Cache provenance and learned issue tags | 9,472 | 9,472 | 5.2% |
| Delayed feedback, recent lines and anchors | 6,376 | 7,604 | 3.5% |
| Held decisions and path control | 3,233 | 3,785 | 1.8% |
| A distance bank | 62,880 | 71,584 | 34.5% |
| A weights, selectors and temporal state | 1,136 | 1,136 | 0.6% |
| B projection weights and scored history | 1,871 | 11,024 | 1.0% |
| B relation table, updates and current edge | 8,346 | 8,346 | 4.6% |
| Shared compute timing, queued inputs and scratch | 13,354 | 13,354 | 7.3% |
| **Total** | **182,272** | **233,381** | **100%** |

Each component from `engine_jobs` to `scratch` in [storage.csv](storage.csv) is in bits. Round up to whole bytes once per design. Fields after `kib` describe work and timing. Zero handoff denotes an absent path.

### Accounting boundaries

* Packed assumes lower-half 47-bit user VAs, 41-bit virtual line IDs, rebased 32-bit cycles and instruction sequence numbers. This requires a bounded execution epoch with no counter wrap while records are live. Wide carries 64-bit VAs, 58-bit lines, 64-bit sequence tags and 64-bit absolute clocks. Both keep 64-bit PC keys, the 31 physical address bits of this 2 GiB SE machine, 32-bit relative timestamps where the code uses them, and a 64-bit base. Direct maps reconstruct index bits. FIFO control reserves head, tail and occupancy. No C++ padding or pointers enter either estimate.
* The [traversal ledger](../traversal/hardware.csv) provided 74,336 bits. The live configuration runs with legacy starts disabled. Retain 96 jobs with due and expiry times, the generic operand and relation fields, a signed 7-bit displacement and the owner sequence. Retain eight output entries with owner sequence and VA, plus launch spacing, epoch and quota state. A 3-bit source code can represent the seven possible sources and invalid. A dual-mode implementation retaining the old detector, streams and feedback needs another 28,992 bits plus capacity for 24 more output entries if it preserves the 32-entry legacy FIFO.
* The [earlier Indicator estimate](../neural/flat/cost.csv) assigned 21,570 bits to the narrow design and 44,021 to its replay engine. The [B query replay](../plan/storage_bits.csv) reported 23,702 B for its full combination. Those totals include different resources. The live path reads real cache contents and omits replay staging peaks, copied root lines, offline labels, generic fill snapshots, the previous observation queue and the separate advance network. This ledger recomputes live tables and queues from their capacities.
* The frozen 21 → 4 → 2 Indicator reuses 375 B of weights, biases, shifts and LUT, plus 21 selector and scale pairs. Each of 32 rows holds PC, line, two times, occupancy, step, run, byte offset, four 16-bit outcome masks and two 12-bit smoothed times. Its 8 pending writes include the byte offset and a service time clipped to 4,095. The gate can accept one history write per cycle and publishes only after the scheduled three-cycle delay has elapsed.
* Each demand slot carries valid, upper sequence tag, completion time, eight outcome and split-line flags, and a 32-bit handoff credit until commit or replacement. Each level gets 64 physical tags with two source bits including invalid, and a fill bit. A separate 128-entry learned directory keeps upper physical tags, handoff cycles and two source bits. Capacity conflicts can lose feedback. The eight delayed observations keep PC, line, publication, issue, deadline and credit times plus a two-bit fragment mask. Four recent lines suppress repeats. The 32 issue anchors link a sequence to a saved PC, stamp index, trigger time and chosen distance until handoff or overwrite.
* Eight held decisions retain sequence, PC, VA, ordinal, trigger and ready cycles, service, flags, interval, byte step, stride, displacement and both scores. Packed can clip service to 12 bits before the final log encoding. Wide keeps 32. Control includes 20 configuration words, four 9-bit cutoffs, mode bits, base and ordinal. A permit is checked on retirement of the decision. Subsequent jobs carry owner and deadline.
* A's 32 rows each store PC, eight byte counters, 13 control bits and 16 stamps. Each stamp has a line, trigger and handoff times, an eight-bit guess and a useful bit. Counting recent lines and the byte offsets already budgeted with the gate recovers the earlier 7,911 B distance state. Scalar weights use 132 B. Conv uses a 12 B tied kernel image, or 129 B with expanded weights in wide. Both use the modeled 26-MAC tied schedule. TCN adds a 310 B model, 768 B of per-PC history, 80 B for pending writes and a 24 B zero-prefix template. Input selectors are separate.
* B stores four active projected candidates, each with three 64-bit fields, timestamp, context and four signed 16-bit key elements. Wide retains all 32 ring positions and the diagnostic ordinal. Both keep 16 full-tag relation rows, 8 pending evidence writes, one 32 B edge register and 84 signed byte weights plus a 32-bit cutoff. Only Delta adds a 4 × 4 matrix of signed 16-bit entries per relation.
* One 8-slot compute queue serves all networks. The timing model stores completion stamps and evaluates arithmetic eagerly. A hardware implementation needs operands while work waits. Reserve 192 B per slot for four B records, a query and control, sharing those slots with smaller A and Indicator inputs. This is a design allowance, as is the 96 B shared scratch minimum when B is present. The estimates exclude native cache, TLB, Stride and SPP storage, logs, counters used only for reporting, host-side container capacity, unselected maximum shapes, ports, ECC and physical circuit overhead. Neither variant establishes area, energy, clock frequency or SRAM port feasibility.

### Timing model

The online clock admits at most 8 pending jobs to 32 shared MAC lanes. Each accepted Indicator query needs 92 MACs, II 4 and latency 6 cycles after two lookup cycles. Service stalls and other queries can delay it. A waits for approval before starting. A permitted address uses one dispatch cycle, one translation-entry cycle, two hit cycles and one FIFO handoff cycle. Thus the uncontended A cost is 13 plus its readout latency. A miss adds 30 cycles to the modeled translation service. TCN's 220 MACs include 128 incremental update MACs and 92 readout MACs.

For B, an eligible pointer needs 32 key MACs. A consumer with an exact candidate needs up to 52 query and ranking MACs split across two rounds, including the null score. A verified observation waits four more cycles and becomes visible only on a later commit. Support must reach two and the producer needs a stable nonzero step. Delta adds two 16-MAC rounds per verified update and one 16-MAC round on a supported producer read. With a ready relation, the root uses the producer VA plus eight strides. Its ideal handoff includes one key cycle, the Indicator path and dispatch through translation. Delta adds one cycle.

A root handoff is only the first memory request. A resident line requires a ten-cycle read and a two-cycle link before child translation. A missing or pending root is probed every 16 cycles until available or expired. All learned requests inherit the trigger's 1,024-cycle lifetime, with four-cycle launch spacing and a shared Fast plus learned limit of two packet handoffs per aligned 16 cycles. Actual cache service, misses, backpressure, queue drops and blocked plans determine realized timeliness.

### Reproduce

From the study directory run `python3 analysis/online_storage.py`. The script reads the live source capacities, [descriptors](configs), weight headers and prior component tables. It checks available additional seed descriptors against the same shape and schedule. It requires no traces or gem5 build.
