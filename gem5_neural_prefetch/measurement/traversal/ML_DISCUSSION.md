# What should a learned prefetcher predict after M9?

**Design discussion · 14 December 2026**

[Closed-loop M9 results](results/README.md) · [Architecture and hardware comparison](architecture_review.md) · [Workload evidence](evidence.md) · [Collection specification](../../DATA_COLLECTION.md)

**My recommendation is to test a bounded, multi-address plan alongside a small independent direct-address predictor.** Start with separate experiments. Use the same issue cap, data visibility rules and timing model for both. Keep exact addresses, values and transformations in integer hardware. Give the learned component the choices that remain uncertain, such as when to start, which returned fields to follow, and when to stop.

The measurements below come from gem5 with the table engine or from offline probes on its traces. No neural architecture has been selected, trained or deployed. The first decision for discussion is whether to prioritize better timing on known relations or recovery of missing independent address sources.

## 1. What the experiments tell us

The [full sweep](results/report/grouped.csv) compared 56 configurations on each of 16 GAP windows and four structural microbenchmarks. A stepped root, same-line fields and conventional L2 prefetch fills can start the bounded traversal unit (BTU). Stride and SPP run independently. All three issuers share a cap of two cache deliveries per aligned 16 cycles in the comparisons below.

| Fixed configuration | GAP IPC change vs Fast | DRAM bytes | Net timely first uses |
|---|---:|---:|---:|
| Stepped root, one link, D32 | +29.74% | +2.75% | +5,842,944 |
| All early starts, D64 H2 W4, preselected | +34.45% | +10.15% | +6,855,047 |
| All early starts, D32 H2 W4, selected on these windows | +38.71% | +8.96% | +6,527,623 |

**Timely coverage alone would select the wrong distance.** Going from D64 to D32 trades 1,831,995 lost timely uses for 1,504,571 new ones. IPC rises 3.16% and DRAM bytes fall 1.08%. D32 produces more late merges but fewer repeat misses. Residual head-of-ROB stall weight falls from 322.15M to 304.27M cycles. A label for “this exact line appears again” misses both its timing and the cost of dispatching it.

**Choosing a fixed configuration for each window has limited headroom on this sample.** Among 28 B2 choices, picking the fastest after observing each entire window buys another 6.33% IPC over D32. Selecting after excluding the target kernel yields 4.53% less IPC and 15.16% more traffic than D32. See the [selection experiment](results/comparisons/reference_summary.csv). Neither test estimates the performance of an event-level learned policy. They make a strong case for measuring transfer and crediting any gains from a simple distance rule separately.

### What remains after D32

The original population is 12,928,522 committed loads with a demand L2 miss in NoPF. D32 leaves 1,774,990 late merges and 2,468,486 repeat misses. The [same-load comparison](results/persistence_summary.csv) holds depth, width and budget fixed across eight distances. It splits these 4,243,476 residuals into three groups.

| Observed outcome across distances | Loads | D32 residual stall weight | What to investigate |
|---|---:|---:|---|
| Timely at another distance | 2,737,609 | 48.91% | Time the root using past access intervals and observed service times |
| Late or missed at every distance | 1,448,628 | 47.79% | Find an earlier root or a missing relation, recover a field, or decline an infeasible traversal |
| No timely use, some other outcome | 57,239 | 3.30% | Check earlier uses of the same line and how first-use credit was assigned |

The first row is a union over separate executions. An online policy has no access to the winning distance for the current load. Within the second group, 657,160 loads missed outright at all eight distances. These account for 31.82% of D32 residual stall weight. Of that weight, 97.18% is associated with an exact offline value relation originating on another page. A cross-page source can still be unavailable, ambiguous, untranslated or too late.

Across all D32 value-dependent residuals, [91.61% of their pooled stall weight](results/mechanisms.csv) falls on loads where the gap between the earliest same-value return and consumer issue was shorter than the observed consumer service time. This is a retrospective timing diagnostic. The latency of a hypothetical prefetch could differ.

### Why the workloads suggest different experiments

[Kernel breakdown](results/comparisons/residual_by_kernel.csv) · [PC-level sites](results/sites.csv) · [Relation matches](results/relations.csv) · [Window-level traffic and IPC](results/report/per_window.csv)

| Workload | Observation | Falsifiable next step |
|---|---|---|
| PageRank | The index-to-property edge `0x404438 → 0x40443f` was detected in all four windows. It accounts for over 99% of D32 residual stalls in both later windows. A different distance was timely for targets carrying 53.18% of residual stall weight. | Hold the relation fixed. Compare a historical latency/interval rule, offset histograms and content-dependent field masks. Count distinct targets per returned line. |
| BFS | Loads that missed at all eight distances carry 70.76% of residual stalls. The detector missed `0x4042b4 → 0x4042be` in three windows. On the first urand window a different leading edge was detected, but D64 lost 2.72% IPC while adding 44.81% traffic. D8 gained 19.69% for 8.75% more traffic. | Test missing producer recovery, bitmap transforms and direct page-relative outputs separately from distance selection. A model that only suppresses waste will leave missing edges unresolved. |
| Connected components | `0x4047cb → 0x40415d` was absent in both later windows. On the first urand window, W16 at D64 created 286,206 net timely uses while losing 6.35% IPC. DRAM bytes reached 2.835× Fast. | Hold the root fixed and compare a forced stop with a second hop. Add duplicate checks and pressure-based admission before learning to choose more fields. |
| BC and SSSP | Another distance was timely for targets carrying 80.39% and 73.46% of their respective stall weights. SSSP’s later window concentrates about 86% of stalls on `0x4046d2 → 0x4046fa`. | Measure interarrival and service-time drift, then test whether phase state helps beyond a clipped distance estimate. |
| Structural controls | CSR gained 46.54% IPC at D32. List was flat. Tree and hash lost 6.80% and 2.79%. All 500,000 list misses persisted at every D. | Test whether an independent precursor is actually visible. Permit an empty output when the next pointer is first revealed too late or the branch is ambiguous. |

An online relation log reports a key that survived warmup or became confirmed during the window. It does not establish that the entry was resident when any particular trigger occurred. Intersections of physical line histories in [S7](paired/lifecycle.csv) likewise cannot establish why an address was absent before translation.

## 2. What the hardware can observe

[The workload set](evidence.md) includes eight program/graph combinations on kron20 and urand20. Each graph has 2²⁰ vertices and average degree 16. Each combination has two preselected regions. Across the GAP windows there are 320M measured instructions and 92,796,399 committed loads, counted once per region. The simulator uses a single 4 GHz x86 O3 core, classic caches and SE mode. The two phases of a program are related observations.

| Captured evidence | Valid use | Boundary |
|---|---|---|
| NoPF S1–S3 committed micro-ops, partial integer inputs and destinations, load/store addresses and values | Derive operation classes, nearby writers and offline dependency slices | A full-window dependency graph, unseen operands and future consumers cannot be online features. Full rename tags are unavailable. |
| S4 per-arm load timing, physical addresses and sequence numbers | Measure issue, return, ROB-head time and commit. Align committed loads across arms by ordinal. | Sequence numbers are valid only inside one execution. Later completion and eventual commitment are labels at an earlier decision. |
| S6 cache events and S7 prefetch lifecycle | Track misses, fills, queues, first uses, drops and resolved outcomes | Ordinary L1D hits are filtered. A failed translation may leave no matching physical-line event. |
| S8 complete 64-byte L2 responses | Study field positions and values after arrival | A physical fill gives no guaranteed producer PC. A hardware read still needs a valid readable copy and a port. |
| S10 sampled queue/MSHR occupancy and native statistics | Estimate pressure at taps and compare traffic after execution | Use only live signals in the predictor. Whole-window counters and future occupancy are evaluation data. S5 wrong-path and S9 per-translation traces are absent. |

Four BFS windows and the first SSSP window have value-hash differences across arms. Their NoPF values are excluded from the direct value probe. Future training should capture features on the reference arm at the actual decision tap. The raw streams stay on Sacramento.

## 3. Which inputs carry additional information?

The following [direct-output probe](context.md) and [field probes](slots.md) use the **preselected D64 arm** unless otherwise specified. They have different denominators and trigger rules. Repeat the decision-critical comparisons on the new D32 reference before choosing a network.

The [fixed-capacity counter probe](paired/context_summary.csv) sampled about one in 16 committed loads. It allowed two signed offsets within 64 lines, with four decision cycles, 128 cycles of lead and a 1,024-cycle horizon. Only 182,308 of 12,087,318 eligible trigger–line pairs were in that vocabulary. The PC table reached 13,223 distinct demands out of 2,219,853 held-out residuals, or 0.60%.

| Information | Evidence with this restricted output | Test before paying for it |
|---|---|---|
| PC | 13,223 distinct hits. Good at distinguishing instruction roles within a binary. | Compare PC tags, remapped identities, semantic roles alone and unseen builds. |
| Address history | Short history reached 8,256 unique demands. Adding PC reached 11,721. | Separate same-PC deltas, intervals, stride stability, recent pages and phase age. Report lost support as context fragments. |
| Instruction semantics | Operation and operand-slot features alone reached 8,744. Adding them to PC plus history reached 12,054. | Isolate width, micro-op type and available base/index roles. Operand masks are only a proxy for role. |
| Dynamic values | In the 11 value-aligned windows, coarse bins changed 3,491 distinct hits to 3,388. In a separate [Fast fill study](fields.md), bins reduced held-out field log loss in 12 of 13 windows with eligible relations. | Use value shape to score field usefulness and exact integer values to execute transforms. Compare with shuffled values and frequency tables. |
| Dataflow and cross-PC relations | A recent cross-PC register writer reached 12,040 demands versus 12,054 with the preceding load PC. Yet almost all persistent value-related stall involved a different producer PC. | Compare recency, direct writer tags, online correlations and shuffled edges at equal capacity. Indirect chains through arithmetic or memory can escape the short writer history. |

The direct probe controls table size and confidence threshold. Feature changes alter table support and the number of predictions issued. The results do not rule out useful semantics or history under a wider output space.

## 4. What should the network produce?

The [output study](frontier.md) compares two action spaces on the same 2,219,722 held-out D64 residual demands. A direct action names a nearby line or a line on a page from the last 16 committed loads. A plan uses a field in an arrived L2 line and a frozen integer transform. Both pay 128 service cycles and 16 decision cycles. The plan also pays 12 cycles for one read and transform.

Using all full L2 responses, fitting relations on the first quarter left 60.24% of pooled targets unreachable by either action. Extending the fit to the first half reduced this to 41.62% on exactly the same test targets. The two initial PR windows and one BFS window account for nearly all of that change. Online relation discovery deserves its own experiment.

Using the half-window profile and only conventional hardware prefetch fills, [maximum matching](paired/slots_summary.csv) finds **697,828 targets beyond the direct path’s ideal reach**. This grants perfect selection and ignores queueing, errors, resource conflicts and cache feedback.

| Distinct outputs allowed per fill | Extra targets beyond an ideal direct path | Fraction of unlimited extra reach |
|---:|---:|---:|
| 1 | 185,889 | 26.64% |
| 2 | 325,868 | 46.70% |
| 4 | 523,670 | 75.04% |
| 8 | 678,835 | 97.28% |
| 16 | 697,828 | 100% |

PR accounts for 92.84% of the increase from one to four outputs. The entire unlimited extra set accounts for just 16.62% of held-out residual stall weight. A four-output design is a useful experiment. Its value outside PR remains open. One field may support several relations, and several fields can map to the same line. Output count, fields examined and shared delivery budget must be charged separately.

### Proposed learning contract

**Input.** Use the event type and validity bits, a bounded PC or producer slot, operation and width, byte offset, recent signed deltas, time since last access, published relation slots and ages, settled feedback, available queue space and current issue tokens. Use value features only when the operand or field has arrived and is readable. A fill with no inferred producer has an explicit unknown-source flag. Both paths generate their own actions independently of Stride and SPP candidates.

**Label.** In the frozen, matched Fast + table reference, group future demands by virtual cache line. For each decision, record the first relevant issue time, whether the reference was timely, late or missed, and the observed head-of-ROB stall weight. A positive action must be expressible from the visible prefix and have time to finish before use. Estimate its latest issue time using a declared service assumption and sweep that assumption. Preserve already-covered lines, duplicates, late actions, unused fields, no-action examples and right-censored labels. Count multiple actions reaching one target only once while charging each request. Measure actual displacement, pollution and IPC in paired simulations.

**Output A — autonomous address set.** Generate zero to K bound page-slot/line-offset pairs or relative line deltas, each with a priority and validity bit. Keep the pairing intact to avoid spurious page–line combinations. Deduplicate and translate through the shared issuer. Compare unordered slot matching with bitmap supervision.

**Output B — executable plan.** Emit a bounded set of records binding a root or root rule, relation slot and version, field mask, step distance, remaining hops, expiry and priority. A plan can reserve work before the root arrives. It defers computation involving unknown data until a valid read completes. Revalidate the relation and readable copy, perform exact integer arithmetic, merge duplicate targets, then submit legal requests. Allow an empty plan and an explicit stop after each hop.

### A candidate design to test

1. **Update cheap state frequently.** Keep tagged root and relation slots in integer logic. A commit updates deltas, ages and compact summaries. A resolved use or eviction updates usefulness. Only completed writes are visible. A slot replacement changes its version so stale plans can be dropped.
2. **Invoke a small shared scorer selectively.** At a stable root change or an eligible fill, combine a short summary of recent activity with each valid relation and field’s visible features. Reuse the same scoring function across slots to reduce sensitivity to PC identity. An event-level decision selects how much work to allow. Include a no-action score. Compute the direct outputs independently on commit-side events.
3. **Pay for execution and feedback.** An integer datapath forms exact addresses, with at most the chosen number of distinct outputs. The shared issuer checks validity, duplicates, translation and budget. A state read racing a pending write either waits or consumes a deliberately modeled older version. Train weights offline and freeze them during evaluation.
4. **Choose the internal state only after ablation.** Start with explicit statistics, linear scoring and a small nonlinear scorer. Add a local temporal filter only if ordering helps. Add gated state only if it tracks phase changes that counters miss. Test sparse producer lookup or one graph update only if correct edges matter after holding node features fixed. The [model appendix](architecture_review.md) compares MLP, CNN/TCN, recurrent networks, Transformers, self/cross/sparse/linear attention, GNNs, Mamba variants, RetNet, DeltaNet and hybrids.

For example, a stable index stream can identify a future root even though its indices are unknown. A plan can choose when to fetch that root and which fields to inspect. When the data become readable, a second decision can suppress implausible fields, apply confirmed transforms and merge two indices that name the same cache line. A new page with no matched relation can still trigger the independent direct head. Either head may abstain.

## 5. Does the design fit the machine?

The current [9,292 B table engine](hardware.md) includes 1,940 B of detector state, 868 B of roots, 4,824 B of scheduled jobs, a 764 B FIFO, 816 B of feedback and 80 B of controls. It does not include neural weights, inference ports or buffers. A field read takes ten cycles and address formation takes two. With one read started per cycle, the fourth field cannot finish before cycle 15 from the first read start. Examining all sixteen 32-bit fields takes at least 27 cycles through address formation. A parallel 64 B bypass needs separately costed buffering and ports.

[Measured D32 rates](results/decision_rates.csv) and [capacity estimates](results/decision_capacity.csv) below count conventional prefetch fill checks processed by the BTU, including untyped checks. Some earlier drops are absent. Entries give the number of windows out of 16 where average arrivals exceed one engine’s service capacity. Initiation interval controls throughput. End-to-end latency determines whether the address arrives in time.

| Decisions requested | Median per 1,000 cycles | II 4 | II 8 | II 16 | II 32 |
|---|---:|---:|---:|---:|---:|
| Every committed load | 163.01 | 3 | 11 | 16 | 16 |
| Every committed load plus fill checks | 171.24 | 3 | 11 | 16 | 16 |
| Every fourth load plus fill checks | 49.34 | 0 | 0 | 4 | 11 |
| Every sixteenth load plus fill checks | 18.42 | 0 | 0 | 0 | 1 |
| Fill checks only | 6.64 | 0 | 0 | 0 | 0 |

At D32 the median across windows of the fraction of checks without an inferred source is 53.57%, versus [70.98% at D64](paired/decision_rates.csv). A matched source means a read was attempted. It may still fail. The busiest D32 window already consumes 84.47% of mean capacity at II 8 with one decision per four loads plus fill checks. Bursts, contention and dependent state updates require explicit simulation.

[Illustrative model costs](architecture_review.md) assume 32 MACs per cycle and 16 B/cycle in each direction for state. At width eight, a two-layer MLP and a 16-field mask require 256 MACs per event. A full 16-page by 64-line output changes that to 8,320. Reading 16 key/value pairs per query takes 32 cycles on the example state port. These are lower bounds on resources under specific assumptions. Port timing, quantization, selection and output arbitration must be modeled before quoting a neural speedup.

## 6. Decision and evaluation plan

**I would start with the structured plan and run the independent address head as a controlled comparison.** The plan tests a concrete multi-target opportunity on PR and SSSP. The direct head tests whether an earlier, independent observation can help BFS when the relation table misses an edge. A policy that only adjusts distance is an essential low-cost baseline.

Before any training, agree on the primary goal. If it is broad transfer, make a held-out kernel and a new binary the first selection test. If it is maximal gain on dense indirect streams, prioritize multi-field selection but report the effect of removing PR. The present evidence favors the transfer test because the apparent benefit of wider outputs is concentrated.

- **Freeze the split.** All 16 current windows are exploratory. Reserve fresh phases, graph seeds and sizes, an unseen kernel and recompiled or relocated binaries before tuning. Separate train and validation regions by at least the longest label horizon.
- **Test the information first.** Compare frequency tables, clipped past latency divided by the same-PC access interval, pressure-based admission and exact tagged lookup. Vary one feature group at a time at fixed output space, delay and issued volume. Report cold pages, abstentions, precision, unique timely targets and stall-weighted recall.
- **Train offline after approval.** Test address-set and plan supervision separately. Include class imbalance, late and duplicate costs and a censored-tail mask. Compare a shared score with and without state. Check that identical prefixes yield identical decisions under different suffixes. Verify quantized inference and slot updates against an integer reference.
- **Evaluate in gem5.** Compare NoPF, conventional controls, the one-link arm, preselected and tuned table arms, Fast plus the independent predictor, and Fast plus table plus predictor. Include equal-cap and overlapping-traffic comparisons. Report IPC, gained/lost/net timely uses, late merges, total bytes, translations, pressure, worst regressions and generalization. Account for weights, recurrent state, buffers, ports, arithmetic, queues and energy per useful delivery. Area, power and frequency claims require explicit technology and synthesis evidence.

The decision to proceed should depend on incremental closed-loop benefit over the strongest budget-matched simple control, including the cost of all inference and state updates.
