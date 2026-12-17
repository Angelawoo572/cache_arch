# When does Fast need help?

[Experiment and commands](methods.md) · [Model hashes](descriptors.csv) · [Returned values and timing](links.md) · [Prediction hardware](../producer/methods.md)

A predictable sequence of addresses can still leave the CPU waiting. A dependent load can have a perfectly predictable address as soon as its producer returns, yet leave almost no time to bring the line in. This study asks where **Fast** helps on its own and where a learned path can start useful work earlier.

## A regular stream with a measurable Fast benefit

![Fixed-stride performance at four amounts of work between loads](regular.png)

Each access reads a new line. The stream keeps a 64-byte step while varying the checksum work between loads. Each row has its own 500K warm-up and 2M-instruction measurement. More work per load reduces the number of loads in a row. Only compare systems within a row. D32 reproduced Fast's cycle count in all four cases.

| Rounds per load | Measured loads | Fast IPC vs NoPF | Full IPC vs Fast, mean ± SD | Worst fit vs Fast | Extra packets, mean | Timely coverage, Fast → full |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100,000 | +37.73% | +1.29% ± 0.41 | +0.95% | 59,252.4 | 0.001% → 6.44% |
| 4 | 35,714 | +163.94% | −1.04% ± 0.14 | −1.19% | 24,857.2 | 28.99% → 74.04% |
| 16 | 10,000 | +107.49% | 0.00% ± 0.00 | 0.00% | 8.0 | 97.98% → 97.98% |
| 64 | 2,577 | +30.10% | 0.00% ± 0.00 | 0.00% | 0 | 98.45% → 98.45% |

**64 rounds gives the cleanest Fast example.** All five fits left the cycle count unchanged and sent no extra packet. The Indicator still consumed 33,696 MACs per fit. At 16 rounds all five fits matched Fast's IPC. One fit sent 40 additional packets, while the other four sent none.

**Four rounds exposes a weakness.** All five fits slowed down. A sent the extra requests and B sent none. The core spent 12,953 additional cycles waiting for data at the ROB head, against 17,174 more cycles overall. The mean read queue grew by 3.54 entries while DRAM bytes per instruction barely changed (−0.015%). A request can alter memory scheduling without adding DRAM bytes. These counters alone cannot isolate the cause.

**One round shows why a strict deadline can miss a benefit.** Fast issued 186,259 requests and recorded only one timely use, with 98,516 late events. It still saved 1,129,639 cycles against NoPF. A late prefetch can start a transfer before the demand arrives. That explanation is consistent with these timings and needs a direct merge analysis to quantify.

[All 28 runs](regular_runs.csv) · [Per-fit scores](regular_results.csv) · [Per-load checks](regular_audit.csv) · [Source](../../../workloads/micro/stream_mix.c)

## What the processor can do

**Fast** runs Stride and SPP throughout the measurement. The full design, `root_broad`, adds two separate neural decisions. The Indicator can allow either path, both paths or neither. The same trained models and thresholds apply across inputs within each fit.

| Path | What it predicts | What it needs |
|---|---|---|
| **A** | A local cache line near an observed address | A spatial CNN reads the recent distance history for that load instruction. |
| **B** | A producer to read ahead and one or more dependent addresses | Cross-attention ranks plausible producers. A returned value and the learned address transforms give the consumer addresses. |

The hardware shares compute, translation and issue resources. A permission can still lead to no packet. A packet can arrive too late to count as timely yet reduce the remaining wait. We measure execution time alongside packet and load outcomes.

## Three comparisons

1. **Does Fast actually help?** Compare Fast with no prefetching (NoPF) on each input. A separate regular stream varies the work between consecutive line accesses. Check the mean and the worst of five ML fits against Fast at each rate. A tie with Fast says little when Fast itself barely changes IPC.
2. **What does each path add?** Run the same instruction window with Fast, Fast + A, Fast + B and the full design. Compare the full design with Fast + B for A's marginal effect and with Fast + A for B's. The conventional D32 prefetcher is a separate performance reference.
3. **Can B tell two plausible producers apart?** Replay the seven non-graph NoPF captures. Give the learned scorer and a geometric rule the same candidate keys, then check whether a later value predicts an exact consumer address. Count abstentions and distinguish several observations of one producer instruction from genuinely different producer instructions.

## Can attention find a better producer?

![Producer ambiguity by workload and future matches by fit](keys.png)

The [search tree](../../../workloads/micro/tree.c) offers the clearest test. B saw 369,233 opportunities with a candidate, including 15,795 with at least two keys. In 3,837 of these, two **different producer instructions** competed. On this subset, 3,788 offers allowed a later check on every candidate and had both correct and incorrect choices. The model therefore had room to choose poorly, but the simple rule had very little room to improve.

For the queries on which the learned scorer gave an answer, minimum absolute displacement matched a future address **99.86%** of the time on average. Attention matched **58.14%**, ranging from 1.94% to 99.71% across fits. Attention alone never matched when the rule missed on this exact-address test. On the stricter subset where every alternative could be tested, the mean gap was 42.17 percentage points. Requiring a future L2 miss as well as the correct address gave 51.95% for attention and 89.24% for the rule on the answered queries.

A tree node stores its key at offset zero, with left and right pointers at offsets 8 and 16. A genuine pointer often lands on or very close to the next field. This layout helps explain why minimum displacement is such a strong reference. Multiple legal producers by themselves do not guarantee that a learned selector helps.

In CSR, only four offers had distinct producer PCs and the scorer declined all four. SpMV had 17 multi-key offers, all from a single PC per query. Neither the list nor the hash walk had multiple keys. The fixed stride and stencil had no legal offers. We keep each of these cases in the report. An empty choice set cannot demonstrate a ranking improvement.

These measurements replay recorded values from NoPF, with L2 misses as a proxy for need. They measure future byte-address agreement. Live execution adds publication delay, validation, changing history and memory pressure. [Candidate counts](key_counts.csv) · [Per fit](key_choices.csv) · [Means and deviations](key_summary.csv)

## How to read the evidence

We keep each measured instruction stream intact. Splitting a pointer chain into isolated addresses would remove the loads that supply the data and change the overlap between requests. The labels Fast, A, B, A+B and Mixed describe whole windows after measurement. The hardware never sees these labels.

The [run plan](methods.md#execution-matrix) combines 199 transfer runs with 56 archived graph runs. The [regular stream](methods.md#regular-stream) adds 28 runs. NoPF provides a separate reference for each window. The graph inputs have been studied before. The non-graph kernels test transfer beyond those programs.

The [address evidence](links.md) asks how often a recent value explains a demand miss and how much lead remains at its observed return. The [key comparison](methods.md#producer-key-comparison) asks whether B can choose a relation that repeats. Only the live gem5 comparisons measure the resulting IPC under contention.

[Window-level address counts](links.csv) · [Producer and consumer pairs](link_pairs.csv) · [Figure](links.png)
