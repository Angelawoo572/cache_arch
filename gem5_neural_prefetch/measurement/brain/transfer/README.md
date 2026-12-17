# When does Fast need help?

[Experiment and commands](methods.md) · [Model hashes](descriptors.csv) · [Returned values and timing](links.md) · [Prediction hardware](../producer/methods.md)

A predictable sequence of addresses can still leave the CPU waiting. A dependent load can have a perfectly predictable address as soon as its producer returns, yet leave almost no time to bring the line in. This study asks where **Fast** helps on its own and where a learned path can start useful work earlier.

## What transfers beyond the original graphs?

[All figures](Whole-Windows.pdf) · [Measured IPC and counters](windows.csv) · [Individual fits](windows_by_seed.csv) · [192 executions](runs.csv) · [Checks](runs_audit.csv)

![Performance on intact windows relative to NoPF and Fast](performance.png)

Fast + B and full ML both beat Fast on all 40 graph pairs. On seven other programs full ML won 15 of 35 pairs, tied five and lost 15. Each row compares the same checkpoint and instruction count. The graph inputs were studied during development. We reserved the other programs for transfer measurement.

| Program | Fast IPC vs NoPF | Full ML IPC vs Fast | DRAM bytes per instruction vs Fast | Timely coverage, Fast → full |
|---|---:|---:|---:|---:|
| CSR gather | +34.28% | +39.32% | −0.23% | 5.79% → 47.28% |
| SpMV | +38.77% | +24.84% | −0.39% | 12.05% → 47.83% |
| Search tree | +0.21% | +2.00% | +20.65% | 0.28% → 7.52% |
| Shuffled list | −0.003% | −0.006% | +0.35% | 0.00% → 0.003% |
| Chained hash | −0.02% | −0.01% | +0.64% | 0.00% → 0.003% |
| Fixed stride | +0.001% | 0.00% | 0.00% | 0.00% → 0.00% |
| Jacobi stencil | +231.38% | −0.29% | −0.002% | 13.09% → 47.56% |

**The strongest transfer comes from reading a future index.** CSR and SpMV expose a regular stream of column numbers. In the [returned-value replay](links.md), a streaming source explained 93.15% and 83.33% of their original misses, respectively. Waiting for the actual index left almost no lead. In the shuffled list, the preceding value explained 499,999 of 500,000 misses but a streaming source explained none. B could start useful work on the numerical kernels much earlier than on the list.

**Higher coverage can coexist with lower IPC.** On the stencil, A added about 82,185 packets per fit, and B issued none. Timely coverage, accuracy and timeliness all rose. IPC declined in every fit. The [regular stream below](#a-regular-stream-with-a-measurable-fast-benefit) gives a second example at four rounds of work per load.

![Traffic, quality and computation for the full design](quality.png)

## What does A add once B is present?

![Paired effects of enabling each path under the same Fast baseline](paths_cnn.png)

Across eight graph windows, geometric IPC gains over Fast averaged **44.62% with B** and **44.75% with both**. Measured directly against Fast + B, adding A raised geometric IPC 0.0875% on average across fits. A helped in 16 of 40 pairs and hurt in 24. Adding B to Fast + A helped in 40 of 40 pairs. On the seven other programs the corresponding gains over Fast were 8.57% for Fast + B and 8.49% for both.

BFS Urand is the clearest example of complementary paths. A alone gained 6.90%, B alone gained 12.01% and both gained 15.32% over Fast. The improvement from adding A to B ranged from 2.42% to 3.52% across fits. In BFS Kron and SSSP Kron, adding A instead reduced IPC by 1.13% and 0.92% on average. B can compete with A for compute and issue slots. The marginal effect includes that contention.

The winner names describe the fastest observed configuration, with exact ties resolved in favor of simpler paths. They do not imply that a component is necessary. For example, a Fast label on a shuffled list says little about whether Fast improves over NoPF.

[Winners by program](routing.csv) · [Five fits](routing_by_seed.csv) · [Groups from the first fit and validation on the others](grouped.csv)

## A regular stream with a measurable Fast benefit

![Fixed-stride performance at four amounts of work between loads](regular.png)

Each access reads a new line. The stream keeps a 64-byte step while varying the checksum work between loads. Each row has its own 500K warm-up and 2M-instruction measurement. More work per load reduces the number of loads in a row. Only compare systems within a row.

| Rounds per load | Measured loads | Fast IPC vs NoPF | Full IPC vs Fast, mean ± SD | Worst fit vs Fast | Extra packets, mean | Timely coverage, Fast → full |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100,000 | +37.73% | +1.29% ± 0.41 | +0.95% | 59,252.4 | 0.001% → 6.44% |
| 4 | 35,714 | +163.94% | −1.04% ± 0.14 | −1.19% | 24,857.2 | 28.99% → 74.04% |
| 16 | 10,000 | +107.49% | 0.00% ± 0.00 | 0.00% | 8.0 | 97.98% → 97.98% |
| 64 | 2,577 | +30.10% | 0.00% ± 0.00 | 0.00% | 0 | 98.45% → 98.45% |

**64 rounds gives the cleanest Fast example.** All five fits left the cycle count unchanged and sent no extra packet. The Indicator still consumed 33,696 MACs per fit. At 16 rounds all five fits matched Fast's IPC. One fit sent 40 additional packets, while the other four sent none.

**Four rounds exposes a weakness.** All five fits slowed down. A sent the extra requests and B sent none. The core spent 12,953 additional cycles waiting for data at the ROB head, against 17,174 more cycles overall. The mean read queue grew by 3.54 entries while DRAM bytes per instruction barely changed (−0.015%). A request can alter memory scheduling without adding DRAM bytes. These counters alone cannot isolate the cause.

**One round shows why a strict deadline can miss a benefit.** Fast issued 186,259 requests and recorded only one timely use, with 98,516 late events. It still saved 1,129,639 cycles against NoPF. A late prefetch can start a transfer before the demand arrives. That explanation is consistent with these timings and needs a direct merge analysis to quantify.

[All 24 runs](regular_runs.csv) · [Per-fit scores](regular_results.csv) · [Per-load checks](regular_audit.csv) · [Source](../../../workloads/micro/stream_mix.c)

## What the processor can do

**Fast** runs Stride and SPP throughout the measurement. The full design, `root_broad`, adds two separate neural decisions. The Indicator can allow either path, both paths or neither. The same trained models and thresholds apply across inputs within each fit.

| Path | What it predicts | What it needs |
|---|---|---|
| **A** | A local cache line near an observed address | A spatial CNN reads the recent distance history for that load instruction. |
| **B** | A producer to read ahead and one or more dependent addresses | Cross-attention ranks plausible producers. A returned value and the learned address transforms give the consumer addresses. |

The hardware shares compute, translation and issue resources. A permission can still lead to no packet. A packet can arrive too late to count as timely yet reduce the remaining wait. We measure execution time alongside packet and load outcomes.

## Three comparisons

1. **Does Fast actually help?** Compare Fast with no prefetching (NoPF) on each input. A separate regular stream varies the work between consecutive line accesses. Check the mean and the worst of five ML fits against Fast at each rate. A tie with Fast says little when Fast itself barely changes IPC.
2. **What does each path add?** Run the same instruction window with Fast, Fast + A, Fast + B and the full design. Compare the full design with Fast + B for A's marginal effect and with Fast + A for B's.
3. **When does B have to choose between producers?** Replay the seven non-graph NoPF captures. Separate several observations of one producer instruction from competing instructions, then check whether the selected relation predicts a later consumer address.

## How often does B choose a producer that works again?

![Producer ambiguity by workload and future matches by fit](keys.png)

The [search tree](../../../workloads/micro/tree.c) offered B at least one candidate for 369,233 loads. Of those, 15,795 had two or more keys. Only **3,837** involved different producer instructions. On 3,788 of these offers, every candidate had a later trial and only some predicted a correct address.

Across the five fits, B answered an average of 3,603 of the 3,837 offers with competing producer instructions. Among answered offers, the selected relation matched a later byte address **58.14%** of the time on average. Requiring the later consumer to own an L2 miss reduced this rate to **51.95%**. Both percentages average the five per-fit rates.

The mean hides substantial variation. Seed 811 answered all 3,837 offers and matched 3,826 addresses (99.71%). Seed 1627 answered 3,761 and matched just 73 (1.94%). Both fits had the same candidate sets. The number of abstentions alone cannot explain this difference.

In CSR, only four offers had distinct producer PCs and the scorer declined all four. SpMV had 17 multi-key offers, all from a single PC per query. Neither the list nor the hash walk had multiple keys. The fixed stride and stencil had no legal offers. A single candidate leaves no ranking decision, although B can still abstain.

These measurements replay recorded values from NoPF, with L2 misses as a proxy for need. They measure future byte-address agreement. Live execution adds publication delay, validation, changing history and memory pressure. [Candidate counts](key_counts.csv) · [Per fit](key_choices.csv) · [Means and deviations](key_summary.csv)

## How to read the evidence

We keep each measured instruction stream intact. Splitting a pointer chain into isolated addresses would remove the loads that supply the data and change the overlap between requests. The labels Fast, A, B, A+B and Mixed describe whole windows after measurement. The hardware never sees these labels.

The [run plan](methods.md#execution-matrix) combines 192 transfer runs with 48 archived graph runs. The [regular stream](methods.md#regular-stream) adds 24 runs. NoPF provides a separate reference for each window. The graph inputs have been studied before. The non-graph kernels test transfer beyond those programs.

The [address evidence](links.md) asks how often a recent value explains a demand miss and how much lead remains at its observed return. The [key analysis](methods.md#producer-key-comparison) asks whether B can choose a relation that repeats. Only the live gem5 comparisons measure the resulting IPC under contention.

[Window-level address counts](links.csv) · [Producer and consumer pairs](link_pairs.csv) · [Figure](links.png)
