# When does Fast need help?

[Experiment and commands](methods.md) · [Model hashes](descriptors.csv) · [Returned values and timing](links.md) · [Prediction hardware](../producer/methods.md)

A predictable sequence of addresses can still leave the CPU waiting. A dependent load can have a perfectly predictable address as soon as its producer returns, yet leave almost no time to bring the line in. This study asks where **Fast** helps on its own and where a learned path can start useful work earlier.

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

## How to read the evidence

We keep each measured instruction stream intact. Splitting a pointer chain into isolated addresses would remove the loads that supply the data and change the overlap between requests. The labels Fast, A, B, A+B and Mixed describe whole windows after measurement. The hardware never sees these labels.

The [run plan](methods.md#execution-matrix) combines 199 transfer runs with 56 archived graph runs. The [regular stream](methods.md#regular-stream) adds 28 runs. NoPF provides a separate reference for each window. The graph inputs have been studied before. The non-graph kernels test transfer beyond those programs.

The [address evidence](links.md) asks how often a recent value explains a demand miss and how much lead remains at its observed return. The [key comparison](methods.md#producer-key-comparison) asks whether B can choose a relation that repeats. Only the live gem5 comparisons measure the resulting IPC under contention.

[Window-level address counts](links.csv) · [Producer and consumer pairs](link_pairs.csv) · [Figure](links.png)
