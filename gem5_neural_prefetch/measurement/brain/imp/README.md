# What does the neural prefetcher add beyond IMP?

[All figures](IMP.pdf) · [IMP implementation and early sweep](methods.md) · [Neural design](../admission/README.md) · [Window selection](../transfer/methods.md)

**The full neural system raised graph IPC by 23.04% relative to Fast + IMP with a 96-entry training queue.** All eight windows improved for all five neural fits. It also sent 18.81% more DRAM bytes per instruction. On seven non-graph kernels, the mean improvement was 1.94%. The clearest transfer was to CSR gather.

Both systems keep Fast (Stride and SPP) active. Both can read a future element and use its returned value to compute dependent addresses. We implemented a [full-line version of IMP](methods.md) for our gem5 system with the same L2 destination, eight output slots and packet limits as the neural system. The [original IMP design](https://people.csail.mit.edu/devadas/pubs/imp.pdf) already covers multiple uses of one index and a second level of indirection. The estimates below apply to this integration and its training timing. They do not isolate the contribution of attention.

## Two sizes of the training queue

![IPC against Fast and direct comparison with both IMP queues](training_fifo.png)

An IMP update records what a committed load returned and whether it missed in L1. The detector accepts one update per cycle. When many loads retire together, it can lose the examples needed to learn a relation. On the eight graph windows, **6,214,992 updates were dropped with eight slots and 14,026 with 96**. A separate missing-tag count fell from 925,419 to 857,219. Even with the deeper queue, some retired loads have no matching demand observation.

We selected a maximum lead of 16 elements on [eight early windows at five distances](early.csv) using the eight-entry training queue. We kept that lead for both queue sizes. We added the 96-entry check after seeing drops on CSR. It gives IMP one training slot per load queue entry in the core. In both configurations the output queue holds eight requests. The settings apply to the entire suite.

| Measured windows | Fast + IMP (8) vs Fast | Fast + IMP (96) vs Fast | Full ML vs Fast | Full ML vs IMP (8) | Full ML vs IMP (96) |
|---|---:|---:|---:|---:|---:|
| Eight graph windows | +11.15% | +17.64% | +44.75% | +30.23% | **+23.04%** |
| Seven other kernels | +4.81% | +6.42% | +8.49% | +3.51% | **+1.94%** |
| All 15 windows | +8.14% | +12.27% | +26.52% | +17.00% | **+12.70%** |

IMP (8) and IMP (96) in every comparison include Fast. We compute the geometric mean of per-window IPC ratios within each neural fit, then average across five fits. Against IMP (96) the graph gain ranged from 22.75% to 23.31% with a sample standard deviation of 0.22 percentage points. This measures training variation on the same workloads. The 40 comparisons share eight deterministic IMP runs.

**PageRank is sensitive to the queue.** In Urand, the deeper FIFO raised IMP's IPC by 27.76%, shrinking the full system's lead from 30.79% to 2.37%. The remaining lead on PageRank Kron was 4.32%. In BC Kron and both CC windows, changing the queue moved IMP IPC by less than 0.15%. We use the 96-entry configuration below.

[Queue comparison](buffer.csv) · [Eight-slot results](suites.csv) · [96-slot results](wide_suites.csv) · [Each fit](wide_suites_by_seed.csv)

## Where do the cycles change?

![Net timely coverage, head-of-ROB stalls and CPU cycles against IMP with 96 training slots](stalls.png)

**BC Kron gained 48,269 timely loads and saved 36.89 million elapsed cycles. PageRank Urand gained 429,068 and saved 1.37 million cycles.** Both windows contain 20 million measured instructions. Coverage weights every original miss equally. A load near the ROB head can prevent retirement while the core overlaps the service of other loads.

In BC, the [same index](../dual/README.md) feeds two consumers with different address transforms. The first uses every measured field. The second uses about 19.5% of them. Load counts below refer to original L2 misses with a timely outcome. Pending cycles count all dynamic instances of that PC. The table averages the five fits.

| BC Kron site | IMP timely | ML timely | IMP pending, M cycles | ML pending, M cycles | Fewer pending, M cycles |
|---|---:|---:|---:|---:|---:|
| Index `0x4043e1` | 15,822 | 12,137 | 1.06 | 0.70 | +0.35 |
| First use `0x4043e9` | 222,973 | 107,150 | 2.82 | 19.92 | −17.10 |
| Conditional use `0x4043ca` | 69 | 167,445 | 75.69 | 17.82 | **+57.88** |

**The conditional use is where the systems diverge.** In all five fits its stall count fell and the first use's stall count rose. In this BC window, the IMP detector proposed two ways together only 101 times in 3,230,902 offers. IMP issued 1.02 million child packets. Full ML issued 2.23 million and increased DRAM bytes per instruction by 59.62%. The frequency of two-way proposals and the difference in traffic both matter when interpreting the IPC result.

Across the eight graph windows, full ML reduced waiting for data at the ROB head by **85.53 million cycles** and elapsed time by **82.54 million cycles**. Newly timely loads account for 91.67 million fewer pending cycles. Loads that lost timely coverage add back 17.87 million. The remaining loads account for 11.73 million fewer. These totals describe the observed executions. A separate [delay experiment against Fast](../critical/README.md) tests how changing the availability of a value affects execution.

[Per-instruction comparison](wide_sites.csv) · [All fits](wide_sites_by_seed.csv) · [Window totals](wide_windows.csv)

## What transfers to other programs?

Full ML improved IPC over IMP (96) on CSR gather (+9.96%), SpMV (+2.29%) and search tree (+2.00%). The stride kernel tied. The shuffled list and chained hash lost about 0.01% each, and Jacobi stencil lost 0.29%. All five fits followed this pattern. CSR and SpMV used slightly less DRAM traffic than IMP. Search tree used 20.65% more.

In the [returned-value measurements](../transfer/links.md), CSR and SpMV had predictable index streams. A linked list also has a strong relation between the returned pointer and the next address, but the processor must wait for that pointer to arrive. Both systems struggled to get ahead of this walk.

## What does the higher IPC cost?

![Packet quality and original miss coverage with the deeper training FIFO](wide_quality_imp16.png)

| Graph measurements | Fast | Fast + IMP (96) | Fast + B | Full ML |
|---|---:|---:|---:|---:|
| IPC relative to Fast | Reference | +17.64% | +44.62% | +44.75% |
| DRAM bytes per instruction relative to Fast | Reference | +6.95% | +23.50% | +27.07% |
| Packet accuracy | 41.71% | 54.18% | 50.42% | 49.58% |
| Timely coverage of original L2 misses | 8.65% | 46.20% | 56.41% | 56.66% |
| Packet timeliness | 95.70% | 71.85% | 76.25% | 76.40% |
| Supplemental issues, millions | 0 | 6.84 | 9.76 | 10.14 |
| Mean controller read queue | 4.93 | 6.05 | 8.40 | 8.62 |
| L2 MSHR blocked cycles per 1,000 instructions | 0.000 | 0.012 | 0.605 | 0.610 |
| Supplemental issuer full events | 0 | 2,247 | 96,547 | 96,328 |
| Translation requests rejected | 0 | 145,613 | 601,076 | 612,929 |
| Translation faults on speculative requests | 0 | 0 | 18,772 | 15,468 |

Accuracy counts useful first uses per issued packet. Timeliness divides useful first uses by useful first uses plus late merges. Coverage uses the 7,895,041 original L2 misses in the NoPF runs. The three percentages pool counts over the graph windows for each fit. Controller and MSHR figures average the window measurements. Counts are per eight windows, rounded after averaging over fits.

Relative to IMP (96), full ML gained 1,515,382 timely loads and lost 689,414, a net gain of 825,969 per fit after rounding. More coverage came with lower packet accuracy. BC alone contributed about 81,576 of the full system's 96,328 issuer-full events. [Each window](wide_windows.csv) · [Each fit and window](wide_windows_by_seed.csv)

The estimated packed state above Fast is 10,550 bytes for IMP (8), 12,884 for IMP (96) and 33,163 for full ML. The [common issuer and state estimates](methods.md#storage-and-timing) include translation, packet and traversal state. The [neural timing model](../admission/README.md#what-runs-in-the-processor) shares 32 byte MAC lanes and charges computation and queueing. These systems have different storage and compute costs. Neither estimate includes a physical area or power model.

**B carries most of the graph improvement.** With its gate and no A, B gained 22.93% over IMP (96). The full system gained 23.04%. In the [direct A comparison](../transfer/README.md) adding A to B helped in 16 of 40 pairs. BFS Urand improved across all five fits, by 2.96% on average. The evidence supports the complete system's performance and a narrower role for A. It leaves open how much of B's advantage comes from its learned selection, address transforms, timing and greater traffic.

## Measurement records

* The [run driver](../../../sim/imp_trials.py) produced 40 early, 15 evaluation and 15 queue sensitivity runs. The CSR pilot is one of the 15 evaluation runs. We reused the neural and Fast runs from the [same checkpoints](../transfer/methods.md).
* The [analysis](../../../analysis/imp_results.py) checks retired loads by ordinal, PC and byte address. [Eight-slot runs](runs.csv) · [Checks](runs_audit.csv) · [Windows](windows.csv) · [Window fits](windows_by_seed.csv) · [Suite fits](suites_by_seed.csv)
* The [buffer comparison](../../../analysis/imp_buffer.py) checks matching inputs, detector distance and output limits. [96-slot runs](buffer_runs.csv) · [Queue checks](buffer_audit.csv) · [Full outcome checks](wide_runs_audit.csv)
* The [load-site analysis](../../../analysis/imp_sites.py) checks that all PC totals reproduce the paired window differences. [Eight-slot PCs](sites.csv) · [Each fit](sites_by_seed.csv) · [96-slot PCs](wide_sites.csv) · [Each fit](wide_sites_by_seed.csv)
