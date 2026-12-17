# How the B cutoff changes the neural prefetcher

[Datapath](../schedule/path.pdf) · [Graph measurements](../producer/comparison_dual.csv) · [Installed model hashes](../transfer/descriptors.csv) · [Generalization](../transfer/README.md) · [Retirement](../critical/README.md)

We use **one design across programs**. It keeps Stride and SPP active, runs two neural permission checks, and can generate addresses from local history or a returned value. The configuration name in the results is `root_broad`. All five training fits use the same architecture. We change the learned weights and their calibrated thresholds together.

![Fast, the two permission checks and the two address generators](../schedule/path.png)

## Why does one Indicator use two MLPs?

The [first joint Indicator](../README.md) used one 12 → 8 → 6 network for both paths. Its joint output could suppress A when B qualified. That version granted both paths zero times in its long runs. The [later design](../routing/methods.md#what-the-indicator-predicts) gives each path a separate decision.

* **A asks whether this load has a useful local pattern.** Its 12 → 8 → 1 network sees the current need and lateness, recent Stride, SPP and B feedback, and how concentrated the useful distances are. Its training positives require a timely local prediction on a gap left by both Fast and a run with B active and A's packets suppressed.
* **B asks whether a future producer value is worth fetching.** A shared index in BC can unlock two different lines. B uses the larger recent gap count of the two consumers. It reuses the original 12 → 8 → 6 model and takes its B score. The simulator still pays for all six outputs. The local network supplies A's decision, and the reuse lifetime is fixed.

[On a shared trigger](../../../sim/np_ext/brain_path.hh), the processor resolves B first. It can launch the index read while A's score is pending. The networks share 32 MAC lanes. An isolated fresh score takes seven cycles for A and eight for B, before lookup and queueing. If a matching B permission was already published, a returning load can reuse it without another inference.

| Across eight graph windows and five fits | [Original cutoff](permissions_original.csv) | [Broader B cutoff](permissions.csv) |
|---|---:|---:|
| B permission rate among eligible B decisions | 88.39% | 99.76% |
| Both paths eligible | 1,758,106 | 1,629,324 |
| Both paths granted | 419,917 | 500,108 |
| Fresh B evaluations | 14,098,790 | 14,007,209 |
| Reused B decisions | 57,046,534 | 57,309,242 |

The +6.76% and +7.47% IPC results against D32 both use this split Indicator. Only the root cutoff changed. Reuse accounted for 80.36% of B decisions with the broader cutoff. Permission starts address generation. Translation, duplicate filtering and the issuer still determine which lines reach memory. These measurements leave open how much the B permission network contributes on its own.

## What changed?

In BC Kron a single array index serves two loads. Their requests usually need to start at different times. Blocking the index read can cost both opportunities. Relaxing the root cutoff improved BC IPC by **4.94%** relative to the original neural system, while CC Urand lost **0.92%**. The two effects are visible in the [paired differences](paired.csv). We kept the address generators and changed the price of a B grant.

The [calibration sweep](../dual/root_screen.csv) maximized the fraction of targets reached minus a price times the grant fraction, separately within each fit. The original price was 1/4. The low end of the grid, 1/64, reached 6,219 or 6,220 out of 6,220 early targets. The resulting integer cutoffs depend on the fit. A price is a training tradeoff, never a target fraction of traffic. [Calibration code](../../../analysis/dual_cutoff.py) · [Installation checks](../../../sim/transfer_trials.py)

These are development results. We already knew the later graph comparisons when we selected this architecture for the independent program and intervention studies. We use the same trained weights and thresholds for each new program. The [pressure and scheduling experiments](../schedule/README.md) use the earlier cutoff for their own parent and do not change the installed policy.

### Why check early and later windows separately?

The [early comparison](early_vs_original.csv) matches the broader cutoff to the [original neural cutoff](../dual/early.csv) at the same checkpoints using fit 811. The broader cutoff raised geometric mean IPC by **6.59%** and DRAM bytes per 1,000 instructions by **0.42%**. Four of eight windows gained. BC Kron gained 49.04% and SSSP Kron gained 10.25%. These two windows account for much of the early result. [Individual runs](early.csv) · [Per-load checks](early_audit.csv)

The early check uses the archived producer build for the broader cutoff and the decoder build for the original cutoff. The later five-fit comparison pairs the decoder build with the [original observer build](../groups/head_audit.csv). The [decoder audit](../dual/later_audit.csv) includes a replay of the original cutoff for fit 811 on all eight later windows. The replay checks timing and event hashes across builds. The other four fits have no such replay.

To repeat the early runs, use the [producer executable and environment](../producer/methods.md#reproduce-on-sacramento), then run `python sim/admission_trials.py --jobs 2` and `python sim/admission_trials.py --audit`. The [report](../../../analysis/admission_report.py) matches run manifests, fit, warm-up, instruction and load counts before computing paired changes.

## What runs in the processor?

| Stage | Online decision | State and cost |
|---|---|---|
| Fast | Stride at L1 and SPP at L2 continue on their own events. | Both compete with the extra paths for packet handoffs. |
| Indicator for A | A 12 → 8 → 1 MLP estimates when local history can help. | 104 MACs per fresh evaluation. A declined event can still supply an observation. |
| A | A five-tap spatial CNN ranks eight bins of four lines ahead. Select up to four lines while skipping the last four recorded predictions. | 43 MACs per invocation. With an idle local gate the address is ready after 20 cycles, before translation and handoff. |
| B relation discovery | Single-head cross-attention scores up to eight prior producers and a null option. Validate the chosen transform on later observations before publishing it. | Four dimensions, 72–324 MACs and 4–12 isolated scoring cycles for one to eight keys. A confirmed single match can reuse its relation. |
| Indicator for B | A 12 → 8 → 6 MLP supplies the root permission score. Two consumers can contribute evidence for a shared read. | 144 MACs for a fresh evaluation. A matching tagged decision lasts up to 1,024 cycles. A completion can use an earlier grant. |
| B address generation | Read a future producer field, then apply up to two verified transforms to the actual returned value. | Direct, scaled and bitmap leads are 8, 32 and 2 producer strides. The scaled lead of 32 counts producer occurrences, independently of queue capacity. |
| Shared resources | Translate and filter learned requests, placing accepted lines in L2. | 32 shared byte MAC lanes, eight output slots, one learned launch per four cycles and two packet handoffs per 16 cycles across paths. |

The weights stay constant. At retirement the hardware updates recent misses, late arrivals, timely uses and spatial evidence. A keeps up to 16 prior anchors per active load in 32 entries. Its counters decay and use the original mixed feedback. B revises producer strides and verifies links using actual values. The PC and distance histories publish after three cycles. A trigger can read only older published state. The model charges queueing and translation in gem5. The **33,163 B** above Fast are a packed capacity estimate including tables, queues and inference state. The estimate excludes ports, wiring, physical timing closure and energy. [Detailed state](../routing/methods.md) · [Compute costs](../producer/cost.csv) · [Capacity](../producer/footprint_dual.csv)

## What the graph measurements support

Each window has 5M warm-up and 20M measured instructions. IPC and DRAM changes use a geometric mean over the eight windows within each fit, then an arithmetic mean over fits. The reported deviations describe seed variation. The eight windows cover five graph algorithms.

| System | IPC vs Fast | IPC vs D32 | Accuracy | Timely coverage | Timeliness | DRAM bytes per kinst vs D32 |
|---|---:|---:|---:|---:|---:|---:|
| Fast | — | −25.76% | 41.71% | 8.65% | 95.70% | −3.49% |
| Conventional D32 | +34.69% | — | 61.14% | 60.83% | 84.67% | — |
| Original neural cutoff | +43.79% | +6.76% | 49.68% | 56.46% | 76.68% | +21.97% |
| **Selected neural cutoff** | **+44.75%** | **+7.47%** | **49.58%** | **56.66%** | **76.40%** | **+22.63%** |

The selected system's IPC change against D32 was **+7.47% ± 0.19 percentage points**. Six windows gained. BC Kron lost 9.66% and PageRank Kron lost 1.05%. D32 covers more of the original misses and transfers fewer bytes. The learned design made 3,860,726 additional loads timely relative to Fast and lost 70,123, leaving 3,790,603 net on average. D32 gained 4,119,257 net. These counts sum over windows within a fit.

| IPC change for the selected design | vs Fast | vs D32 | vs original cutoff |
|---|---:|---:|---:|
| BFS Kron | +9.47% | +8.88% | −0.47% |
| BFS Urand | +15.32% | +14.44% | +0.01% |
| CC Kron | +59.38% | +20.17% | +0.00% |
| CC Urand | +44.07% | +18.40% | −0.92% |
| PageRank Kron | +40.58% | −1.05% | +0.25% |
| PageRank Urand | +50.42% | +6.64% | +0.09% |
| BC Kron | +84.92% | −9.66% | +4.94% |
| SSSP Kron | +70.03% | +5.28% | +1.56% |

Accuracy counts useful first uses per issued packet. Timeliness counts useful first uses divided by useful plus late first uses. Both pool Fast and supplemental packets. Coverage uses the original NoPF demand miss cohort. [Definitions](../producer/methods.md#cross-study-ledger) · [Per-fit data](../producer/comparison_by_seed_dual.csv) · [Window totals](../producer/comparison_dual.csv)

### Where does the broader B cutoff help?

![IPC change relative to Fast, D32 and the original neural cutoff](ipc.png)

The comparison with D32 includes differences in the whole prefetcher. The right panel compares B's two cutoffs with the same neural architecture. All five fits gained IPC across the suite. The mean gain was **0.67% ± 0.30 percentage points** for **0.54%** more DRAM bytes per 1,000 instructions. Per fit, the broader cutoff added an average of 15,719 net timely loads and reduced elapsed time by 2.58 million CPU cycles across the eight windows. BC Kron contributed the largest percentage gain. The effect varied by program.

[Differences by window](paired.csv) · [Individual fits](paired_by_seed.csv) · [Full system measurements](../producer/comparison_dual.csv) · [Calculation](../../../analysis/admission_report.py)

Across the [40 neural runs](permissions.csv), the local gate passed 1,874,620 of 14,852,843 decisions (12.62%). The root gate passed 71,145,925 of 71,316,469 (99.76%). The denominators differ and include reusable root decisions. Packet shares also depend on how many proposals each grant produces and how many survive the queues. The root score rarely vetoes a qualified read here. That observation motivates the [pressure test](../schedule/README.md).

The selected design recorded 96,328 full-queue events per suite against 86,785 for D32. BC alone contributed 81,576. The mean memory-controller read queue rose from 7.66 to 8.63 entries. L2 MSHR blocked cycles per 1,000 instructions fell from 1.23 to 0.61. Translation rejections rose from 37,014 to 612,929. These are separate bottlenecks. A full queue or a rejected translation need not correspond to a load that would have delayed retirement.

## What the next measurements test

* [Program transfer](../transfer/README.md) compares intact windows, including regular accesses and indirect workloads with returned values. The single-path controls remove the other path's work.
* [Load readiness](../critical/README.md) delays selected results in the O3 backend. Its outcome is the change in elapsed CPU cycles under the intervention.
* [Timing and pressure](../schedule/README.md) vary permission, lead, launch spacing and consumer priority on early windows. They diagnose the original parent independently.
