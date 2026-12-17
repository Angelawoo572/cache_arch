# A neural policy for the next two tests

[Datapath](../schedule/path.pdf) · [Graph measurements](../groups/fixed_system.csv) · [Installed model hashes](../transfer/descriptors.csv) · [Generalization](../transfer/README.md) · [Retirement](../critical/README.md)

We use **one design across programs**. It keeps Stride and SPP active, runs two neural permission checks, and can generate addresses from local history or a returned value. The configuration name in the results is `root_broad`. All five training fits use the same architecture. We change the learned weights and their calibrated thresholds together.

![Fast, the two permission checks and the two address generators](../schedule/path.png)

## What changed?

In BC Kron a single array index serves two loads. Their requests usually need to start at different times. Blocking the index read can cost both opportunities. Relaxing the root cutoff improved BC IPC by **4.94%** relative to the original neural system, while CC Urand lost **0.92%**. The two effects are visible in the [paired differences](../groups/neural_vs_rules.csv). We kept the address generators and changed the price of a B grant.

The [calibration sweep](../dual/root_screen.csv) maximized the fraction of targets reached minus a price times the grant fraction, separately within each fit. The original price was 1/4. The low end of the grid, 1/64, reached 6,219 or 6,220 out of 6,220 early targets. The resulting integer cutoffs depend on the fit. A price is a training tradeoff, never a target fraction of traffic. [Calibration code](../../../analysis/dual_cutoff.py) · [Installation checks](../../../sim/transfer_trials.py)

These are development results. We already knew the later graph comparisons when we selected this architecture for the independent program and intervention studies. No new program supplies a threshold, a PC rule or training examples. The [pressure and scheduling experiments](../schedule/README.md) use the earlier cutoff for their own parent and do not change the installed policy.

### Why check early and later windows separately?

The [early comparison](early_rank.csv) uses fit 811 on the earlier checkpoints. In that slice the broader neural policy beat the matched-delay rules by 2.58% in geometric IPC with 4.05% less traffic. It won just three of eight windows. BC Kron gained 22.64%, BFS Kron gained 7.26% and SSSP Kron gained 9.32%. Removing BC reduced the suite change to −0.001%. CC Urand lost 6.01%. [Individual runs](early.csv) · [Per-load checks](early_audit.csv)

The later comparison below includes five fits and changes the outcome. The early rerun checks the already selected policy on a different part of the same programs. It cannot support a claim of consistent neural superiority. To reproduce it, use the [producer executable and environment](../producer/methods.md#reproduce-on-sacramento) and run `python sim/admission_trials.py --jobs 2`, followed by `python sim/admission_trials.py --audit`. The two additional rows in the ranking use the [previously measured early policies](../dual/early.csv).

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
| Internal rules at matched compute cost | +45.21% | +7.82% | 48.13% | 56.83% | 76.11% | +27.13% |
| Internal rules without neural work | +45.03% | +7.68% | 47.69% | 56.86% | 75.65% | +28.01% |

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

Accuracy counts useful first uses per issued packet. Timeliness counts useful first uses divided by useful plus late first uses. Both pool Fast and supplemental packets. Coverage uses the original NoPF demand miss cohort. [Definitions and per-fit data](../groups/neural_vs_rules.md) · [Window totals](../groups/fixed_system.csv)

### What do the neural decisions add?

![IPC against D32 and two internal rule implementations](ipc.png)

The comparison with D32 includes every design change. The internal control keeps the extra address paths and computation slots, opens both gates, replaces A's CNN with bin counts and uses minimum displacement for B. **The full neural policy was 0.32% ± 0.17 points slower and transferred 3.54% fewer bytes** than this control. It lost the suite-level IPC comparison in all five fits. For the original parent, replacing only A's learned decision with counts cost 0.11% IPC. That small comparison does not establish that every network is necessary. [Controlled comparisons](../groups/neural_vs_rules.md)

The second control removes the neural reservations. It reads A's counts in two cycles and uses geometry to select B's producer. The [audit](../producer/later_runs_audit.csv) verified zero neural MACs and reproduced the original neural parent for all eight windows. The full model gave up 0.196% IPC on average (SD 0.175 percentage points), with one suite win across five fits. It used 4.20% less traffic, gained 1.88 percentage points in accuracy and lost 0.19 points in coverage. The comparison depends on the rule timing assumptions. Its [capacity estimate](../producer/footprint.csv) removes the weight images while retaining the parent's queue, state and scratch capacity.

[Differences by window](paired.csv) · [Individual fits](paired_by_seed.csv) · [Full system measurements](../producer/comparison.csv) · [Calculation](../../../analysis/admission_report.py)

Across the [40 neural runs](permissions.csv), the local gate passed 1,874,620 of 14,852,843 decisions (12.62%). The root gate passed 71,145,925 of 71,316,469 (99.76%). The denominators differ and include reusable root decisions. Packet shares also depend on how many proposals each grant produces and how many survive the queues. The root score rarely vetoes a qualified read here. That observation motivates the [pressure test](../schedule/README.md).

The selected design recorded 96,328 full-queue events per suite against 86,785 for D32. BC alone contributed 81,576. The mean memory-controller read queue rose from 7.66 to 8.63 entries. L2 MSHR blocked cycles per 1,000 instructions fell from 1.23 to 0.61. Translation rejections rose from 37,014 to 612,929. These are separate bottlenecks. A full queue or a rejected translation need not correspond to a load that would have delayed retirement.

## What the next measurements test

* [Program transfer](../transfer/README.md) compares intact windows, including regular accesses and indirect workloads with returned values. The single-path controls remove the other path's work.
* [Load readiness](../critical/README.md) delays selected results in the O3 backend. Its outcome is the change in elapsed CPU cycles under the intervention.
* [Timing and pressure](../schedule/README.md) vary permission, lead, launch spacing and consumer priority on early windows. They diagnose the original parent independently.
