# How much can A add beyond Fast and B?

[Why a different A may help](redesign.md) · [Design](architecture.png) · [Methods and reproduction](methods.md) · [Per-fit runs](admission_live.csv) · [Means and SD](admission_effects.csv) · [Fresh tree](confirm_effects.csv) · [Online data path](../../../sim/np_ext/brain_path.hh)

A uses two sources of addresses. The first jumps down a previously observed chain. The second reads a pointer from a returning cache line. On the three large repeated walks, adding this A to Fast+B raised IPC by **1.01% to 2.02%**. On the tree generated after both choices were fixed, the gain was **0.49%**. On first traversals A found no additional timely loads. The extra scoring work and late requests are expensive relative to the IPC increase.

## What changed in gem5?

All changes below are arithmetic means of paired percentages over five fits. “Previous A” is the [unweighted temporal A](../paths/README.md). The last column reports the difference in timely loads from Fast+B, restricted to NoPF misses. Only the final row was generated after the second selection. A single prefetch can affect several loads.

| Input | Previous A vs Fast+B | Revised A vs Fast+B | Revised system vs Fast | Revised vs previous A | Net timely loads |
|---|---:|---:|---:|---:|---:|
| List 65,536 | +1.320% | +2.023% | +4.307% | +0.694% | +8,130 |
| List 98,304 | +0.932% | +1.375% | +2.351% | +0.439% | +5,410 |
| List 131,072 | +0.687% | +1.014% | +1.476% | +0.325% | +3,998 |
| List 24,576, cache-resident | +1.354% | +1.831% | +3.846% | +0.470% | +14,878 |
| First walk | 0 | +0.011% | +0.006% | +0.011% | 0 |
| Second first walk | 0 | +0.016% | +0.009% | +0.016% | 0 |
| Tree 1,048,576 | +0.043% | +0.395% | +2.468% | +0.352% | +368 |
| Tree 524,288 | +0.051% | +0.484% | +1.664% | +0.433% | +385 |
| Hash | +0.010% | +0.034% | −0.024% | +0.024% | +7 |
| Deeper hash | +0.463% | +0.617% | −0.350% | +0.153% | +1,214 |
| CSR gather | 0 | 0 | +39.536% | 0 | 0 |
| Stride | 0 | 0 | 0 | 0 | 0 |
| Separate tree 786,432 | +0.150% | +0.494% | +1.778% | +0.343% | +330 |

![IPC against two baselines and DRAM change on the twelve development inputs](admission.png)

The revised policy beats the previous A in all five fits on each of the ten pointer inputs. On CSR and stride the two versions issue no A packets and have identical elapsed times. Both hash inputs still fall short of Fast alone. On the [separate tree](confirm_live.csv) the IPC change over Fast+B was +0.494% with a fit SD of 0.012 percentage points. DRAM bytes per instruction rose 0.761% relative to the previous A. This is one new instance of the same search code.

## Why drop the ROB weight?

We kept the older [paired intervention](../paths/delay_summary.csv) separate from training. On the 98,304-node list, the first load in a cache line reads a key, and the next load supplies the pointer for the following iteration. The key can occupy the head of the reorder buffer while both wait for one fill. The pointer is ready by the time it reaches the head. Across the same visits in Fast+B, the keys account for 1.60 million pending cycles and the pointers account for zero. Delaying just those key results in the previous timing A cost zero elapsed cycles on average. Delaying just their partner pointers cost **1.48 million**.

The positive label still says whether a proposed hop could cover a residual demand in time. [ROB weighting](rob_previous.csv) gives a larger loss to mistakes on positive labels with a long observed wait under Fast. It changes the learned parameters through the training gradient and changes the gate calibration objective. Gate A uses the largest such weight among the targets. Neither B nor its gate used that training change. On fifty matched runs, the weighted policy won nine, lost seventeen and tied twenty-four. The selected gate width also differed. We retained ordinary timing training for A and recorded ROB wait only as a measurement. This result leaves open the possibility of a different dependency-based learning objective.

## Which addresses are still missing?

A useful distinction on a pointer chain is knowing **where a pointer will be** versus knowing **its value early**. A repeated walk has both. On a new node, the position of the next pointer may be obvious but its value is unavailable until data returns. In a search tree, the left and right fields can both be real pointers. A key comparison selects one.

![Remaining targets by source visit and accuracy of the previous traversal](opportunity.png)

* On the original search tree, [75,263 loads](link_opportunity.csv) were NoPF misses still late or missed under Fast and not timely under Fast+B for fit 811. For 71,754, a word in the preceding visit matched the destination address. In 48,537 cases that source line had never appeared earlier in the measured window. Even an unlimited log of prior linked paths matched just 54% of eligible first successors and 10.8% of fourth successors.
* On the original first walk, **all 499,980** linked residual loads came from first visits. There was no previously traversed path to retrieve. [Median lead](link_timing.csv) from the pointer data reaching the CPU to the next demand was zero cycles on the list and one on the tree. A prediction must start upstream or exploit recurrence.
* Even given the true next pointer, a 64-entry table of recently retired page mappings [finds only 1,929 of 499,979 targets](pages.csv) on the first walk. Expanding to 256 entries reaches just 7,539. The estimate is limited to the measured window and uses an idealized table. It does not change the simulated TLB.

## What changed in A?

![Two address sources in A, the existing Fast and B paths, and their shared resources](architecture.png)

On a miss at P in a chain P → Q → R → S → T → U, the existing temporal memory can propose R through U using an earlier traversal. The new table records which word in similar nodes actually named the next visited address. Its 8 → 2 → 1 network scores each observed field at the miss. On a returning cache line, A can read that word directly and propose the next address. The model never sees a future return value. A demand can start one step. If a previous jump got far enough ahead, A can follow up to 16 more single-pointer responses, stopping at a fork. Fast still runs Stride and SPP. B keeps its independent permission model and producer-to-consumer attention.

An ordinary return has little lead, so the final policy cancels its field proposal at a DTLB miss. A continuation launched from an earlier temporal jump can still wait for translation. The extra logic consumes an estimated 683 bytes above the previous A, including the admission bits. This gives 8,525 bytes for A and 41,525 bytes above Fast for the combined design. The field MLP consumes 18 MACs per field on the shared 32 lanes. We model seven cycles to look up and score before contention, and charge packet delay, extraction, translation and issue. [Hardware details and limitations](methods.md#storage-and-latency) include the unmodeled cost of routing fields from the LLC.

## How the first version failed

On short training prefixes, [a two-field design](selection.csv) improved tree IPC by 3.28% over the previous A. On the two test trees, [that policy](effects.csv) lost 4.86% and 4.68% **relative to Fast+B**. DRAM bytes per instruction rose 73.76% and 69.95% relative to the previous A. The original tree gained 326 net timely loads relative to Fast+B, yet loads that stayed late or missed on both sides accumulated another 1.08 million pending cycles. Measuring newly timely loads alone would miss the regression.

Repeating the comparison on longer **training** windows exposed the same problem. The full-window [admission sweep](admission_selection.csv) retained the two field candidates and gave up on a late translation. The tree went from −3.71% to +0.43% relative to the previous A. Rejecting every ambiguous history retained no tree speedup. We selected the best geometric mean on the three training windows. The follow-up reuses the twelve development inputs and reports a new, separately generated tree as a check.

[First version figure](runtime.png) · [First version per fit](live.csv) · [Training and validation](methods.md)

## Cost of the extra lead

On the 98,304-node list the new A saved **2,071,287 elapsed cycles** relative to Fast+B. We see 5,642 newly timely loads and 232 lost. Among matched loads that still missed or were late in both runs, aggregate waiting at the ROB head fell by 497,229 cycles. That group changed even though neither side got a timely prefetch credit. This is a paired observation. Its wait difference is not an independent measurement of the causal benefit.

| 98,304 nodes, mean of five fits | Fast+B | With previous A | With revised A |
|---|---:|---:|---:|
| IPC change vs Fast+B | 0 | +0.932% | +1.375% |
| Elapsed cycles saved | 0 | 1,409,459 | 2,071,287 |
| Net timely loads | 0 | 5,068 | 5,410 |
| Timely coverage of NoPF misses | 0.659% | 1.673% | 1.741% |
| Useful packets per issued packet | 8.83% | 19.70% | 13.74% |
| Timely share among useful or late uses | 100% | 98.28% | 29.61% |
| Late uses | 0 | 147 | 20,699 |
| Controller read queue | 1.05 | 1.07 | 1.07 |
| DRAM bytes per instruction vs Fast+B | 0 | −0.015% | −0.017% |
| Translation lookups that missed | 19,699 | 24,675 | 491,162 |
| Shared MACs per retired load | 0.749 | 0.924 | 9.924 |

The additional 661,828 saved cycles over the previous A come with many late uses. The admission rule cancels an average of 463,845 translation misses in this window. It saves downstream work, but the field scorer and DTLB lookup already ran. All three executions have zero full-issuer events and zero blocked MSHR cycles at L2 and L3 on this input. Traffic, coverage and timeliness use different denominators. A late prefetch can shorten a wait without earning a timely hit. A 100% timely share on Fast+B coexists with less than 1% coverage.

## What remains unresolved?

* The two first walks gained **zero** timely loads. They increased IPC by only 0.011% and 0.016% over Fast+B. On the original first walk the 1,922 packets from A all arrived late. Fetching a previously unknown, scattered successor far enough ahead remains open.
* The [field MLP](field_compact.csv) accepts essentially all proposed fields in calibration. It does not establish learned left versus right selection. The evidence supports exploiting an earlier line response and distinguishing the timing of a direct lookup from a temporal jump. It cannot separate the neural score's contribution from those changes.
* Before spending more on a scoring network, measure whether repeated, identical histories can reuse an earlier integer decision. The input for that experiment is already available online. It could avoid rescoring the same layout every visit. It would still need a separate solution for a cold pointer whose value has not returned.
* The speedups apply to 2-million-instruction execution windows. Earlier graph, SpMV and IMP comparisons use other versions of A. They do not establish how this A performs across those suites.
