# Which part of A should use a neural network?

The [follow-up](../compact/README.md) replaces this study's 32 KiB directory, measures the [lead gate](../lead_probe/README.md) and evaluates the complete system on 35 inputs.

[Methods and commands](methods.md) · [All 21 inputs](../query/joint_pairs.csv) · [Gate and scorer experiment](../query/joint_four_pairs.csv) · [Tree results](results.csv) · [Storage](hardware.csv)

**Use the revised lead gate and the small field MLP for the next comparison.** Keep B and Gate B as they are. A gets most of its new benefit when it can read an upcoming search key and begin walking while the processor is busy with an earlier query. When the key first appears in a register, A needs a different way to get ahead. The second experiment measures how much it can gain by remembering an entry point partway down a search tree.

![Matched IPC by workload for five complete designs](families.png)

In the [workload comparison](families.csv), the revised gate and field MLP increased geometric mean IPC by **30.56% over Fast**. Enabling the comparison walk on every input brought this to **30.80%**. The latter has the highest measured IPC of the systems tested across all 21 inputs, at an additional 34.2 KiB of state. The two systems are useful at different storage budgets.

The [extension test](transfer_live.csv) used the same comparison policy on every workload. Relative to the revised pair, it won all 20 tree comparisons and tied all 85 others in cycles, with no change in packet counts, timely outcomes or DRAM traffic on those 85 runs. The [chained hash](../../../workloads/micro/hash.c) inputs still produced 46,865 and 166,747 observed pointer transitions per fit. They did not provide two different fields governed by an ordered comparison. No extra walk or neural update launched there. Idle detector energy is unmeasured.

Over all 21 inputs the [full system](transfer.csv) gained **0.183% IPC** over the revised pair at the cost of raising inference demand from 13.43 to 15.78 MACs per committed load. Packet accuracy was 38.49%, first-use timeliness 50.68%, and timely coverage 13.99%. Pooled DRAM bytes per instruction were 2.02% above Fast. All three rates describe the combined system, including the conventional prefetchers. Several inputs share code. This workload mix does not estimate the average speedup on arbitrary applications.

## Why did the earlier 21-input run use cross-attention?

The [first broad run](../query/README.md) extended the single-head cross-attention configuration used to select the walk geometry. The six-selector comparison covered four branching inputs. The revised gate was also tested with cross-attention. The original 21-input experiment therefore left the strongest combination unmeasured. We paired the existing revised gate and MLP weights at each of five seeds and completed 105 additional gem5 executions. The choice of pairing was informed by the first results. This is a follow-up on the same input suite.

### Change one thing at a time

![Two gates and two field selectors](../query/joint_factorial.png)

Fast runs Stride and SPP. The reference called **previous A** includes Fast, B and the earlier temporal A. Gate A here denotes the lead gate for the future-key trigger. The previous jump mechanism retains its own trigger. The [124-row comparison](../query/joint_four_live.csv) includes all four combinations, the previous A, Fast+B and Fast.

| Four branching inputs | IPC / previous A | Fit SD, pp | Packet accuracy | Timeliness | Timely coverage | MACs/load |
|---|---:|---:|---:|---:|---:|---:|
| Original gate + cross-attention | 1.811× | 33.86 | 93.75% | 97.60% | 62.72% | 44.39 |
| Original gate + field MLP | 2.331× | 80.86 | 93.18% | 96.59% | 73.74% | 37.79 |
| Revised gate + cross-attention | 2.050× | 0.81 | **94.57%** | **98.27%** | 66.68% | 47.32 |
| Revised gate + field MLP | **3.077×** | 1.26 | 93.59% | 96.75% | **81.90%** | 42.54 |

With the revised gate fixed, the field MLP improved IPC by **50.09%** over cross-attention in the geometric mean and won all 20 matched pairs. Switching the gate with the MLP fixed improved the mean by 32.00% and won 12 of 20. Most of the improvement from changing the gate came from avoiding poor fits. Each comparison uses the same issue resources, L2 target, translation path and model of shared neural compute.

The detector already identifies which bits separate up to four candidate offsets. The MLP scores each 14-feature candidate with two hidden units. It selects the highest logit, reads that field and uses the returned pointer. At four fields it takes **120 MACs and 9 cycles**. Cross-attention takes 172 MACs and 35 cycles. Both reached the same conditional validation top-1 score. At the revised gate, switching to the MLP reduced cumulative compute queue wait from 34.19M to 6.41M cycles per fit and rejected reservations from 75,724 to 29,222. The mean DRAM read queue grew from 3.41 to 5.49 and predictor translation misses rose from 386,663 to 446,508. Queue wait adds up across requests and can overlap CPU execution.

Gate A scores the current key and five possible future positions. It can also skip. Its revised calibration credits each future target at most once. It uses eight hidden units, 184 MACs and 16 cycles. In this pairing it chose a lead of 16 on **339,220** decisions and skipped 14 over five fits. Evidence for per-query timing adaptation remains weak. The selected pair adds 7,834 bytes over the previous A. The full storage estimate including B and shared resources is **49,513 bytes over Fast**.

## How much transfers to other inputs?

![Measured effects on each input](../query/joint_scope.png)

| Across 21 inputs | IPC vs Fast | Packet accuracy | Timeliness | Timely coverage | DRAM vs Fast |
|---|---:|---:|---:|---:|---:|
| Fast | — | 13.93% | 17.32% | 1.16% | — |
| Fast+B | +4.83% | 31.26% | 44.02% | 9.79% | +1.93% |
| Previous A | +5.39% | 31.18% | 43.04% | 10.59% | +2.04% |
| Original gate + cross-attention | +18.03% | 36.55% | 48.93% | 13.03% | +2.01% |
| Revised gate + MLP | +30.56% | 37.91% | 50.36% | 13.80% | +2.01% |
| Revised pair + comparison walks | **+30.80%** | **38.49%** | **50.68%** | **13.99%** | +2.02% |

The revised pair improved geometric mean IPC by 24.55% over Fast+B, 23.89% over the previous A and 10.62% over the original cross-attention configuration. Against Fast the mean per fit was 789,758.6 timely gains, 15,148.4 losses and a net gain of 774,610.2. Against the previous A, the four branching inputs alone account for 196,200 of 196,824 net additional timely loads. DRAM changes use pooled bytes per instruction because one small list has zero DRAM bytes with Fast. Mean L1D MSHR blocking fell from 942.60 to 543.30 cycles per thousand instructions relative to Fast. L2 rose from 0 to 5.90. These means average windows and are sensitive to workload mix.

- **Branching layouts.** The speedups over Fast range from 79.89% to 362.25%. These four related inputs account for every win over the original cross-attention pair.
- **The other 17 inputs.** No future-key read was accepted. All 85 matched cycle counts were identical between the two field designs. The [run data](../query/joint_live.csv) distinguish these ties from truly equal performance on an active selector.
- **Repeated lists.** IPC is 1.48% to 4.82% higher than Fast. The earlier temporal path contributes 1.01% to 2.79% over Fast+B. On the two cold traversals the system is within 0.01% of Fast.
- **Indirect arrays and CSR.** Single and double indexing gain 30.90% and 32.25% over Fast. CSR gains 39.97%. Most of this is visible with B alone. Small changes to shared scheduling can move cycles even without a new walk.
- **Hash and stride.** The two hash inputs lose 0.024% and 0.174% against Fast. Stride is unchanged. Hash remains open.

## Binary search when the key stays in a register

In the [tree workload](../../../workloads/micro/tree.c) one kind of search generates its key arithmetically. The other loads the key of a randomly chosen node. Even the loaded keys lack a predictable address stream. The original query detector made zero starts here. On the original tree, recording committed sources identified 3,553 register-generated searches and 3,552 load-generated searches. The way this program constructs those two groups also changes the chance of finding an exact key. Their results cannot establish a universal difference between register and load latency.

![Timing of the query and the parent comparison](availability.png)

On the original tree the median time from retirement of the first comparison to the issue of a later residual pivot load was 1,222 cycles for register keys and 940 for loaded keys. Going back to the writer's writeback would buy only three cycles at the median. Waiting for the immediate parent comparison leaves one cycle. The key is available early enough to be interesting. The missing information is the address of a deeper node.

### Learn the roles of the operands

![Discover a persistent key and a subtree entry from retired comparisons](design.png)

1. The [retirement monitor](../../../sim/np_ext/np_m9.cc) tracks committed integer writers. When two registers participate in a flag-producing instruction, A checks whether one is a recent aligned load. The other writer may be the persistent search key.
2. The [detector](../../../analysis/bst_detect.hh) checks whether a word on the current pivot line pointed to the next pivot line for the same key writer. Accumulated matches identify the offsets used on the two sides of a comparison. The CPU supplies real values. No known tree PC or field offset is provided.
3. Each confirmed step narrows the range of keys that enter the subtree. On a later search, A uses the high bits of the ordered key to find one candidate. If the range and generation match, the [live walker](../../../sim/np_ext/bst_path.hh) starts from the saved address, fetches the real node value, compares and reads the indicated pointer. A miss makes no new request.

On the original tree the detector chose the observed word on all 180,459 calibrated, verified edges. After [permuting field locations](perturb.csv) in replay, it learned offsets 48 and 40 instead of 8 and 16. Substituting unrelated keys for branch scoring cut the correct fraction to about 52%. These tests hold execution fixed. A correct field on a verified edge can still arrive too late or offer no memory benefit.

### Does this require an identical query to recur?

In the measured windows of the three evaluation trees, **none of the 11,127 register-generated keys had appeared in an earlier search in that window**. Only 41 of 11,126 loaded keys repeated. The [query history analysis](reuse.csv) groups the observed searches by exact key and by the directory index at the first comparison.

| Earlier search in this window | Queries | Median distance in committed loads | Net timely pivot gains per fit |
|---|---:|---:|---:|
| New key, previously observed bucket | 19,139 | 45,859 | +6,835.6 |
| New key, first observation of this bucket | 3,073 | — | +1,229.4 |
| Exact key already observed | 41 | 48,863 | +23.2 |

For a new key revisiting a bucket, the median gap was 611 searches and the 90th percentile was 148,112 loads. In 9,537 of these 19,139 cases the previous key in the bucket came from the other source type. Both key sources can therefore contribute to the same directory. A repeated bucket is only a candidate. The stored range must also match. Distances measure the gap between two recorded queries. The time a specific entry stays resident can differ. The directory can retain warm-up state. A first observation in the measured window can therefore benefit from earlier history.

### Which old node should A remember?

This is where the second MLP enters. Storing a node near the root covers a broad range but skips little work. A deep node bypasses more dependent reads but a later key will rarely belong to that interval. Six features describe depth, interval span, common prefix, time since the first comparison, key source and current pivot service. The score ranks the entry points observed during a search. Offline training rewards a shortcut useful to the next key in the same bucket. Live updates change stored entries with fixed weights. Neither future queries nor measured retirement stalls enter the online decision.

![Early sweep of interval capacity and follow distance](selection.png)

The [960 fits](fit.csv) selected an eight-hidden-unit MLP with a balanced path target. The selected configuration uses 56 MACs and six cycles per scored update plus two formation cycles. An interval lookup costs three cycles. The [70 gem5 selection runs](screen.csv) favored 1,024 entries, four concurrent walks and up to 16 additional links. The eight-link result was nearly tied. Starting at the root without the table changed IPC by −0.036%. Jumping without continuing the walk gave +0.033%. The combination gave +0.972% on the selection window. These controls support the value of starting at depth and then continuing.

### Test on complete measured windows

![Register and load launch interventions on the four tree inputs](live.png)

| Launch sources | IPC vs revised gate + MLP, all trees | IPC on the other three trees | Net timely gains on the other three | CPU cycles saved there |
|---|---:|---:|---:|---:|
| Register-generated keys only | +0.420% | +0.411% | 3,731 | 223,113 |
| Loaded keys only | +0.417% | +0.413% | 3,609 | 225,294 |
| Both sources | **+0.962%** | **+0.944%** | **8,089** | **511,628** |

Counts sum the indicated inputs and average the five fits. The [source experiment](live.csv) allows just the indicated triggers while learning from both kinds of query in each run. Each input appears in all three arms and five seeds. The joint extension improved every paired execution on the three trees excluded from fitting and selection. The sample SD of the five geometric means was 0.10 percentage points. Those trees vary the size and seeds of one implementation. Cross-program evidence for binary search would require another implementation.

Across all four trees, enabling the extension raised IPC from about +2.10% over Fast to +3.08% over Fast. It added 13,806 timely loads and lost 2,329 per fit. Grouping pivot loads by the origin of the query gives 5,739 net gains for register queries, 5,737 for loaded queries and one elsewhere. The [rebuild check](rebuild.csv) reproduced every load outcome, per-load pending count and execution cycle total on all four inputs for the first seed with the extension disabled.

| All four tree inputs | Revised gate + MLP | With comparison walks |
|---|---:|---:|
| First-use packet accuracy | 10.32% | 14.85% |
| First-use timeliness | 86.12% | 84.85% |
| Timely coverage | 8.72% | 12.53% |
| MACs per load | 40.01 | 54.98 |
| Predictor translation misses per fit | 1,113,560 | 1,056,228 |
| Average read queue | 1.24 | 1.25 |
| Estimated storage above Fast | 49,513 B | 84,504 B |

DRAM bytes per instruction rose 0.069% in the geometric mean. The extended system recorded no full issuer or job queue and no cycles blocked on L1D, L2 or L3 MSHRs in these windows. There were 18,992 lost comparison updates per fit because of compute or pending-write limits. About 61% of eligible queries hit a remembered interval. The [hardware estimate](hardware.csv) assigns 32,768 of the additional 34,991 bytes to the interval directory. The measured gain is real in these simulations. The directory is expensive for a roughly one-percent gain. I would keep it as a separate research option while studying how to compress the entry points.

## Where the execution time changed

![Accounting for changes in load wait and elapsed execution time](retirement.png)

Across the four tree inputs the processor took **721,400 fewer cycles per fit**. In all 20 pairs, the independently measured change in elapsed time equaled the change in cycles with a pending load at the ROB head and no retirement. Per fit the loads that became timely saved 486,797 pending cycles. Loads that lost timely coverage cost 111,732. Loads that missed under NoPF and remained untimely in both systems saved 206,519. Changes on loads outside the original miss cohort saved another 139,816. This explains why counting newly timely misses alone understates what changed. The breakdown describes two complete executions. It cannot assign a counterfactual value to each prefetch or establish that the scorer learned critical-path membership.

![Remaining waits and timely gains by tree depth](depth.png)

On the three trees excluded from selection, load wait peaked at depth 21 while net timely gains peaked at depth 16. At depth 21 and deeper, the [matched pivot loads](depth.csv) account for **53.1% of prior pending cycles and 14.0% of net timely gains**. These are distances from the root. The configured traversal limit counts additional links after the jump. Increasing that limit from eight to sixteen had already bought very little on the selection prefix. The next question is how to find a deeper valid starting point for the new key with fewer bits per entry.
