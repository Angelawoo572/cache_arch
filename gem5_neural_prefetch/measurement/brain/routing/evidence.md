# What changed the decision?

[Final comparison](README.md) · [Methods](methods.md) · [Future index prediction](positions.md) · [Figures](Routing-and-Wait.pdf)

This page follows the experiments in order. **Pooled root** means the policy chosen in the first live routing screen, with a fixed 32-step lead on scaled relations. It provides the reference for the later producer experiments. Fast runs Stride and SPP throughout. Conventional D32 adds table-based dependency traversal to Fast. Both learned and conventional additions share a limit of two packet handoffs per aligned 16 cycles. We keep the [previously selected L2 destination](../lists/README.md#where-should-ml-prefetch).

## What the three networks do

![Indicator, A, B and shared issuer](architecture.png)

* **Indicator** makes two decisions. A 12 → 8 → 1 integer MLP asks if the local predictor can name a timely line on a residual gap. A 12 → 8 → 6 MLP supplies the shared root permission. Both, either or neither can pass. No quota assigns a fraction of queries to ML. We freeze the weights and cutoffs and update histories online.
* **A** collects evidence for eight four-line distance bins per load PC. The selected five-tap spatial CNN can return zero to four lines. Real gaps and eligible first uses update earlier anchors. The later [position experiments](positions.md) add a second role for A, predicting future producer elements that expose distant addresses.
* **B** uses four-dimensional cross-attention to associate a consumer with a prior producer or abstain. Two learned relations can share one projected read. The field must return before its value can generate consumer addresses. A separate 15 → 8 → 1 scorer can mask individual first-hop edges while the root read is pending.

[Online implementation](../../../sim/np_ext/brain_path.hh) · [Label generation](../../../analysis/route_labels.cc) · [Gate training](../../../analysis/route_fit.py) · [Sweep](sweep.csv) · [Integer images](models/) · [Live trials](../../../sim/route_trials.py)

## A shared read can have two different payoffs

In BC, the index returned by `0x4043e1` feeds two arrays. With the new local gate, using only the leading consumer's recent need granted 442,757 list reads per seed. Feeding the largest need among eligible consumers into the same network granted 1,437,945. Child packets rose from 685,619 to 2,143,104. IPC moved from 43.91% below D32 to 15.78% below it. A issued just 14 local packets in that window.

![Effect of showing the root gate both consumers](bc.png)

Pooling improved geometric mean IPC by **5.26% ± 1.20 percentage points** with the fresh local gate. With the old local gate it gained 3.47% ± 2.58 points. Holding pooling fixed, changing to the new local gate gained only 0.014% ± 0.131 points. The local decision substantially changes how often A runs. The measured speedup over the old neural list is concentrated in BC and largely survives with the old local decision.

Filtering individual consumers after root approval cost 0.99% ± 0.42 points versus the pooled policy. Paying for both scores while keeping every edge cost 0.22%. Applying the scores cost another 0.78% relative to that charged control. The learned filter denied 1.55M queries but sent only 233,439 fewer child packets. Same-line sibling merges fell from 837,136 to 104,225. A denied edge might have shared a line or encountered an existing miss. The simple recent-need threshold selected zero and passed all edges.

## Why A stopped running

At the middle threshold, the seed-811 local gate reached 1,124 targets on an early fixed stream. In the first live screen it admitted **zero** local queries. It needed distance evidence to authorize the very predictions that created that evidence.

A declined query can now leave a timestamped anchor when the histogram is empty. Only a later real observation can reinforce the distance. With separate consumer scores, the update improved later IPC by **0.40% ± 0.19 points** versus the matched cold control, positive on all seeds. [State test](state_sensitivity.csv) · [Observation sweep](watch_ranking.csv)

![How observation changes the live predictor](startup.png)

With pooled permissions A ran 378,658 times and sent 420,092 packets per seed. The previous system ran it 3.11M times and sent 362,581 packets. Among completed local decisions the grant fraction changed from 93.09% to 11.18%. Among A evaluations the empty-plan rate fell from 92.58% to 27.91%. BFS Urand supplied 370,441 of the new packets. A accounted for 5.19% of supplemental requests.

| Commit decisions, mean per seed | A only | B only | Both | Neither |
|---|---:|---:|---:|---:|
| Pooled root | 297,679 | 12,666,989 | 81,212 | 4,359,324 |

These are gate outcomes on eligible queries. A here means the local CNN. The later position head runs after a scaled root grant. A completion trigger can use an earlier permission before commit. The root-plan counter already includes those launches.

For a paired test we kept **separate root and consumer gates** fixed. Reserving A while withholding its packets cost 0.16% IPC. Allowing the packets to issue gained 0.36% versus that shadow, positive on every seed. Compared with B alone the net change was **+0.20% ± 0.19 points**, 24,889 more net timely loads and 2.78% more DRAM traffic. Four seeds gained IPC. Excluding B rescues from A's distance updates cost 0.13% on average and hurt every seed. We kept mixed feedback.

In the pooled policy, 186,329 proposals matched a virtual line seen on the other path within 1,024 cycles. Only 219 opposite-path physical matches were observed in the issuer queue. The two counts measure different stages. Earlier virtual matches can be redundant, useful repeats or too late to avoid a demand miss.

![Paired effects and workload exclusions](effects.png)

## Could the Indicator use more of B's history?

We stored four earlier B offers per consumer, including their age. The [later probe](joint/summary.csv) contained 118,066 sampled local queries and 2,082 distinct reachable targets. Local features alone admitted 25,591 queries on average. Each method below gets the same number of admissions per window in a retrospective sort.

| Local Indicator | Distinct targets | Average precision | Cycles | MACs | Bytes including state |
|---|---:|---:|---:|---:|---:|
| Local MLP | 2,065.8 | 0.0779 | 7 | 104 | 207 |
| Latest offer | 2,064.2 | 0.0703 | 13 | 168 | 2,545 |
| Mean of offers | 2,064.6 | 0.0717 | 25 | 168 | 2,579 |
| One attention head | 2,064.4 | 0.0703 | 33 | 296 | 2,780 |
| Two attention heads | 2,060.2 | 0.0734 | 55 | 488 | 2,895 |

The local control already reached 99.2% of the **targets available to the logged CNN**. Most admitted queries still lacked a distinct target. A past offer gives no guarantee of a grant or a fill. Even with a common deadline that ignores additional inference delay, reading that context did little for reach. We kept the local MLP.

## Can temporal attention improve A?

A query combines today's histogram, recent success, byte step and service. Each head projects the query and each earlier snapshot into two dimensions, learns a relative-age bias and weights historical distance masses. A shared spatial filter gets the resulting correction. The model can abstain. [Network diagram](local-attention.svg) · [Training](../../../analysis/route_attend.py) · [Inference](../../../analysis/route_attention.hh)

| Address head | Earlier rows | MACs | Cycles | Bytes | Targets at own cutoff | At CNN proposal count |
|---|---:|---:|---:|---:|---:|---:|
| Refit CNN | 0 | 43 | 9 | 12 | 703.0 | 703.0 |
| Mean | 2 | 51 | 22 | 927 | 702.2 | 697.4 |
| Learned age | 2 | 67 | 24 | 1,069 | 686.0 | 693.4 |
| One attention head | 4 | 201 | 36 | 2,016 | 716.2 | 705.0 |
| Two heads | 4 | 359 | 59 | 2,068 | 697.8 | 692.6 |

The [offline comparison](attention/summary.csv) uses 65,536 logged decisions per seed. The [screen](attention/screen.csv) scored 468 settings across five seeds. One head reached 13.2 additional targets with 944 extra proposals. At equal proposal count its advantage shrank to two targets. Matching counts requires a retrospective sort.

Among [72 early gem5 runs](attention_early_ranking.csv), learned age weights won by 0.066% over the refitted CNN. The later tests included **320 full executions**. Under separate consumer gates, one head beat the refitted CNN by 0.050% ± 0.166 points. At matched arithmetic reservations the difference was +0.044% ± 0.177 points. With the selected pooled root, replacing the original CNN changed IPC by **−0.004% ± 0.150 points** and reduced net timely loads by 3,094. The smaller gate gave attention +0.077% ± 0.074 points over its matched CNN, with 1,607 fewer net timely loads. The single head adds 2,016 bytes and 27 cycles of isolated latency to the existing path. We kept the spatial CNN.

![Paired effects of temporal attention](online_attention.png)

## Why fewer timely loads can coincide with faster execution

We paired the same retired load ordinals, PCs and virtual addresses across Fast, D32 and each learned execution. These figures describe the original pooled root before the lead sweep. In the Fast gaps, only ML brought 505,597 loads in on time. Their mean wait under Fast was 88.06 cycles. Only D32 reached 2,383,702 loads, averaging 27.25 cycles under Fast.

| Same loads across runs | ML minus D32 wait, million cycles |
|---|---:|
| Only ML timely | −39.03 |
| Only D32 timely | +52.15 |
| Both timely | −0.005 |
| Neither timely | −19.27 |
| Outside Fast gaps | +0.43 |
| **All loads** | **−5.725** |

The first two groups together favor D32. The sign changes in the 2.18M gaps **neither side covered in time**. For 340,756 D32 misses the ML execution met a prefetch in flight. Their aggregate wait fell 20.13M cycles. The reverse transition involved 531,417 loads and added 11.53M. Even where both missed outright, wait fell 9.36M cycles. Execution order and contention can change these intervals throughout the program.

![Wait shifts even when both executions were late](untimely.png)

The wait proxy starts at the previous micro-op's retirement and ends at data return, floored at zero. It can include time before the load issues. The actual measured change was **5.547M fewer CPU cycles** across 160M instructions per seed. A change in one load's wait cannot establish its contribution to the critical path. Total cycles and a geometric mean of IPC ratios also weight windows differently.

Fast averaged about 1.1 concurrent retiring-load L2 misses while busy in BFS and CC. PageRank reached 7.55 and 10.15. Greater overlap gives the core more opportunity to hide individual delays. [Paired waits](wait.csv) · [Transitions](wait_outcomes.csv) · [Concurrency](parallel.png) · [Definitions](methods.md#what-we-counted)

## Where could a different address source help?

Give A any load committed within 1,024 cycles before issue on Fast's timeline. Allow every virtual line 1–32 ahead, ignoring the gate, bins, duplicates and queue. Reserve the observed target service and 24 cycles for an idle local path. Only **32,051 of 2.365M valid D32-only targets (1.36%)** were reachable. Including the same span backward raises this to 48,914 (2.07%). A further 18,704 D32-only targets had no usable single-line timing record. Live predictions can move this timeline.

![Optimistic spatial reach](reach.png)

* In PageRank at `0x40443f`, only 0.32% and 1.13% of valid D32-only targets were reachable in Kron and Urand. A [prior dataflow study](../../traversal/ML_DISCUSSION.md#what-remains-after-d32) identified the index relation from `0x404438`. B already passed 99.68% and 99.98% of completed root decisions. The next experiment varied when to read the index and which field to follow.
* In BC at `0x4043ca`, only 25 of 50,652 D32-only targets were reachable in time. Fast gaps at that PC waited 5.67M cycles longer with the pooled policy than D32. BC contributed about 100,702 of 103,117 issuer-full events across the windows.
* In BFS Urand at `0x4042be`, D32 made 2,980 Fast gaps timely and the learned system made 58,335 timely. Across the window, 110,868 of the 119,908 gaps neither system reached in time were within optimistic local reach. That window contributed 79% of the 139,605 such reachable loads across the suite.
* In CC Kron the load at `0x40415d` accounted for 7.86M fewer wait cycles on Fast gaps. At `0x4047cb` ML covered fewer gaps than D32.

[Address-range results](span.csv) · [Per-seed counts](span_by_seed.csv) · [Fast and D32 by PC](control_sites.csv) · [Learned outcomes by PC](held_sites.csv)

## What these controls establish

The [gate transfer test](transfer_fit.csv) omitted an algorithm at a time from fitting and calibration of the two new gates. The separate-gate system achieved **+35.53% versus Fast and +0.62% ± 0.61 points versus D32**. Its IPC fell 1.43% ± 0.64 points relative to fitting on all five algorithms. BC moved from 20.64% to 30.08% below D32. The address networks, original root model, price and architecture search still used the original data. Transfer of the whole design remains open.

The first screen's [full metrics](summary.csv), [paired effects](effects.csv) and [window breakdown](windows.csv) support two practical choices. Give the root evidence about all consumers behind it. Let a rejected local prediction leave an observation so that future evidence can accumulate. A claim that every neural component is necessary would require further controls.
