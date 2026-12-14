# When should we start a supplemental prefetch?

[Follow-up with the neural indicator and five-seed comparisons](../neural/README.md)

**Decision-tree baseline.** The current experiment tests a small score and lets the trigger determine the initial width. The strongest early-phase control predicts whether the linked consumer will have a gap within 1,024 cycles. It requests one slot at consumer commit, one at producer return and four on a typed fill. On later windows, the same fixed address rules reach **10.65% of Fast gaps** with this gate and **9.39%** without it. The gate saves **34.57% of reservations**. Almost all of the net gain comes from PageRank. The experiment exposes a much larger problem at commit, where the gate can find opportunities but our current rule rarely predicts the right line.

[Eight figures in PDF](Indicator.pdf) · [Protocol and reproduction](methods.md) · [Labels](labels.md) · [Timing](timing.md) · [Time bins](bins.md) · [Issue rules](replay.md) · [Matched outcomes](same_paired.csv) · [Workloads](same_paired_windows.csv) · [Hardware](hardware.csv)

**What we measured.** Sacramento replayed 124,550,810 events from 16 recorded gem5 executions of Fast, the joint L1D Stride and L2 SPP configuration. The eight later windows contain 7,036,964 uncovered or late loads. We score a whole demand only when every missing fragment arrives by issue. We keep conventional handoffs, load timing and service fixed. The results estimate what could have arrived on this trace. They do not establish IPC, actual traffic, energy or a closed-loop improvement over M9.

![Compact Design C and the indicator](indicator.png)

## 1. What does a successful launch mean?

The [earlier studies](../triggers/evidence.md) found that the same few producer relations explain many difficult addresses. Those relations often become usable too late. [M10](../warnings/level3.md) asked for an early warning even while the current access was healthy. [M11](../triggers/README.md) identified three useful ways to act on it. We preserve these routes and insert the same learned gate before reserving supplemental capacity.

| Event | Input available now | Possible output | Earliest handoff with a 16-cycle decision |
|---|---|---|---:|
| C · Consumer commit | Current completed load and Fast feedback | A, signed offset of 1–64 lines | 23 cycles |
| P · Linked producer return | Returning value and published transform | B, projected scalar | 24 cycles |
| F · Conventional fill | Returned line and matching producer page | B, projected fields | 34 cycles |

Three questions lead to different labels. Will the consumer have a gap? Can this event supply a legal address? Is there enough time to deliver it? The [event census](labels.csv) includes empty launches. After excluding untyped fills, 7.75% of eligible events have a contribution under 128-cycle service and 6.61% under the observed-service screen. Across all 16 windows the unlimited compact reach changes from **5,960,163** to **4,952,248** whole loads. Corresponding Fast stall weight falls from 59.57% to 38.70%. Observed demand service is retrospective and a speculative request could see a different delay.

![First-gap timing and action matrix](timing.png)

At P the next-gap median lead is 23 cycles, one cycle shorter than the handoff alone. Rejecting that trigger would also discard chances to serve later loads. In the 150,930-event cohort with a known next gap at the selected PC, a perfect timing screen for that gap would reject 7,002 of the 16,596 events with some timely action. This is why we compare a broad warning score with action-aware supervision.

The [time-bin experiment](bins.md) tested training-derived boundaries and a no-gap outcome. Two bins divided at 52 cycles improve pooled first-gap feasibility AP from 0.237 to 0.325. Only three of eight windows improve individually. Four bins give the lowest time-distribution Brier error, yet mean within-window AP for an actionable event falls from 0.224 with a gap score to 0.177. I would keep timing as an input and retain these timing labels for diagnosis. A mandatory first-gap deadline check would close the gate too early.

## 2. Which inputs travel across algorithms?

We used small regression trees to test the inputs before choosing a neural encoder. Each experiment fits earlier phases offline. A separate transfer test removes all graphs of the test algorithm from training. Each window counts equally in the AP comparisons. All capacity counts below pool dynamic demands.

![Input and label ablations](inputs.png)

- **Use the PC to find history.** Explicit PC and tap alone give 0.214 observed-action AP in later phases, then 0.035 on unseen algorithms. The tap alone gives 0.035 there. In the 32-input probe, excluding both PC identifiers improves later AP from 0.171 to 0.197. Exact PC tags still identify the online state.
- **Keep interval and outcome history together.** The 13-input model drops from 0.165 to 0.107 when its five timing inputs are removed. Dropping just its two service features gives 0.170 in later phases but lowers transfer from 0.092 to 0.082. The effect depends on which other inputs the tree can use.
- **Feedback and line position matter.** Removing timely Stride history alone takes the full tree from 0.171 to 0.144. Removing line position gives 0.164. Taking out the four pressure inputs leaves AP near 0.171. These are refitted trees, so different combinations can substitute for an omitted feature. A weak pressure input here says little about the importance of hardware capacity.
- **Keep value arithmetic in B.** The 28-input control omits raw value summaries and PC identifiers. It improves on the full tree in both phase and transfer tests. The exact returned bytes still drive the transform. A weak low-byte feature in the gate cannot rule out value information for address generation.
- **Avoid teaching the same target many times.** The observed-service graph has 49,566,262 event–demand pairs for 5,089,347 distinct contributing loads. Giving each load one unit of credit divided among its timely triggers raises AP over the blended label from 0.189 to 0.222 on later phases and from 0.063 to 0.161 on unseen algorithms. The simpler future-gap target reaches 0.187 on unseen algorithms. The best label depends on the test.

[All feature sets and targets](probes.csv) · [Window scores](probe_windows.csv) · [Follow-up input sets](compact_probes.csv) · [Feature dictionary](inputs.csv) · [Training code](../../analysis/indicator_train.py) · [Gate images](gates.json)

## 3. How often should the gate open?

For every gate and width, we ranked cutoffs on the early out-of-fold windows by mean packed stall share across fixed and observed service. The threshold has no prescribed activation fraction. A permissive threshold can win when missing an opportunity is expensive. The [price of this choice](calibration.csv) is visible in the reservations.

![Cutoff tradeoff](frontier.png)

For the 28-input blended score with one slot, the early criterion selects byte 1. On later traces it passes 98.61% of eligible positions before port limits. Byte 16 would pass 29.74% and reach 14.00% of gaps with ideal line choice, compared with 13.34% at byte 1. This is an exploratory look at the later curve. We keep the early cutoff in the comparisons. The score and the decision to spend capacity deserve separate evaluation.

[Early cutoffs](cutoffs.csv) · [Later sweep](summary.csv) · [Per window](windows.csv) · [Compact calibration](compact_calibration.csv) · [Compact cutoffs](compact_cutoffs.csv) · [Compact replay](compact_summary.csv)

## 4. How many slots should a launch reserve?

![Fixed and learned width comparison](width.png)

M11's greedy scheduler knew the useful targets before issuing. In M12 a false start consumes real reservation capacity in the replay. With the joint score held fixed, one slot reaches 13.38% of later Fast gaps, four reach 8.90% and eight reach 7.31% under observed service. Learned per-event widths reach 13.35%. A predictor of how many targets exist can still waste slots on targets with many other chances to arrive.

A second control learns the rounded mean number of capped targets among training positives. This gives 3 / 1 / 4 at C / P / F. Look at the [frequency of multiple targets](labels.md) to see why an alternative is worth testing. Only 735 of 2,551,740 positive producer returns at 128 cycles can contribute to multiple demands. At fill, 247,906 of 269,356 positives can. We swept 2, 4 and 8 slots at one trigger while holding the other two at one.

![Per-trigger width and matched gates](by_trigger.png)

The [early out-of-fold sweep](early_paired.csv) favors **1 / 1 / 4** and the future-gap gate on mean packed stall weight, 36.68%. The same combination also leads the common width choices with fixed address rules. We applied those widths to every control. This follow-up was motivated by the same traces, so we treat it as exploratory. In particular, a width of four is a measured candidate for this queue and these workloads.

### Later windows with a single query port

These columns use a 16-cycle decision, service from the corresponding demand and widths 1 / 1 / 4. The front end can score 47,339,355 of 67,998,671 eligible events. Selected and launched percentages use **all eligible events**. Reservations include every empty slot. Fixed rules commit to a direct step or distinct projections in detector order. Ideal choice grants timely lines after the same reservations.

| Gate | Selected | Launched | Reserved | Fixed-rule reach | Ideal choice | Fixed-rule stall weight |
|---|---:|---:|---:|---:|---:|---:|
| No filter | 69.62% | 28.08% | 20.75M | 9.39% | 15.95% | 5.06% |
| Reactive Fast gap | 12.77% | 9.37% | 7.26M | 8.51% | 13.18% | 4.19% |
| Future gap | 29.47% | 17.56% | 13.58M | 10.65% | 17.58% | 5.54% |
| Shared credit | 29.25% | 18.01% | 13.89M | 10.83% | 17.88% | 5.45% |
| Lean shared credit | 35.09% | 21.23% | 16.36M | 10.83% | 17.78% | 5.60% |

The early-selected future-gap gate gains 128,432 and loses 39,381 whole demands against the unfiltered control. Shared credit gains 145,322 and loses 43,762. Its net gain of 101,560 is **1.44 percentage points** of all later gaps, with 33.07% fewer reservations. With 128-cycle service the same shared-credit decisions reach 15.81% versus 13.90% unfiltered. Shortening the decision to eight cycles at observed service raises shared-credit fixed-rule reach to 11.30%.

There is still substantial waste. Of 12,244,000 accepted shared-credit launches only 1,276,533 (10.43%) have even one timely contribution before queue delay. This is a precision measurement. The **activation rate** is 18.01%. Neither percentage was configured. The first-gap control has slightly fewer reservations and higher fixed-rule stall weight. Early out-of-fold fixed-rule reach with observed service is 9.40% for future gap and 5.92% for shared credit. The latter's later-phase win in load count does not settle the choice of label.

[Matched width results](same_paired.csv) · [Matched windows](same_paired_windows.csv) · [Single-tap width sweep against K = 1](paired.csv) · [Per-window sweep](paired_windows.csv) · [Sampled width estimates](widths.csv)

## 5. How much state and time?

![Hardware state and latency](latency.png)

Commit feedback enters a bounded FIFO. A consumer reads the latest strictly published state. Updates shift the masks and update intervals and service using integer arithmetic. All predictions in a window use frozen weights. The eight-entry update FIFO drops 6,662,359 writes, **7.18%** of commits. Shrinking it to two drops 28,618,598. Slower and faster smoothing shifts give similar mean later AP (0.189 and 0.190). A combined eight-cycle delay and 16-entry FIFO gives 0.191. The latter changes both delay and capacity.

The 32-entry state has the highest later AP in the blended sweep. The 64-entry table transfers better and costs about 1.3 KB more. The one-slot queue sweep reaches 11.98%, 13.34%, 13.51% and 13.50% of gaps with 4, 8, 16 and 32 pending entries. With eight entries, changing the initiation interval from four cycles to one raises reservations from 18.97M to 25.52M while reach falls to 11.78%. Bursts of low-value work occupy future capacity.

| Design | Nodes | Tree payload | Packed system | Including fixed direct step |
|---|---:|---:|---:|---:|
| Future gap | 103 | 3,708 bits | 8,367 B | 8,883 B |
| Shared credit | 117 | 4,212 bits | 8,466 B | 8,982 B |
| Lean shared credit | 119 | 4,284 bits | 7,929 B | 8,445 B |

The [bit model](methods.md) includes the M11 compact structures, update FIFO, load tracking, state, tree and single-port input pipeline. The lean probe omits the ratio division, previous line and four pressure inputs. The 537-byte saving relative to shared credit comes with 2.47M more reservations at the early cutoffs. These are logical bits. We have no synthesized cycle time or power result.

## 6. What still fails?

![Gains and losses by workload and ideal versus fixed fragments](workloads.png)

PageRank accounts for 98,815 of the shared-credit gate's 101,560 net additional loads. Both BFS and both CC windows regress. Removing PageRank leaves 2,745 net gains among 1,684,336 gaps. The future-gap gate also has just 123 net gains outside PageRank. A pooled aggregate alone would hide this.

At the same shared-credit reservations the fixed rule contributes **181** useful line fragments at commit against **294,175** under ideal selection. Producer return is much closer, 526,718 versus 579,305. Fill leaves 263,717 versus 428,212. These are newly assigned fragments. A split load may need two of them. For the first gap after a healthy access, whole-load reach goes from 8.94% under fixed rules to 19.76% with ideal choices. For the M9 D32 intersection it goes from 4.87% to 19.21%. The latter uses Fast timing throughout.

**Decision for discussion.** I would keep the future-gap tree as the small control and shared credit as a competing training target. At P, an existing projection is often adequate. At F, ask which fields deserve the slots. At C, ask whether a learned signed offset can close even part of the gap without harming conventional coverage. Those questions are much more consequential here than a larger time-distribution head. Before extending either address path, test whether a small causal neural indicator can improve the tree controls under the same latency and storage budgets. No neural results are claimed here.
