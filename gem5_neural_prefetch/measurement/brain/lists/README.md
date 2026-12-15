# When should a neural prefetcher follow a second consumer?

**Keep ML requests at L2 on this machine. Keep the two-consumer experiment, but revisit how the Indicator grants the list.** The strongest repeatable reason to keep A is BFS Urand. Our next target for A is a line that both Stride plus SPP and the new B would miss or reach late.

[Figures in one PDF](Address-Lists.pdf) · [Architecture](design.png) · [A refit](#does-a-need-a-different-neural-network) · [Experiment and commands](methods.md) · [Discussion questions](discussion.md) · [Earlier joint design](../README.md)

## What did the prefetcher get right?

The result below covers eight later GAP windows with 5M warm-up and 20M measured instructions each. Fast means Stride plus SPP, which stay enabled in all runs. Each neural row averages five training seeds. D32 is the stronger conventional prefetcher with table-based traversal. We use three different denominators so that a good address, an early arrival and a rescued load stay distinguishable.

| Supplement to Fast | Useful accuracy | Timeliness | Fast gaps now timely in private caches | IPC vs. Fast | DRAM vs. Fast |
|---|---:|---:|---:|---:|---:|
| Conventional D32 | 66.52% | 81.82% | 60.36% | +34.69% | +3.62% |
| Previous A + B | 44.93% | 60.59% | 26.91% | +23.43% | +14.32% |
| Previous B alone | 46.20% | 58.72% | 28.56% | +28.98% | +11.48% |
| New B alone | 44.14% | 60.20% | 30.55% | +33.04% | +16.42% |
| A + B limited to one output | 42.18% | 60.81% | 30.96% | +33.53% | +19.66% |
| **A + list at L2** | **42.92%** | **60.80%** | **31.20%** | **+34.27%** | **+19.88%** |
| Mixed | 26.69% | 42.55% | 1.80% | +32.10% | +22.85% |
| All ML at LLC | 27.04% | 42.00% | 0.27% | +30.90% | +26.52% |

In the L2 design, 70.61% of supplemental issues met a demand, including late merges. Of these, 60.80% arrived first. That gives 42.92 timely demand uses per 100 issues. The first two columns measure supplemental requests. Gap coverage asks what happened to individual loads under the entire system. LLC uses can still be private misses. See [packet and load definitions](methods.md#accuracy-coverage-and-timeliness) and [per-seed denominators](quality_by_seed.csv).

The L2 design gained **2,187,565** timely loads and lost **67,243** relative to Fast, a net **2,120,322**. Private timely coverage on the original no-prefetch L2 misses rose from 8.65% to 35.51%. D32 reached 60.83%. Despite the coverage difference, the L2 design finished only **0.31% behind D32** in IPC, with a 2.47 percentage point standard deviation across seeds. It used **15.69% more DRAM bytes per thousand instructions**. Three seeds beat D32 and two trailed it. These data do not establish a consistent win over D32.

![Precision, timeliness and Fast gap coverage](quality.png)

## How much waiting lay behind the covered loads?

Of the 6,775,714 Fast gaps in the original miss cohort, the L2 neural design alone reached 481,815 and D32 alone reached 2,457,971. Both reached 1,631,928. Neither reached 2,204,000. The unique neural set had a mean wait of **83.76 cycles** at the head of the ROB in Fast. D32’s unique set averaged **32.60 cycles**. The two PageRank windows account for 2.15 million of D32’s unique loads.

If each gap is weighted by that baseline wait, the covered shares become 32.76% for the neural design and 45.64% for D32. Weighting narrows the gap but leaves an advantage for D32. These are properties of the original execution. They cannot explain all IPC differences because overlapping misses, late merges and changes to the execution schedule also affect when instructions retire.

![Wait under Fast for loads covered by either design](exposure.png)

## Where the two designs differ

| Workload | L2 IPC vs. Fast | L2 IPC vs. D32 | Enable A | Allow B a second output |
|---|---:|---:|---:|---:|
| BFS Kron | +10.11% | +9.52% | −0.70% | −0.61% |
| BFS Urand | +13.90% | +13.04% | +2.71% | +0.35% |
| CC Kron | +61.36% | +21.66% | +0.16% | −0.002% |
| CC Urand | +47.06% | +20.86% | +0.03% | −0.005% |
| PageRank Kron | +23.03% | −13.40% | −0.11% | 0.00% |
| PageRank Urand | +31.35% | −6.88% | −0.16% | 0.00% |
| BC Kron | +32.96% | −35.04% | +6.75% | +8.68% |
| SSSP Kron | +67.33% | +3.61% | −0.79% | −0.03% |

The last two columns use paired L2 runs. The A comparison keeps the full list. The B comparison keeps A enabled, both relation slots and the same ranking. Differences include changes in queueing and future predictor state. The combined IPC gain over Fast is **34.27% ± 3.33 percentage points**. Excluding PageRank it is 36.76%, 3.24% ahead of D32. Excluding BC instead puts us 6.17% ahead of D32. Excluding BFS and CC puts us 14.40% behind D32. These are sensitivity checks on the same programs.

[All windows](windows.csv) · [Matched seeds](seeds.csv) · [Workload groups](summary.csv) · [Timing and capacity controls](effects.csv)

## Does the improvement come from the second address?

The selected design gained **4.10% ± 2.47 percentage points** over the previous B-only configuration. It won in all five seeds. We made one change at a time in matched L2 runs to see which parts repeated. Each row compares against the previous one, starting with the previous B alone.

| Change | IPC change | IPC excluding BC | Net change in timely loads | DRAM change |
|---|---:|---:|---:|---:|
| Lower B’s score cutoff | +0.90% ± 0.13 | +0.95% | +50,903 | +0.45% |
| Keep two relations, allow one output | +1.76% ± 2.06 | −0.24% | +66,803 | +3.20% |
| Allow two outputs, leave A off | +0.50% ± 3.25 | −0.08% | +30,051 | +0.80% |
| Enable A alongside both outputs | +0.92% ± 1.18 | +0.16% | +49,495 | +2.97% |

The cutoff change helped in every seed, including when BC was excluded. Remembering a second relation can change which consumer wins even with just one output. Its largest effect was in BC. Allowing a second output on top of that was more variable. Running the comparison in the other order, enabling A first gained 0.85% and widening the output then gained 0.60%. Ratios compound within each seed. [Paired runs](effects_by_seed.csv) · [Request quality at each step](quality.csv)

![Effect of each design change](effects.png)

## B learned the two addresses. Which one did the gate protect?

In BC Kron, one producer at `0x4043e1` supplies the index for two arrays. A four-dimensional attention score selects a producer and transform at consumer commit. Later, one permission from the Indicator allows a future root read. The actual returned value supplies both child addresses. The two consumers have independent support but the **first consumer supplies the context for the whole list**. All decisions can still be declined. [Relation learner](../../../analysis/typed_b.hh) · [Authorization](../../../sim/np_ext/brain_path.hh) · [Shared traversal](../../../sim/np_ext/m9_engine.hh)

| Seed | List grants among scored lists | Change at `0x4043ca` | Change at `0x4043e9` | Single IPC | List IPC |
|---|---:|---:|---:|---:|---:|
| 811 | 16.0% | −125,411 | +22,969 | 0.2958 | 0.2332 |
| 1627 | 71.7% | −49,524 | +82,205 | 0.3112 | 0.3193 |
| 3203 | 12.6% | −131,635 | +18,048 | 0.2961 | 0.2305 |
| 6419 | 74.5% | +58,580 | +64,994 | 0.2519 | 0.3263 |
| 12829 | 81.4% | +147,913 | +55,275 | 0.2206 | 0.3411 |

Changes count timely private first uses at the two [previously identified loads](consumers.csv). The second site gained in every seed. The first lost more than 125,000 timely uses in each of the two runs with the lowest list admission. Both runs slowed down. This pattern motivates separate root and child decisions. Changing the width also changes the reuse key, lookup delay and feedback, so the comparison cannot establish that the threshold alone caused the reversals.

![BC list permissions and paired IPC](permission.png)

Across the eight windows, a second output changed IPC by **+0.60% ± 3.81 percentage points**. Remove BC and the mean becomes −0.04%. In BFS Kron, 420,004 candidate lines merged with another line from the same returned field and only 27,927 additional distinct addresses entered processing. In BC, the corresponding counts were 998 and 781,329. This deduplication happens within B. The live issuer also filters resident, queued and outstanding requests, but its aggregate counters do not tell us how often A and B spent compute on the same prediction.

## What should A learn?

The early sweep selected at least one spatial observation among the last eight published observations before A becomes eligible. It also selected price 0.25 for the two gate thresholds. No activation split is prescribed. Across 17.60 million completed L2 decisions, the mean counts were 3.21 million A-only grants, 12.07 million B-only grants, 71,763 grants for both and 2.25 million for neither. Among completed decisions eligible for A, the Indicator admitted 93.09%. The CNN returned no lines in 92.58% of its completed evaluations. In PageRank Kron admission was 99.03% and abstention was 99.95%. In BFS Urand the rates were 76.57% and 38.22%. A useful question for the gate is whether the local head can name an additional timely line. A accounted for 5.12% of issued ML requests. These are different stages of the same system.

Enabling A raised IPC **0.92% ± 1.18 percentage points** and increased traffic 2.97%. Without BC the IPC change fell to 0.16%. BFS Urand contributed about 320,227 of 362,581 local issues, with an IPC gain in all five seeds. SSSP and both PageRank windows slowed down in all five. In BC, A issued only 288 requests per seed on average. The two large IPC gains there coincided with large changes in B's list activity. A direct benefit from those few local addresses has not been isolated.

The source tags give us a more direct clue. In BFS Urand, A issued 320,227 packets and the feedback directory recorded 70,478 tagged uses by loads. In BC the same counts were 288 and 9. In PageRank Kron the CNN ran 1,762,312 times and returned a nonempty plan only about 827 times. The large changes in BC when A is enabled should prompt a scheduling experiment before we credit them to local predictions. A limited tag directory can lose attributions, so these counts differ from the packet rates above.

![What each path did](routes.png)

![Local predictions by workload](local_path.png)

We paired each committed load with a second run that disabled A and retained the entire new B path. On average **4,600,939** original misses were late or missed under both Fast and Fast plus B. Enabling A made 421,950 of those timely. Among Fast gaps, it also lost 394,926 previously timely uses and converted 17,036 other or unmarked outcomes to marked first uses. Across the entire original cohort, gains were 492,565 and losses were 443,070. The net change was **49,495**. These are system-level changes, including movement in B and both native engines. [Residual targets](residual.csv) · [Four matched variants](overlap.csv)

### Do A and B help on the same loads?

Start with Fast, the new B cutoff, two stored relations and one output. Disable A. Of the original Fast gaps, 4,724,465 lacked a timely marked use in this baseline. We ran three changes on the same loads.

| Which change made the load timely? | Mean loads |
|---|---:|
| Enabling A worked on its own, widening B alone did not | 373,076 |
| Widening B worked on its own, enabling A alone did not | 95,554 |
| Each worked on its own | 32,837 |
| Only the combination worked | 83,670 |
| No variant worked | 4,139,327 |

When running both together, 123,027 of the loads helped by at least one individual change lost their timely use. These transitions include changes to scheduling and B. For example, in PageRank Urand, adding A changed over 220,000 outcomes in each direction, despite issuing only 44 local packets on average. The 32,837 common gains measure overlap in system behavior. To count duplicate addresses directly we need to log candidates from both paths before merging. [Per-seed transitions](overlap_by_seed.csv)

## Does A need a different neural network?

The [six offline refits](local_summary.csv) compare the same 65,536 sampled decisions. An average of 1,943 distinct demands could be reached under the paired Fast plus B target and the timing model. Every row below is scored on this same target, including the earlier labels. The original CNN adds service and byte step equally to all eight scores. We tested a minimal alternative that can actually change which distance wins.

The [early sweep](local_ranking.csv) selected **the Fast-gap label with the shared CNN**, ten epochs and up to four outputs. It reached 4,917 targets over the five calibration samples, versus 4,901 for the same CNN trained on Fast plus B gaps. We kept that choice. The results below describe later samples. None of these refits has run in gem5.

| Training label and distance score | Proposals | Timely targets | At matched proposals | Holdout at matched proposals |
|---|---:|---:|---:|---:|
| Earlier producer/fill label, shared CNN | 34,373 | 721.2 ± 12.6 | 701.4 | 704.2 |
| Fast gaps, shared CNN | 33,892 | 701.0 ± 7.8 | 701.0 | 704.8 |
| Fast plus B gaps, shared CNN | 34,035 | 682.2 ± 10.7 | 698.4 | 703.6 |
| Same target, learned position | 32,469 | 731.4 ± 14.7 | 697.6 | 707.2 |
| Position adjusted by service | 32,315 | 731.4 ± 20.2 | 700.8 | 707.0 |
| Add byte step and interval | 31,959 | 715.0 ± 24.5 | 701.4 | 705.8 |

![Offline A training and matched budgets](local_fit.png)

The position term helped relative to the shared residual model at the models’ own cutoffs. It added 49.2 ± 15.5 timely targets and ranked farther distances more favorably in all five seeds. Relative to the earlier label, the difference was only 10.2 ± 13.6. Service added 0.0 ± 7.1 beyond position. Adding byte step and interval to the position term reduced the mean by 16.4. There is little evidence here for a larger network.

**The allocation of proposals changes the answer.** The last two columns give each model the number of proposals the early winner assigned to each later window for that seed. The candidates are ranked offline across that window. The range narrows to 697.6–701.4. The [holdout](local_windows.csv) retrains A without each algorithm and uses that same allocation only for comparison. Its own cutoffs would have proposed 49,440–54,282 lines, so its higher unadjusted counts cannot establish better transfer. This is a test of A under fixed histories and a fixed B. It does not measure generalization of the full system.

A control that ranks by normalized distance counts alone reached 659.0 targets with earlier events first on ties and 637.6 with later events first. A different budget of 3,252 proposals per window gave that control 295.8 or 218.0 depending on the tie order, compared with 274.8 or 275.0 for the position model. The apparent advantage of counting alone under a uniform allocation was sensitive to the tie rule. Neither allocation is available as an online oracle.

**BFS accounts for most of the measurable benefit.** At its own cutoffs the position model reached 596.0 targets on BFS Urand, 104.6 on BFS Kron and 30.8 across the six remaining windows. It had no hits on either PageRank window, BC or SSSP in this sample. The logged opportunities come from an older gate and feedback history, and only exact single-fragment targets qualify. A zero here does not rule out useful opportunities on a different live stream.

[Sampling and controls](methods.md#supervised-data) · [Refit code](../../../analysis/local_design.py) · [Matched counts and holdout code](../../../analysis/local_transfer.py) · [Per-seed windows](local_windows_by_seed.csv)

## Where should ML prefetch?

Early IPC was 0.51945 for L2, 0.51126 for mixed placement and 0.51028 for LLC. We locked L2 before looking at later windows. In the later runs, sending everything to the LLC instead reduced IPC 2.50% and increased traffic 5.53% relative to L2. The mixed design kept B's intermediate fields at L2 and sent final lines to the LLC. It lost 1.61% IPC and increased traffic 2.48%.

The LLC configuration reduced mean L2 requests in service from 9.42 to 6.51 and L2 replacements per thousand instructions from 82.27 to 70.88. L2 demand misses climbed from 44.40 to 62.79 per thousand instructions. Of the original miss cohort, 828,793 loads had a first use of a marked ML line in the LLC. Those uses can shorten service while leaving a private miss. [Per-level totals](comparison.png) · [Simulator implementation](../../../sim/np_ext/np_m9.cc)

![Three destinations at fixed routing](placement.png)

## What to test next

The live [feedback path](../../../sim/np_ext/brain_path.hh) remembers a tagged rescue after distinguishing A, root and child at use time. It drops that source distinction before updating the distance history. A line supplied by B can therefore reinforce A’s distance counts. Compare source-specific updates against this shared history before attributing any gain to a different network. The [design discussion](discussion.md) lays out the proposed controls and costs.

![Proposed next experiment](proposal.png)

## Hardware cost and scope

The selected L2 design uses an estimated **32,747 bytes** above Fast, including A even when bypassed. It adds 1,528 bytes over the packed joint design. Keeping wide fields raises the total to 38,072 bytes. A build with four outputs and the LLC port would take 35,739 packed bytes. This counts fields and bounded queues. It excludes physical port area, wire delays and energy. The timing model charges shared arithmetic, lookups, translation, issue and cache field reads.

At L2, the average completed decision took 5.68 cycles including reuse. The three networks consumed 20.95 MACs per retired load, 9.39% of nominal 32-lane capacity. Low average utilization does not rule out bursts. The Indicator lost 267,481 jobs at compute admission. The learned queue held 0.232 packets on average at pressure samples. Translation probes logged 20.01 million hits, 7.54 million misses and 422,225 rejected accesses on average. These are simulated x86 SE checks. [Storage](storage.csv) · [Extra fields](storage_detail.csv) · [Raw counters by run](later.csv)

All new comparisons reuse the same trained neural weights with recalibrated thresholds unless explicitly marked as an offline refit. The programs and later intervals were already known from earlier experiments. This follow-up does not establish performance on unseen applications.
