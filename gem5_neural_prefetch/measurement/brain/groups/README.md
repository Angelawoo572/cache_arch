# Which loads still hold up retirement?

[Neural decisions versus rules at fixed cost](neural_vs_rules.md) · [Paired differences](neural_vs_rules.csv)

[Figures](Fast-Slow-and-Retirement.pdf) · [Methods and commands](methods.md) · [Paired forecasts](../dual/README.md) · [Previous IPC study](../routing/README.md)

## Why we added an observer to gem5

The earlier wait-trained neural prefetcher had **lower timely coverage yet higher IPC** than conventional D32. One possible explanation was that the loads it reached had more time exposed at retirement. We repeated the same 96 executions and measured the actual head of the O3 reorder buffer. The [reconciliation](rob_match.csv) checks against the prior runs. Each window includes 5M warm-up and 20M measured instructions.

A **pending cycle** here requires all three observations. The core retires no micro-op, a load blocks the ROB head, and that load has issued but has no observed data return or executed writeback. Count it only if that load later retires in the interval. The earlier wait measurement instead used the time from the preceding retirement to that load's retirement. The two metrics can disagree.

![Fast pending cycles and elapsed execution time](retirement.png)

| Per seed across the eight windows | Wait-trained lead | Fixed 32-step lead |
|---|---:|---:|
| IPC vs D32 | +3.78% | +6.76% |
| Elapsed cycles vs D32 | −11.05M | −20.36M |
| Earlier retirement wait vs D32 | −10.53M | −20.21M |
| All pending cycles vs D32 | −10.57M | −20.28M |
| Neither timely, earlier wait vs D32 | −9.07M | −8.09M |
| Neither timely, pending cycles vs D32 | −9.09M | −8.12M |

The wait-trained lead won the previous combined early screen. Fixed 32 won the completion screen and came second in that combined ranking. Both run the same neural Indicator, spatial A and typed B. The fixed setting names a producer position **32 strides ahead**. It has eight output slots. Conventional D32 is a different design. The [32-slot neural result](../routing/README.md#does-output-capacity-explain-the-losses) changes queue capacity independently.

## Matching the very same loads

Start with no-prefetch L2 misses where Fast was late or missed. Match by program, retired load ordinal, PC and virtual address. The mean load counts below are rounded. The last column subtracts D32 from the wait-trained design. Negative values mean less time blocked in the neural run.

| Timely outcome | Loads | Pending cycles per load in Fast | Change in pending cycles |
|---|---:|---:|---:|
| Neural only | 929,734 | 58.23 | −54.70M |
| D32 only | 1,371,575 | 38.70 | +50.55M |
| Both | 2,718,324 | 31.89 | +0.01M |
| Neither | 1,756,081 | 63.88 | −9.09M |
| Outside those Fast gaps | 43,215,407 | 1.51 | +2.66M |

The neural system reached fewer unique gaps. Its unique group had more pending time per load under Fast. The difference between the two unique groups accounts for about 4.15M fewer pending cycles. A larger reduction occurred where neither system was timely. The other loads gave back about 2.66M. [Per-load cohorts](rob_cohorts.csv) · [Elapsed cycle budget](rob_budget.csv)

**What changed without a timely hit?** In 268,792 cases a D32 miss became a late merge under ML, with 16.78M fewer pending cycles. The reverse happened 269,176 times and cost 10.63M. Even with almost equal counts the two directions differ by over six million cycles. Restrict both outcomes to a miss or late merge, excluding unmarked hits, and the reduction across all four transitions is 6.31M. [Transitions](rob_transitions.csv) · [Sensitivity](neither.csv)

**What can we claim?** The reduction is visible at the actual ROB head. A particular dependency-chain explanation still lacks support. Within the neither-timely group, take only loads that fed another retired load through a unique latest observed register writer in Fast. This subset accumulated about **79,000 more** pending cycles with ML. Time moved elsewhere. A dependent that never appears as a measured retired load also escapes this test. Queueing, changed overlap and downstream instructions can all affect elapsed time. Treat the grouped counts as a breakdown of observed stalls, without assigning saved cycles to individual packets. [Chains](rob_chain.csv) · [Observed register edges](rob_pairs.csv)

## Why is PageRank Kron still behind?

At `0x404438 → 0x40443f` the index predicts the address exactly. The dependent load issues a median of **one cycle** after the field returns in Fast. For 2,048,443 of 2,247,912 gaps, that interval is shorter than the consumer's observed service time even without any inference overhead. Starting from the preceding stream element gives the machine more time.

For the same consumer, moving the fixed policy from commit to completion raised timely rescues from 343,077 to 1,016,181. D32 reached 1,222,265. The neural design still spent 358,128 more pending cycles on the matched edge. Over the entire window, single-line loads cost about 1.236M additional pending cycles. Split loads saved 0.968M. The net increase was 0.268M pending cycles and the full run cost 0.496M additional elapsed cycles. [Issue margins](elements.csv) · [Line widths](rob_lines.csv) · [Earlier trigger comparison](../routing/advance_sites.csv)

BC has a different constraint. One field can serve two loads with very different deadlines. [The two-consumer study](../dual/README.md) tests whether those loads should read the same future element.

## Does adding A improve the program?

Use the fixed completion system as the parent. The [two interventions](effects.csv) distinguish A's use of shared compute from its effect when allowed to issue. The first comparison removes A's local bank, gate and computation. The second runs A but withholds its packets. All comparisons retain the neural root permission and B.

![Adding the local path compared with removing it completely](local_path.png)

| Change in IPC | All windows | BFS Urand | PageRank Kron | SSSP Kron |
|---|---:|---:|---:|---:|
| Enable A completely vs remove A | +0.14% | +2.85% | −0.24% | −0.97% |
| Compute A but mute its packets vs remove A | −0.05% | +0.04% | −0.24% | −0.88% |
| Enable A packets vs mute them | +0.19% | +2.81% | +0.0005% | −0.09% |

Fast plus B alone gained 6.61% over D32. Adding A improved suite IPC by 0.14% with a seed SD of 0.23 percentage points. Only 14 of 40 window-seed pairs improved. The earlier B-only advantage disappears in the suite mean but persists in specific windows. In BFS Urand A helped all five fits. It also cost 20.06% more DRAM traffic there. In both PageRank windows and SSSP, removing A helped every fit.

BFS Urand accounts for 348,479 of A's 395,874 packets per seed. On PageRank Kron A sent only 73 packets on average. Computing A without issuing there still added 128.83M MACs and the system sent 14,201 fewer B children than with A fully removed. Across the suite, the two-path system used 20.08 MACs per load versus 14.73 with A off. Recorded MAC reservation drops rose from 147,123 to 661,078. Gate cost, resource contention and changes in future state all enter these comparisons. Eliminating redundant local addresses alone would leave the cost of invoking A. [Counters](controls.csv) · [Per-fit effects](effects_by_seed.csv)

### Why the two coverage counts cannot be added

Of 6,775,714 Fast gaps, the A-enabled single path alone reached 36,559, the B-enabled single path alone reached 3,712,276 and both reached 16,379. Here the B-enabled control still computes A. The combined run retained 15,778 of the 36,559 A-only opportunities. Overall it reached 502,716 gaps that neither individual execution reached and missed 516,813 from their union. These are outcomes of different closed-loop schedules. A timely line can belong to Fast even when ML changed the schedule.

Removing all A work gives a complementary comparison. Reintroducing A gained 725,991 and lost 706,935 timely outcomes on the Fast-gap cohort, a net increase of 19,056. BFS Urand alone added 20,155 net. PageRank Kron lost 5,535 net despite having very few local packets. This is why we keep a packet-source replay separate from whole-system attribution. [Intersections and residual gaps](crossing.csv)

## Which addresses did each path cover in the original executions?

These measurements classify recorded outcomes. No predictor retrains on a newly assembled trace. First use seed 811's two separate paths to find opportunities among the later original misses. Freeze the load ordinals. Replay the actual addresses in those groups and test the same loads in complete gem5 runs with the other four fits. The discovery label uses the muted-A control for B. The table reports the separate B run with A completely removed.

![Independent address replay and intact execution](address_groups.png)

| Discovery group | Original misses | Fast + A | Fast + B | Fast + A + B | D32 |
|---|---:|---:|---:|---:|---:|
| Fast timely | 683,030 | 96.77% | 89.76% | 89.79% | 90.57% |
| Only A timely | 37,049 | 56.77% | 6.01% | 43.28% | 5.20% |
| Only B timely | 3,713,267 | 0.18% | 81.04% | 80.84% | 79.05% |
| Both paths timely on a Fast gap | 16,461 | 56.97% | 87.99% | 85.61% | 21.54% |
| Remaining | 3,445,234 | 0.75% | 23.17% | 23.56% | 36.07% |

The percentages are timely outcomes in the complete program. In the isolated address replay, first-line availability on A's distinctive group rose from 11.59% with B to 50.20% with both. Each group has its own timeline and the replay uses the run's recorded arrivals. The same physical line can occur in multiple groups. The [replay](repeat_replay.csv) does not measure CPU speed. The [live comparison](repeat_groups.csv) retains all instructions and their dependencies.

The two paths have distinct opportunities. B dominates by count. Running both retains nearly the entire B-group rate but loses 13.49 percentage points on A's group relative to A alone. D32 reaches more of the remaining group. These are repeatable differences on the same addresses. They cannot prove each neural block is necessary.

### Would a simple PC table have known in advance?

![Transferring early opportunities to later program phases](transfer.png)

The second test uses **only early outcomes** to choose the group for each later access. PC, signed line step and line offset in the page won the [early screen](profile_ranking.csv). That combination recognized 98.1% of the later B group but only 120 of 37,049 A opportunities. The [PC overlap check](key_overlap.csv) explains most of the failure. All 33,623 A-only cases in BFS Urand came from PCs absent from the earlier window for that graph. No finer offset history within those earlier PC entries could identify them. This is the performance of the descriptive lookup table. The neural Indicator sees local behavior and feedback. A relevant test of that design is whether it learns useful state quickly when a load appears for the first time.

## Do the current gates help?

In all three interventions we retain compute reservations and relax the score cutoffs. Eligibility, expiration, translation and contention still apply. [Paired effects](effects.csv) measure the full impact at each fit's original issue budget.

| Change | IPC vs parent | IPC vs D32 | DRAM vs parent |
|---|---:|---:|---:|
| Permit local A when scored | +0.03% | +6.80% | +0.26% |
| Permit B roots when scored | +0.64% | +7.45% | +0.87% |
| Permit both | +0.81% | +7.62% | +0.78% |

Opening the root improved suite IPC in all five fits. In BC Kron the system sent 86,112 additional children, raised IPC 5.64% relative to the parent and still finished 9.06% behind D32. CC Urand slowed in every fit, by 1.00% on average. The existing gate restricts some useful requests. Always opening it has a measurable cost on other inputs. The experiments do not support calling the current neural cutoffs essential for suite IPC.

## Which prediction needs a neural score?

![Marginal effects of gate, local and relation interventions](components.png)

Each intervention changes one scoring decision within the same fixed-lead machine. Entries report five-fit geometric IPC changes. The parentheses give the standard deviation in percentage points for the paired change from the parent. DRAM traffic uses D32 as the reference.

| Intervention | IPC vs D32 | IPC vs parent | DRAM vs D32 | MACs per retired load |
|---|---:|---:|---:|---:|
| Parent | +6.759% | Reference | +21.97% | 20.08 |
| A by histogram mass | +6.642% | −0.109% (0.064) | +24.91% | 20.21 |
| A with one temporal head | +6.800% | +0.039% (0.131) | +21.92% | 21.22 |
| A with two temporal heads | +6.891% | +0.124% (0.049) | +21.42% | 22.07 |
| Geometric B ranking, learned abstention | +6.946% | +0.176% (0.104) | +21.57% | 19.99 |
| Geometric B, accept legal offers | +7.219% | +0.431% (0.123) | +22.57% | 20.42 |

### What did two heads change for A?

The local scorer retains the current spatial pattern and attends to four past snapshots. It still reaches the same eight distance bins and has the same maximum degree. IPC improved in all five fits at suite level, by 0.056%, 0.127%, 0.145%, 0.105% and 0.189% over the parent. The effect was positive on 23 of 40 individual runs. Two heads raised IPC by 0.412% on BFS Kron and 0.532% on BFS Urand. Outside BFS and CC the change was only 0.003%.

Two heads issued 312,944 local packets per fit compared with 395,874 for the parent. They cost 359 MACs and 59 isolated cycles on a fresh address score, compared with 43 MACs and nine cycles for the CNN. The [additional 2,068 bytes](../routing/attention/selected.csv) include 1,408 bytes of history, 352 bytes of snapshots, a 128-byte lookup table, 116 bytes of weights and 64 bytes of working space. This is a small measured IPC improvement at a substantial cost per prediction. The different scoring delay and admission pattern can themselves affect IPC. A model comparison alone cannot isolate the learned temporal weights.

### What does 7.22% for B geometry mean?

The system keeps both Indicator networks and the local CNN. When several previous loads could explain the same observed address, the geometric B selector prefers the smallest absolute base displacement and breaks ties by the more recent source. It still needs real operand values and a verified address transform to generate children. The intervention preserves the original time and MAC reservation of a fresh B score.

Changing just the order among accepted keys raised IPC by 0.176% relative to the parent. Removing the neural veto as well raised it further. The parent had 295,706 accepted multi-key decisions per fit. Neural and geometric rankings disagreed on 23,561 of them. The measured advantage over D32 belongs to the entire system, including early reads and the original conventional path. It cannot be attributed to relation attention. [Producer discovery controls](../producer/README.md) also test additional heads and a version that incurs no neural MAC cost.

![IPC and actual head stalls by workload](workloads.png)

[All measurements](scorecard.csv) · [Per training seed](scorecard_by_seed.csv) · [Paired IPC and traffic changes](controls_seeds.csv) · [Audit ledger](run_ledger.csv) · [Whole-window grouping](../transfer/README.md)
