# Which loads still hold up retirement?

[Figures](Fast-Slow-and-Retirement.pdf) · [Methods and commands](methods.md) · [Paired forecasts](../dual/README.md) · [Previous IPC study](../routing/README.md)

## Why we added an observer to gem5

Does a timely line help the core retire more instructions? We repeated [88 executions](head_audit.csv) with an observer at the head of the O3 reorder buffer. Eight Fast runs provide the reference for two neural designs, each trained with five seeds. All runs use 5M warm-up and 20M measured instructions per window. Fast runs Stride and SPP. Both neural designs keep Fast active.

A **pending cycle** requires three observations. The core retires no micro-op, a load blocks the ROB head, and that load has issued but has no observed data return or executed writeback. Count it only if that load later retires in the interval. The earlier wait proxy used the time from the preceding retirement to that load's retirement. The two metrics can disagree.

![Fast pending cycles and elapsed execution time](retirement.png)

| Mean change from Fast across eight windows | Wait-trained lead | Fixed 32-step lead |
|---|---:|---:|
| IPC | +39.78% | +43.79% |
| Elapsed CPU cycles | −134.18M | −143.48M |
| Earlier retirement wait proxy | −136.03M | −145.70M |
| Pending cycles at the ROB head | −135.34M | −145.04M |

Both designs run the same neural Indicator, spatial A and typed B. The fixed setting reads a future producer field **32 strides ahead**. It has eight output slots. The [wait-trained model](../routing/README.md) learns how far ahead to read. These results compare each design to the same Fast run within a window. [IPC and traffic](controls.csv) · [Elapsed cycle budget](rob_budget.csv)

## Matching the very same loads

A Fast gap is an original no-prefetch L2 miss where Fast was late or missed. We match retired loads by program, ordinal, PC and virtual address. A gap is recovered when the neural system records a timely first use on that load. The other gaps remain unresolved. The table shows mean counts over five fits for the wait-trained model. The last column subtracts Fast from the neural run, so negative values mean fewer blocked cycles.

| Outcome | Loads | Pending cycles per load in Fast | Change in pending cycles |
|---|---:|---:|---:|
| Recovered Fast gaps | 3,648,057 | 38.61 | −136.39M |
| Unresolved Fast gaps | 3,127,657 | 52.84 | +4.49M |
| Outside those Fast gaps | 43,215,407 | 1.51 | −3.44M |

The wait-trained model saved most of its pending cycles on recovered gaps. The unresolved group spent **4.49M more** cycles pending. With the fixed lead, 3,751,118 gaps were recovered and the unresolved group spent **0.64M fewer** cycles pending. Each model changes which loads remain unresolved. These totals describe the distribution of stalls within each run. [Per-load cohorts](rob_cohorts.csv) · [Fast-to-neural outcomes](rob_transitions.csv) · [Sensitivity](unresolved.csv)

**What can we claim?** A load can feed another retired load through a register dependency. In the wait-trained model's unresolved group, loads with such a link in Fast spent about 0.86M fewer cycles pending, even as the group as a whole spent more. This observation alone cannot establish which instructions determined total execution time. It misses some dependencies and does not isolate the effect of an individual prefetch. [Chains](rob_chain.csv) · [Observed register edges](rob_pairs.csv)

## Why does PageRank Kron need an early start?

At `0x404438 → 0x40443f` the index predicts the address exactly. The dependent load issues a median of **one cycle** after the field returns in Fast. For 2,048,443 of 2,247,912 gaps, that interval is shorter than the consumer's observed service time even without any inference overhead. Starting from the preceding stream element gives the machine more time.

For the same consumer, moving the fixed policy from commit to completion raised timely rescues from 343,077 to 1,016,181. In the completion run the matched register edge spent 14.33M fewer cycles pending than in Fast. Across the window, single-line loads spent 17.94M fewer cycles pending and split loads spent 3.01M more. The net reduction in pending cycles was 14.93M. The program used 15.41M fewer elapsed cycles. [Issue margins](elements.csv) · [Line widths](rob_lines.csv) · [Earlier trigger comparison](../routing/advance_sites.csv)

BC has a different constraint. One field can serve two loads with very different deadlines. [The two-consumer study](../dual/README.md) tests whether those loads should read the same future element.

## Does adding A improve the program?

Use the fixed completion system as the parent. The [two interventions](effects.csv) distinguish A's use of shared compute from its effect when allowed to issue. The first comparison removes A's local bank, gate and computation. The second runs A but withholds its packets. All comparisons retain the neural root permission and B.

![Adding the local path compared with removing it completely](local_path.png)

| Change in IPC | All windows | BFS Urand | PageRank Kron | SSSP Kron |
|---|---:|---:|---:|---:|
| Enable A completely vs remove A | +0.14% | +2.85% | −0.24% | −0.97% |
| Compute A but mute its packets vs remove A | −0.05% | +0.04% | −0.24% | −0.88% |
| Enable A packets vs mute them | +0.19% | +2.81% | +0.0005% | −0.09% |

Fast plus B alone gained 43.59% IPC over Fast. Adding A improved suite IPC by 0.14% with a seed SD of 0.23 percentage points. Only 14 of 40 window-seed pairs improved. The earlier B-only advantage disappears in the suite mean but persists in specific windows. In BFS Urand A helped all five fits. It also cost 20.06% more DRAM traffic there. In both PageRank windows and SSSP, removing A helped every fit.

BFS Urand accounts for 348,479 of A's 395,874 packets per seed. On PageRank Kron A sent only 73 packets on average. Computing A without issuing there still added 128.83M MACs and the system sent 14,201 fewer B children than with A fully removed. Across the suite, the two-path system used 20.08 MACs per load versus 14.73 with A off. Recorded MAC reservation drops rose from 147,123 to 661,078. Gate cost, resource contention and changes in future state all enter these comparisons. Eliminating redundant local addresses alone would leave the cost of invoking A. [Counters](controls.csv) · [Per-fit effects](effects_by_seed.csv)

### Why the two coverage counts cannot be added

Of 6,775,714 Fast gaps, the A-enabled single path alone reached 36,559, the B-enabled single path alone reached 3,712,276 and both reached 16,379. Here the B-enabled control still computes A. The combined run retained 15,778 of the 36,559 A-only opportunities. Overall it reached 502,716 gaps that neither individual execution reached and missed 516,813 from their union. These are outcomes of different closed-loop schedules. A timely line can belong to Fast even when ML changed the schedule.

Removing all A work gives a complementary comparison. Reintroducing A gained 725,991 and lost 706,935 timely outcomes on the Fast-gap cohort, a net increase of 19,056. BFS Urand alone added 20,155 net. PageRank Kron lost 5,535 net despite having very few local packets. This is why we keep a packet-source replay separate from whole-system attribution. [Intersections and residual gaps](crossing.csv)

## Which addresses did each path cover in the original executions?

These measurements classify recorded outcomes. No predictor retrains on a newly assembled trace. First use seed 811's two separate paths to find opportunities among the later original misses. Freeze the load ordinals. Replay the actual addresses in those groups and test the same loads in complete gem5 runs with the other four fits. The discovery label uses the muted-A control for B. The table reports the separate B run with A completely removed.

![Independent address replay and intact execution](address_groups.png)

| Discovery group | Original misses | Fast + A | Fast + B | Fast + A + B |
|---|---:|---:|---:|---:|
| Fast timely | 683,030 | 96.77% | 89.76% | 89.79% |
| Only A timely | 37,049 | 56.77% | 6.01% | 43.28% |
| Only B timely | 3,713,267 | 0.18% | 81.04% | 80.84% |
| Both paths timely on a Fast gap | 16,461 | 56.97% | 87.99% | 85.61% |
| Remaining | 3,445,234 | 0.75% | 23.17% | 23.56% |

The percentages are timely outcomes in the complete program. In the isolated address replay, first-line availability on A's distinctive group rose from 11.59% with B to 50.20% with both. Each group has its own timeline and the replay uses the run's recorded arrivals. The same physical line can occur in multiple groups. The [replay](repeat_replay.csv) does not measure CPU speed. The [live comparison](repeat_groups.csv) retains all instructions and their dependencies.

The two paths have distinct opportunities. B dominates by count. Running both retains nearly the entire B-group rate but loses 13.49 percentage points on A's group relative to A alone. These are repeatable differences on the same addresses. They cannot prove each neural block is necessary.

### Would a simple PC table have known in advance?

![Transferring early opportunities to later program phases](transfer.png)

The second test uses **only early outcomes** to choose the group for each later access. PC, signed line step and line offset in the page won the [early screen](profile_ranking.csv). That combination recognized 98.1% of the later B group but only 120 of 37,049 A opportunities. The [PC overlap check](key_overlap.csv) explains most of the failure. All 33,623 A-only cases in BFS Urand came from PCs absent from the earlier window for that graph. No finer offset history within those earlier PC entries could identify them. This is the performance of the descriptive lookup table. The neural Indicator sees local behavior and feedback. A relevant test of that design is whether it learns useful state quickly when a load appears for the first time.

## Do the current gates help?

In all three interventions we retain compute reservations and relax the score cutoffs. Eligibility, expiration, translation and contention still apply. [Paired effects](effects.csv) measure the full impact at each fit's original issue budget.

| Change | IPC vs parent | IPC vs Fast | DRAM vs parent |
|---|---:|---:|---:|
| Permit local A when scored | +0.03% | +43.84% | +0.26% |
| Permit B roots when scored | +0.64% | +44.72% | +0.87% |
| Permit both | +0.81% | +44.95% | +0.78% |

Opening the root improved suite IPC in all five fits. In BC Kron the system sent 86,112 additional children and raised IPC 5.64% relative to the parent. CC Urand slowed in every fit, by 1.00% on average. The existing gate restricts some useful requests. Always opening it has a measurable cost on other inputs. The experiments do not support calling the current neural cutoffs essential for suite IPC.

## Does temporal attention improve A?

![IPC changes when disabling a path, opening a gate or changing A](components.png)

The figure compares the full fixed-lead model with each variant. The table below reverses that comparison to show the gain from changing A alone. B and both gates keep the same configuration. IPC and DRAM changes use the geometric mean across windows, averaged over five fits. Parentheses give the sample standard deviation in percentage points for the paired IPC change.

| Intervention | IPC vs Fast | IPC vs parent | DRAM vs Fast | MACs per retired load |
|---|---:|---:|---:|---:|
| Parent | +43.792% | Reference | +26.38% | 20.08 |
| A with one temporal head | +43.847% | +0.039% (0.131) | +26.33% | 21.22 |
| A with two temporal heads | +43.970% | +0.124% (0.049) | +25.82% | 22.07 |

### What did two heads change for A?

The local scorer retains the current spatial pattern and attends to four past snapshots. It still reaches the same eight distance bins and has the same maximum degree. IPC improved in all five fits at suite level, by 0.056%, 0.127%, 0.145%, 0.105% and 0.189% over the parent. The effect was positive on 23 of 40 individual runs. Two heads raised IPC by 0.412% on BFS Kron and 0.532% on BFS Urand. Outside BFS and CC the change was only 0.003%.

Two heads issued 312,944 local packets per fit compared with 395,874 for the parent. They cost 359 MACs and 59 isolated cycles on a fresh address score, compared with 43 MACs and nine cycles for the CNN. The [additional 2,068 bytes](../routing/attention/selected.csv) include 1,408 bytes of history, 352 bytes of snapshots, a 128-byte lookup table, 116 bytes of weights and 64 bytes of working space. This is a small measured IPC improvement at a substantial cost per prediction. The different scoring delay and admission pattern can themselves affect IPC. A model comparison alone cannot isolate the learned temporal weights.

## Where do retirement stalls and IPC move together?

The figure compares the wait-trained lead with Fast across the eight windows. A shorter wait for data at the head of the ROB can expose stalls elsewhere. Compare the change in pending cycles with the IPC of the whole window.

![IPC and actual head stalls by workload](workloads.png)

[All measurements](scorecard.csv) · [Per training seed](scorecard_by_seed.csv) · [Paired IPC and traffic changes](controls_seeds.csv) · [Audit ledger](run_ledger.csv) · [Whole-window grouping](../transfer/README.md)
