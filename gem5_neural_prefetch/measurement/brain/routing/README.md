# Which producer element should the CPU read next?

[Results and controls](evidence.md) · [Network details](positions.md) · [Methods and commands](methods.md) · [Discussion](discussion.md) · [Figures](Routing-and-Wait.pdf) · [Previous placement study](../lists/README.md)

## Why change A?

In PageRank the CPU reads an index, then uses that value to locate a distant element in another array. A better ranking of the next 32 local lines would still miss almost every address that conventional D32 reached alone. Even with a free choice of trigger and line, that search could reach just **1.36%** of valid D32-only targets across the suite. The root Indicator already approved more than 99% of completed B queries in both PageRank windows.

We kept the three roles and changed what A could name. For a stream reading `index[i]`, A can now predict the **position** `i + d`. The hardware fetches `index[i + d]`. Only when the data returns can B form `base + (index[i + d] << shift)` for each learned consumer. A single field can generate two addresses. Two different elements on the same line can also expose entirely different future lines.

![Indicator, A and B with a future element and early read](producer_path.png)

* **Fast stays on.** Stride and SPP continue to prefetch. D32 is a separate strong conventional baseline that adds table-based traversal.
* **The neural Indicator has two permissions.** A local MLP uses recent need, spatial evidence and B feedback. A root MLP sees the greatest recent need among consumers sharing a read. Both permissions, either or neither can pass. Only observed state changes online. There is no target usage split.
* **A still predicts local lines.** An eight-bin spatial CNN can issue up to four lines. A rejected request can leave an anchor so the predictor can observe a later gap. The alternative position head runs on authorized scaled producer reads. It can use published state from the last matching decision.
* **B learns the relation.** Four-dimensional cross-attention selects a prior producer or abstains. The live engine validates the relation and projects the field address. The completion variant may reuse an earlier neural decision before commit. The speculative read can consume resources even if its instruction never retires.
* **Shared hardware charges real contention in gem5.** The inference model has 32 byte MAC lanes, finite queues and explicit ready times. Translation and the shared L2 issue path remain active. A late result can issue later if the job still has time. Every evaluated policy uses the same packet budget.

[Live decision path](../../../sim/np_ext/brain_path.hh) · [B relation learner](../../../analysis/typed_b.hh) · [A position scorer](../../../analysis/route_position.hh) · [Shared issuer](../../../sim/np_ext/m9_engine.hh)

## What happened in gem5?

**The policy selected on early windows beat Fast in all eight later windows and D32 in five.** It uses a wait-trained MLP to choose a future producer position and can start the read before commit. Its geometric mean IPC gain was **39.78% over Fast** and **3.78% over D32**, with 0.66 percentage points of seed variation against D32.

The strongest comparison at the original hardware budget **kept the neural Indicator, spatial CNN and relation attention**. It used a fixed 32-step lead on scaled relations with the same early launch option. It gained **43.79% over Fast and 6.76% over D32** and beat D32 in six windows. We had already selected this policy in the [early completion screen](advance.json). It came second in the [combined early ranking](combined_early_ranking.csv). We report it separately to avoid changing the selection rule after seeing the later results. A [follow-up matching D32's output queue](#does-output-capacity-explain-the-losses) brought its IPC advantage to 6.89% with the same six wins.

![IPC and quality of the early winner](scorecard.png)

The [scorecard](scorecard.csv) covers eight later checkpoint windows of five graph algorithms. Each neural configuration uses the same weights and settings across programs within a seed. All five fits of the selected design gained suite IPC against D32. At the level of individual windows and seeds it won **24 of 40** pairs. Fixed 32 at completion won **30 of 40**. No evaluated primary configuration beat D32 in every window.

| Later workload | D32 IPC | Wait MLP IPC | Wait MLP vs D32 | Fixed 32 at completion vs D32 |
|---|---:|---:|---:|---:|
| BFS Kron | 0.7690 | 0.8418 | +9.47% | +9.40% |
| BFS Urand | 0.2856 | 0.3265 | +14.30% | +14.43% |
| PageRank Kron | 0.5289 | 0.5211 | −1.47% | −1.30% |
| PageRank Urand | 0.3249 | 0.3300 | +1.57% | +6.54% |
| CC Kron | 0.4245 | 0.5103 | +20.21% | +20.18% |
| CC Urand | 0.7101 | 0.8480 | +19.43% | +19.50% |
| BC Kron | 0.4466 | 0.3557 | −20.35% | −13.91% |
| SSSP Kron | 0.9527 | 0.8966 | −5.89% | +3.68% |

[All later comparisons](adaptive_summary.csv) · [By window](adaptive_windows.csv) · [By seed](adaptive_seeds.csv) · [2,120 audited gem5 runs](run_ledger.csv)

## Which change paid off?

**Starting sooner helped more than learning how far to go.** With the original 32-step lead and four-cycle spacing, allowing an already authorized read at the producer's completion improved IPC by **3.54% ± 0.14 points** over waiting for commit. Both PageRank windows gained more than 14% in this paired test. The same timing change with the wait MLP gained **2.05% ± 0.20 points**. The wait MLP finished **2.79% ± 0.49 points behind** the fixed completion policy. The latter saves 558 packed bytes and averages 20.08 MACs per load, compared with 28.75 for the wait MLP.

| Choice of scaled producer | IPC vs D32 | Accuracy | Timeliness | Fast gap recovery | DRAM vs D32 |
|---|---:|---:|---:|---:|---:|
| D32 | reference | 66.52% | 81.82% | 60.36% | reference |
| Timely target, one attention head | −4.93% | 47.83% | 70.85% | 39.41% | +17.00% |
| Timely target, MLP | −4.60% | 48.19% | 70.17% | 39.72% | +16.88% |
| Wait MLP at commit | +1.69% | 48.79% | 68.86% | 45.54% | +17.71% |
| Wait MLP with completion | +3.78% | 52.22% | 75.57% | 53.84% | +21.40% |
| Fixed 32 with completion | +6.76% | 50.51% | 72.41% | 55.36% | +21.97% |

![Later performance of the early choices](adaptive_ipc.png)

In BC the wait MLP used an average lead of 22.03 and reused a previous position on 91.99% of queries. At `0x4043ca` it reached 140,774 Fast gaps on time, against 157,809 for fixed completion and 178,918 for D32. The matched wait penalty against D32 was 7.14M cycles with the MLP and 4.32M at fixed 32. At `0x4043e9` it reached 59,120 gaps versus 74,119 and 93,957. Both consumers remain important. A short lead, stale reuse and accumulated queue delay can make a position less useful. These counts do not isolate a single cause.

On PageRank Kron at `0x40443f`, fixed 32 at commit reached 343,077 of the Fast gaps. Moving the same policy to completion reached 1,016,181. D32 reached 1,222,265. On PageRank Urand the fixed completion policy reached 186,781 fewer gaps at that PC than D32 yet recorded 3.75M fewer wait cycles. In SSSP at `0x4046fa`, the wait MLP recovered 293,513 gaps versus 317,470 for fixed completion. The difference in wait relative to D32 changed from −0.29M cycles for fixed completion to +1.44M with the wait MLP.

[Per-PC control](control_sites.csv) · [Pooled root](held_sites.csv) · [Fixed completion](advance_sites.csv) · [Wait MLP](adaptive_sites.csv)

## Did it help the loads that waited longer?

The selected policy gained 3,733,076 timely loads and lost 73,158 relative to Fast, for **3,659,918 net** per seed. D32 gained 4,183,688 and lost 64,431, for **4,119,257 net**. Across all original no-prefetch L2 misses this yields 55.01% timely coverage for ML and 60.83% for D32. In the table below a gap is a load that was late or missed under Fast.

| Timely on this Fast gap | Loads | Mean original wait | ML minus D32 wait |
|---|---:|---:|---:|
| Only ML | 929,734 | 58.68 cycles | −54.94M cycles |
| Only D32 | 1,371,575 | 39.08 cycles | +50.88M cycles |
| Both | 2,718,324 | 32.15 cycles | +0.01M cycles |
| Neither | 1,756,081 | 64.50 cycles | −9.07M cycles |
| Outside these gaps | 43,215,407 | 1.72 cycles | +2.59M cycles |

![Original wait and the same loads under each policy](retirement.png)

The [fixed completion comparison](completion_wait.csv) helps explain the ranking. Its ML-only group contains 812,590 loads, fewer than the wait MLP's 929,734. Yet its D32-only group also shrinks to 1,151,371. The extra waiting on those D32-only loads drops from 50.88M to 35.81M cycles. Using a learned lead expands the first group and gives up more on the second. Each comparison forms its own cohorts.

The ML-only group was smaller and had a longer mean wait under Fast. Among gaps where neither was timely, 268,792 went from a D32 miss to a late ML merge, with 16.86M less aggregate wait. In the opposite direction 269,176 went from late to miss, with 10.72M more wait. A binary timely metric hides both transitions.

The selected policy used **11.05M fewer elapsed cycles** and accumulated **10.53M fewer cycles of measured retirement wait** than D32 across 160M instructions per seed. These are differences between whole executions. Timing, overlap and queue contention can move delays to other instructions. The data do not identify the critical path or assign saved cycles to a particular prefetch. [Cohorts](selected_wait.csv) · [Outcome pairs](selected_outcomes.csv) · [Wait definition](methods.md#what-we-counted)

## How much did the hardware do?

The selected policy produced 324,539 local-only, 12,497,629 root-only, 56,513 joint and 3,911,912 neither decisions at commit per seed. These are permissions. Actual packets split into 408,124 local, 845,526 root and 7,998,370 child requests. The 8.06M plans launched at completion are **included** in 14.89M root plans. Many plans find a resident or in-flight line. A position choice is part of an authorized scaled root plan.

| Metric over the later suite | Conventional D32 | Wait MLP with completion | Fixed 32 with completion |
|---|---:|---:|---:|
| DRAM bytes per KI vs Fast | +3.62% | +25.79% | +26.38% |
| All-prefetcher accuracy | 61.14% | 51.03% | 49.68% |
| All-prefetcher timeliness | 84.67% | 79.56% | 76.68% |
| Mean read queue length | 7.66 | 8.30 | 8.52 |
| L2 MSHR blocked cycles per KI | 1.23 | 1.20 | 0.38 |
| Full output queue drops | 86,785 | 174,931 | 85,865 |
| Initial translation hits / misses | 40.07M / 11.09M | 25.77M / 10.37M | 25.55M / 11.19M |
| Translation rejections | 37,014 | 516,897 | 646,892 |
| Busy-time demand miss concurrency | 2.66 | 3.28 | 3.16 |
| Average MAC lane utilization | — | 13.80% | 9.92% |
| Logical bytes above Fast, packed | 9,292 | 33,721 | 33,163 |

D32 has 32 output slots. The main neural policies use eight. The packet budget is identical. See the [queue control](#does-output-capacity-explain-the-losses). The [conventional estimate](../../traversal/hardware.csv) and [neural ledger](blocks/cost.csv) use different fields and packing. The wide neural estimates are 39,179 and 38,492 bytes respectively. Extra ports for completion, SRAM organization, physical area, clock frequency and power remain unmeasured.

The wait MLP reused a lead on 82.86% of 13.43M position queries. Another 4.93% fell back to 32 when the result was pending or compute was unavailable. A fresh calculation averaged 24.27 cycles including MAC waiting, versus 15 from idle. Averaged across all position queries the additional delay was 2.96 cycles.

## Does output capacity explain the losses?

The original 8-slot output queue dropped 174,931 eligible proposals per seed in the wait model. PageRank Urand alone contributed 121,718. We repeated the two leading completion policies with the **same 32 output slots as D32**. We kept the decision and MAC queues at eight, launch spacing at four cycles and the total handoff budget at two per 16 cycles. We changed no weights or thresholds.

![Output queue sweep and later results](capacity.png)

| Completion policy | Queue | IPC vs Fast | IPC vs D32 | Wins vs D32 | Full queue drops | DRAM vs D32 |
|---|---:|---:|---:|---:|---:|---:|
| Wait MLP | 8 | +39.78% | +3.78% | 5/8 | 174,931 | +21.40% |
| Wait MLP | 32 | +40.32% | +4.18% | 5/8 | 966 | +21.44% |
| Fixed 32 | 8 | +43.79% | +6.76% | 6/8 | 85,865 | +21.97% |
| Fixed 32 | 32 | +43.97% | +6.89% | 6/8 | 1,015 | +22.14% |

With fixed lead, the extra 24 entries cost **618 packed bytes** and gained 0.12% ± 0.09 points against the original queue. With the MLP, the gain was 0.39% ± 0.23 points, including +2.92% on PageRank Urand. The number of windows beating D32 stayed the same for both. In the fixed policy, BC still trailed by 13.36% and PageRank Kron by 1.24%. Most dropped requests disappeared without removing these remaining IPC deficits.

The [early screen](capacity_screen.csv) also tested 16 slots. Every 8-slot repeat reproduced the earlier counter and per-load wait digests. We chose 32 for the later control to match D32's capacity regardless of the early results. The added queue storage is counted above the original design. A wider duplicate search may cost area or delay beyond the bit estimate. [All results](capacity_summary.csv) · [Per seed](capacity_seeds.csv) · [Cost](capacity_cost.csv)

## How far did it transfer?

With PageRank excluded from reporting, the selected policy gained 5.07% over D32. Removing BC yielded +7.78%. Removing BFS and CC together yielded **−6.96%**. Fixed completion also fell below D32 without BFS and CC, at −1.57%. The advantage concentrates in those two algorithms.

Refitting only the wait head without the evaluated algorithm gave **+1.99% ± 0.32 points against D32**. Relative to the common fit the loss was 1.72% ± 0.81 points, with PageRank Kron and Urand down 7.63% and 5.97% respectively. All graphs of the held-out algorithm were excluded from its refit. The rest of the architecture and upstream models were fixed. [Omitted fits](blocks/omit.csv) · [Live results](adaptive_windows.csv)

The practical next reference is the simpler fixed completion policy. The early-selected MLP remains the primary measurement. The evidence supports continued work on shared reads and timing. It does not establish that every neural component is necessary. The [whole-workload study](../transfer/README.md) compares Fast alone with A, B and the two together on intact executions. It keeps the workloads where D32 wins.

## A single lead across all programs

Each later window measures 20 million committed instructions after a 5 million instruction warm-up. We compare matched inputs and checkpoints. Each ML configuration uses one model per training seed across the entire suite. The five seeds vary the training initialization. The eight windows cover five graph algorithms. These are temporal tests on previously studied workloads.

| Supplement to Fast | IPC vs Fast | IPC vs D32 | Wins vs D32 | Accuracy | Timeliness | Fast gaps recovered | DRAM vs D32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Conventional D32 | +34.69% | reference | — | 66.52% | 81.82% | 60.36% | reference |
| Prior neural list | +34.27% | −0.31% | 5/8 | 42.92% | 60.80% | 31.20% | +15.69% |
| Pooled root, 32 steps | +38.88% | +3.11% | 5/8 | 42.14% | 61.64% | 32.64% | +18.43% |
| 16 steps, one-cycle spacing | +30.98% | −2.75% | 4/8 | 30.75% | 52.47% | 16.07% | +18.06% |
| 48 steps, four-cycle spacing | +40.78% | +4.52% | 5/8 | 50.84% | 70.92% | 50.41% | +19.17% |
| 64 steps, four-cycle spacing | +35.73% | +0.77% | 5/8 | 56.42% | 79.24% | 54.39% | +18.53% |

![Producer lead and launch spacing](lead.png)

The early selection prioritized the number of wins, then the worst IPC ratio, geometric mean IPC and lower traffic. That picked 48 steps. Across [48 paired executions](fixed_check.csv) the fixed position override reproduced the same elapsed time, DRAM bytes, issue, use and late counts, total load wait and per-load wait digest as the 48-step policy. The two implementations share an integer log bucket in the root gate. They give one operating point. The geometric mean alone favored 16 with one-cycle spacing. Their later results diverged. At 48 steps, PageRank Urand moved ahead of D32 but SSSP fell behind. At 64, accuracy, timeliness and gap recovery all improved while the IPC advantage shrank to 0.77%.

BC puts the tradeoff in sharper terms. At 48 steps, useful accuracy was 45.28% versus D32's 41.55%, and timeliness was 87.84% versus 77.26%. Yet the learned system recovered fewer Fast gaps and lost 21.16% IPC. A high fraction of useful and timely packets can coexist with important unserved demand.

IPC and traffic use geometric ratios across windows within each seed. Accuracy counts timely first uses per supplemental issue. Timeliness divides those uses by timely uses plus late demand merges. Gap recovery counts original Fast late or missed loads that became timely on the fixed no-prefetch miss cohort. Traffic counts DRAM bytes per thousand instructions. Packet metrics and committed-load coverage have different denominators.

## Where the learned decisions helped

The clearest change in the first screen came from showing the root network the needs of both consumers. On a shared read, the first consumer might already be covered while the second still waits. With the local gate fixed, pooling improved IPC by 5.26% ± 1.20 points. Most of that gain came from BC. Holding pooling fixed, replacing the local gate changed IPC by only 0.014% ± 0.131 points.

Temporal attention over A's past histograms added 27 isolated cycles and 2,016 bytes. With the same pooled root, it changed IPC by −0.004% ± 0.150 points. Attention over four past B offers at the local Indicator also failed to improve equal-count reach. We kept the spatial CNN, small MLP gates and B's relation attention. [See the paired controls and hardware costs](evidence.md).

The first pooled configuration gained 2,302,946 timely loads and lost 67,948 relative to Fast, a net increase of 2,234,998 per seed. Its supplemental packets were less accurate and timely than D32's. But in 340,756 Fast gaps where D32 missed and ML was late, the observed wait fell by 20.13 million cycles in aggregate. Other transitions offset much of that difference. The entire execution took 5.55 million fewer CPU cycles across 160 million instructions per seed. [Wait decomposition](evidence.md#why-fewer-timely-loads-can-coincide-with-faster-execution)

## Learning a future index position

The first label gives shared credit to a position that would have reached a real future consumer in time. On 114,688 sampled later edge offers the 32-step reference reached 2,788 distinct residual targets. Fixed 48 reached 10,562. A four-unit MLP reached 7,644 ± 333, one head 7,005 ± 142 and two heads 6,505 ± 372. Even before charging its own delay the MLP reached only 8,256. These counts assume a fixed shadow timeline.

![Producer positions on calibration and later replay](positions.png)

SSSP illustrates the transfer problem. The MLP chose eight steps on 12,420 of 16,384 later queries on average and 48 steps fewer than five times. It reached 402 targets versus 2,603 at fixed 48. In BC it reached 339 against 16. In a separate refit omitting each algorithm, the MLP still did better than the recalibrated constant on BC, CC and PageRank and much worse in SSSP. The BFS sample contained no reachable residual targets for this head. [Models](fields/choice.json) · [All windows](fields/summary.csv) · [Omission test](fields/omit.csv)

## Learn from exposed wait

The second training signal compares six executions at fixed leads of 16, 32, 48, 64, 96 and 128. Align the same subsequent retired loads and measure their wait in each execution. A gets credit for choosing leads with lower wait than the mean. The label includes changes to the entire execution. A current input contains only information already available to hardware.

The [240 scored fits](blocks/screen.csv) selected a four-unit MLP with a 1,024-cycle horizon, learning rate 0.01 and 12 epochs. Python and C++ picked the same lead on 66,607 calibration queries for every seed. The selected actions had a geometric wait ratio of **0.913 ± 0.003** to the best fixed action under this criterion, 32 steps. The best two-head fit reached 0.917. This comparison covers seven windows with eligible calibration anchors.

![Which inputs change A's decisions](adaptive_proxy.png)

Holding the weights fixed, using only producer features raised that ratio to 1.007. Keeping only consumer features gave 1.035. Removing timing yielded 0.954 and removing B uses gave 0.918. These [perturbations](blocks/sensitivity.csv) show what the network used. The offline score joins intervals from different executions and cannot establish an 8.7% IPC gain.

The MLP costs 276 MACs, nine issue cycles and 15 cycles to a fresh result. It adds 398 packed bytes over the 33,126-byte pooled design. Saving a lead alongside a grant brings the addition to 558 bytes, and enabling completion reads brings it to 595 bytes. These estimates include histories, weights and queued snapshots. SRAM ports, area, energy and timing closure remain unmeasured. [Storage](blocks/cost.csv) · [Timing](blocks/timing.csv) · [Assumptions](../storage.md)
