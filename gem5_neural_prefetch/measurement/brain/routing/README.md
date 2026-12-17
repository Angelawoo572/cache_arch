# Which producer element should the CPU read next?

[Results and controls](evidence.md) · [Network details](positions.md) · [Methods and commands](methods.md) · [Discussion](discussion.md) · [Figures](Routing-and-Wait.pdf) · [Previous placement study](../lists/README.md)

## Why change A?

In PageRank the CPU reads an index, then uses that value to locate a distant element in another array. On the measured Fast timeline, a predictor free to choose any recent committed load and any of the next 32 lines could reach just **4.52% of valid Fast gaps** in time. The [local reach analysis](span.csv) gives 0.63% for PageRank Kron and 91.89% for BFS Urand. The root Indicator already approved more than 99% of completed B queries in both PageRank windows.

We kept the three roles and changed what A could name. For a stream reading `index[i]`, A can now predict the **position** `i + d`. The hardware fetches `index[i + d]`. Only when the data returns can B form `base + (index[i + d] << shift)` for each learned consumer. A single field can generate two addresses. Two different elements on the same line can also expose entirely different future lines.

![Indicator, A and B with a future element and early read](producer_path.png)

* **Fast stays on.** Stride and SPP continue to prefetch.
* **The neural Indicator has two permissions.** A local MLP uses recent need, spatial evidence and B feedback. A root MLP sees the greatest recent need among consumers sharing a read. Both permissions, either or neither can pass. Only observed state changes online. There is no target usage split.
* **A still predicts local lines.** An eight-bin spatial CNN can issue up to four lines. A rejected request can leave an anchor so the predictor can observe a later gap. The alternative position head runs on authorized scaled producer reads. It can use published state from the last matching decision.
* **B learns the relation.** Four-dimensional cross-attention selects a prior producer or abstains. The live engine validates the relation and projects the field address. The completion variant may reuse an earlier neural decision before commit. The speculative read can consume resources even if its instruction never retires.
* **Shared hardware charges real contention in gem5.** The inference model has 32 byte MAC lanes, finite queues and explicit ready times. Translation and the shared L2 issue path remain active. A late result can issue later if the job still has time. Every evaluated policy uses the same packet budget.

[Live decision path](../../../sim/np_ext/brain_path.hh) · [B relation learner](../../../analysis/typed_b.hh) · [A position scorer](../../../analysis/route_position.hh) · [Shared issuer](../../../sim/np_ext/m9_engine.hh)

## What happened in gem5?

**Both completion policies improved IPC over Fast in all eight later windows.** The archived [wait MLP](adaptive.json) chooses a future producer position and can start the read before commit. Its geometric mean IPC gain was **39.78% ± 0.88 percentage points** across five training seeds. It won all 40 window and seed pairs. The [fixed completion policy](advance.json) uses a 32-step lead for scaled relations and the same neural Indicator, spatial CNN and relation attention. Its mean IPC gain over Fast was **43.79%**.

![IPC and request quality of the wait MLP](scorecard.png)

| Later workload | Fast IPC | Wait MLP IPC | Wait MLP vs Fast | Fixed 32 at completion vs Fast |
|---|---:|---:|---:|---:|
| BFS Kron | 0.765 | 0.842 | +10.06% | +9.99% |
| BFS Urand | 0.283 | 0.326 | +15.18% | +15.31% |
| PageRank Kron | 0.372 | 0.521 | +39.98% | +40.23% |
| PageRank Urand | 0.230 | 0.330 | +43.27% | +50.29% |
| CC Kron | 0.320 | 0.510 | +59.43% | +59.39% |
| CC Urand | 0.584 | 0.848 | +45.31% | +45.41% |
| BC Kron | 0.218 | 0.356 | +63.03% | +76.22% |
| SSSP Kron | 0.590 | 0.897 | +51.98% | +67.43% |

The [scorecard](scorecard.csv) and [window results](adaptive_windows.csv) cover later checkpoint windows of five graph algorithms. Each policy uses one set of weights and settings across programs within a seed. The [combined early ranking](combined_early_ranking.csv) uses Fast as its reference. The configurations in this report are the ones evaluated in the original runs, preserved when recomputing that ranking.

## Which change paid off?

**Starting sooner helped more than learning how far to go.** With the original 32-step lead and four-cycle spacing, allowing an already authorized read at the producer's completion improved IPC by **3.54% ± 0.14 points** over waiting for commit. Both PageRank windows gained more than 14% in this paired test. The same timing change with the wait MLP gained **2.05% ± 0.20 points**. The wait MLP finished **2.79% ± 0.49 points behind** the fixed completion policy. The latter saves 558 packed bytes and averages 20.08 MACs per load, compared with 28.75 for the wait MLP.

| Scaled producer at completion | IPC vs Fast | Accuracy | Timeliness | Fast gap recovery | DRAM vs Fast |
|---|---:|---:|---:|---:|---:|
| Wait MLP | +39.78% | 52.22% | 75.57% | 53.84% | +25.79% |
| Fixed 32 | +43.79% | 50.51% | 72.41% | 55.36% | +26.38% |

![Later performance of the early choices](adaptive_ipc.png)

In BC the wait MLP used an average lead of 22.03 and reused a previous position on 91.99% of queries. At `0x4043ca` it reached 140,774 Fast gaps on time, compared with 157,809 for fixed completion. At `0x4043e9` the two figures were 59,120 and 74,119. A short lead, stale reuse and accumulated queue delay can all make a position less useful. These counts do not isolate a single cause.

On PageRank Kron at `0x40443f`, fixed 32 at commit reached 343,077 Fast gaps. Moving the same policy to completion reached 1,016,181. In SSSP at `0x4046fa`, the wait MLP recovered 293,513 gaps versus 317,470 for fixed completion.

## Did it help the loads that waited longer?

The wait MLP gained 3,733,076 timely loads and lost 73,158 relative to Fast, for **3,659,918 net** per seed. Across all original no-prefetch L2 misses this yields 55.01% timely coverage. Gap recovery uses a narrower denominator of late and missed loads under Fast.

![Wait on the same retired loads under Fast and ML](retirement.png)

For each policy we follow the same retired loads under Fast and ML. The [wait MLP](selected_wait.csv) and [fixed completion](completion_wait.csv) can recover different sets of Fast gaps. Each table records the original wait, the wait with ML and their difference on recovered gaps, unresolved gaps and loads outside that cohort.

The wait MLP used **134.18M fewer elapsed cycles** and accumulated **136.03M fewer cycles of measured retirement wait** than Fast across 160M instructions per seed. Timing, overlap and queue contention can move delays to other instructions. The [wait proxy](methods.md#what-we-counted) includes time before issue. It cannot identify the critical path or assign saved cycles to a particular prefetch.

## How much did the hardware do?

The selected policy produced 324,539 local-only, 12,497,629 root-only, 56,513 joint and 3,911,912 neither decisions at commit per seed. These are permissions. Actual packets split into 408,124 local, 845,526 root and 7,998,370 child requests. The 8.06M plans launched at completion are **included** in 14.89M root plans. Many plans find a resident or in-flight line. A position choice is part of an authorized scaled root plan.

| Metric over the later suite | Wait MLP with completion | Fixed 32 with completion |
|---|---:|---:|
| DRAM bytes per KI vs Fast | +25.79% | +26.38% |
| All-prefetcher accuracy | 51.03% | 49.68% |
| All-prefetcher timeliness | 79.56% | 76.68% |
| Mean read queue length | 8.30 | 8.52 |
| L2 MSHR blocked cycles per KI | 1.20 | 0.38 |
| Full output queue drops | 174,931 | 85,865 |
| Initial translation hits / misses | 25.77M / 10.37M | 25.55M / 11.19M |
| Translation rejections | 516,897 | 646,892 |
| Busy-time demand miss concurrency | 3.28 | 3.16 |
| Average MAC lane utilization | 13.80% | 9.92% |
| Logical bytes above Fast, packed | 33,721 | 33,163 |

The main neural policies use eight output slots and the same packet budget. See the [queue control](#does-output-capacity-explain-the-losses) and [neural ledger](blocks/cost.csv). The wide neural estimates are 39,179 and 38,492 bytes respectively. Extra ports for completion, SRAM organization, physical area, clock frequency and power remain unmeasured.

The wait MLP reused a lead on 82.86% of 13.43M position queries. Another 4.93% fell back to 32 when the result was pending or compute was unavailable. A fresh calculation averaged 24.27 cycles including MAC waiting, versus 15 from idle. Averaged across all position queries the additional delay was 2.96 cycles.

## Does output capacity explain the losses?

The original 8-slot output queue dropped 174,931 eligible proposals per seed in the wait model. PageRank Urand alone contributed 121,718. We repeated the two leading completion policies with **32 output slots**. We kept the decision and MAC queues at eight, launch spacing at four cycles and the total handoff budget at two per 16 cycles. We changed no weights or thresholds.

![Output queue sweep and later results](capacity.png)

| Completion policy | Queue | IPC vs Fast | Full queue drops | DRAM vs Fast |
|---|---:|---:|---:|---:|
| Wait MLP | 8 | +39.78% | 174,931 | +25.79% |
| Wait MLP | 32 | +40.32% | 966 | +25.83% |
| Fixed 32 | 8 | +43.79% | 85,865 | +26.38% |
| Fixed 32 | 32 | +43.97% | 1,015 | +26.56% |

With fixed lead, the extra 24 entries cost **618 packed bytes** and gained 0.12% ± 0.09 points against the original queue. With the MLP, the gain was 0.39% ± 0.23 points, including +2.92% on PageRank Urand. The larger queue removed most drops with little change in suite IPC.

The [early screen](capacity_screen.csv) also tested 16 slots. Every 8-slot repeat reproduced the earlier counter and per-load wait digests. The later control used the largest queue regardless of the early results. A wider duplicate search may cost area or delay beyond the bit estimate. [All results](capacity_summary.csv) · [Per seed](capacity_seeds.csv) · [Cost](capacity_cost.csv)

## How far did it transfer?

Refitting only the wait head without the evaluated algorithm gave **+37.37% against Fast**. Relative to the common fit the loss was 1.72% ± 0.81 points, with PageRank Kron and Urand down 7.63% and 5.97% respectively. All graphs of the held-out algorithm were excluded from its refit. The rest of the architecture and upstream models were fixed. [Omitted fits](blocks/omit.csv) · [Live results](adaptive_windows.csv)

The [whole-workload study](../transfer/README.md) compares Fast alone with A, B and the two together on intact executions. The data here support continued work on shared reads and timing. They do not establish that every neural component is necessary.

## A single lead across all programs

![Producer lead and launch spacing](lead.png)

| Supplement to Fast | IPC vs Fast | Accuracy | Timeliness | Fast gaps recovered | DRAM vs Fast |
|---|---:|---:|---:|---:|---:|
| Prior neural list | +34.27% | 42.92% | 60.80% | 31.20% | +19.88% |
| Pooled root, 32 steps | +38.88% | 42.14% | 61.64% | 32.64% | +22.72% |
| 16 steps, one-cycle spacing | +30.98% | 30.75% | 52.47% | 16.07% | +22.34% |
| 48 steps, four-cycle spacing | +40.78% | 50.84% | 70.92% | 50.41% | +23.49% |
| 64 steps, four-cycle spacing | +35.73% | 56.42% | 79.23% | 54.39% | +22.82% |

Across [48 paired executions](fixed_check.csv) the fixed position override reproduced the same elapsed time, DRAM bytes, issue, use and late counts, total load wait and per-load wait digest as the 48-step policy. The two implementations share an integer log bucket in the root gate. At 64 steps, accuracy, timeliness and gap recovery all improved while IPC fell relative to 48 steps.

BC shows the tradeoff. At 48 steps, 87.84% of demand matches were timely and IPC rose 61.37% over Fast. At 64 steps, timeliness reached 96.26%, while gap recovery fell from 52.38% to 40.52% and the IPC gain fell to 35.95%. [Window measurements](lead_windows.csv)

IPC and traffic use geometric ratios across windows within each seed. Accuracy counts timely first uses per supplemental issue. Timeliness divides those uses by timely uses plus late demand merges. Gap recovery counts original Fast late or missed loads that became timely on the fixed no-prefetch miss cohort. Traffic counts DRAM bytes per thousand instructions.

## Where the learned decisions helped

The clearest change in the first screen came from showing the root network the needs of both consumers. On a shared read, the first consumer might already be covered while the second still waits. With the local gate fixed, pooling improved IPC by 5.26% ± 1.20 points. Most of that gain came from BC. Holding pooling fixed, replacing the local gate changed IPC by only 0.014% ± 0.131 points.

Temporal attention over A's past histograms added 27 isolated cycles and 2,016 bytes. With the same pooled root, it changed IPC by −0.004% ± 0.150 points. Attention over four past B offers at the local Indicator also failed to improve equal-count reach. We kept the spatial CNN, small MLP gates and B's relation attention. [See the paired controls and hardware costs](evidence.md).

The first pooled configuration gained 2,302,946 timely loads and lost 67,948 relative to Fast, a net increase of 2,234,998 per seed. [Wait decomposition](evidence.md#why-fewer-timely-loads-can-coincide-with-faster-execution)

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
