# When does learning a pointer relation help?

**Keep both address paths. Keep the original indicator.** In eight later windows the early-selected plan covered **79,421 ± 1,202 more loads on time** than the original frozen preset. Adding the local path to the pointer path was worth 18,190 net loads. The new plan indicator filtered out too many useful requests. The simplest B control won at the tightest issue budget.

[Four figures in one PDF](Joint-Prefetching.pdf) · [Experimental protocol and commands](methods.md) · [A](a/README.md) · [B discovery](b/README.md) · [B distance](advance/README.md) · [Plan indicator](c/README.md)

![Net gains and budget limits](results.png)

## What counts as a win?

Stride and SPP keep running. The frozen trace contains 7,036,964 demand loads they missed or served late. The original preset with the frozen 21 → 4 → 2 indicator covered 749,118 of these on time. The new plan covered 828,539, moving coverage from **10.65% to 11.77%**. A load counts once, after every missing line qualifies. We gained 83,303 loads and lost 3,882. Timely reach is a replay metric. No IPC, DRAM byte count or physical energy measurement follows from it.

| Policy | Gained | Lost | Net ± seed SD | Net outside PageRank | A + root + child line issues |
|---|---:|---:|---:|---:|---:|
| Original return and fill actions, release commits | 7,508 | 80 | 7,428 | −44 | 0 |
| A alone | 35,812 | 1,677 | 34,135 ± 1,179 | 28,022 | 809,611 |
| B alone | 63,571 | 2,340 | 61,231 ± 1,653 | 55,900 | 1,370,615 |
| **Locked A + B** | **83,303** | **3,882** | **79,421 ± 1,202** | **75,428** | **2,128,513** |
| Best early plan with a second indicator | 53,512 | 3,023 | 50,489 ± 4,768 | 45,660 | 1,533,026 |
| Best early plan with learned root distance | 41,369 | 2,506 | 38,863 ± 1,643 | 33,565 | 1,058,692 |
| All neural heads enabled | 14,098 | 310 | 13,788 ± 525 | 6,503 | 308,454 |

The first row still issues original producer and fill actions. Their timing changes when commit slots become free. The last column excludes those actions. Including them, the locked plan schedules 10.65 million line issues against 8.61 million in the first row. These include requests that could merge or hit. [All comparisons](later_summary.csv) · [Window and seed records](later.csv) · [Exact switches](contrasts.csv)

## What runs on each event?

![Architecture and decision points](architecture.png)

- **A at consumer commit.** The existing admission trace supplies the opportunities. A predicts a forward distance from that load's published history, or passes. The early winner was a four-channel, eight-step causal TCN over per-load feedback with eight four-line bins. A four-entry recent-line filter suppresses repeats.
- **B at a producer commit.** A new stream discovers links across PCs. A consumer query attends to four recent pointer-like operands. An integer check validates candidate displacements. Later producer occurrences consult a small delta memory for the transform. The locked policy reads eight observed producer strides ahead. It uses the returned word plus the learned displacement for the child address. Neither PC pairs nor graph locations are wired into the predictor.
- **C at a candidate plan.** We trained a second MLP with risk and signed-utility heads for A, root and child decisions. Both cuts must pass when enabled. The early winner bypasses this second filter. The original event indicator, conventional traffic and existing producer/fill actions remain active. A and B can independently issue, overlap or decline at different times. There is no target ML share.

The [early pilot](pilot_summary.csv) tested nine root distances including zero. A [five-seed comparison](dev_summary.csv) of 21 joint configurations then selected the maximum mean net on development windows. The [selection script](../../analysis/plan_select.py) derives the five choices from the [candidate settings](options.csv) and development scores alone. In development the winning TCN beat scalar A by only 191 loads. The four-line root buffer tied eight lines in reach on the scalar comparison. A second word from a returned line did not pay for its extra traffic on the learned-distance branch.

## Does A still matter?

Yes. Relative to original producer/fill actions alone, the separate schedules cover **21,563 A-only**, **49,300 B-only** and **6,832 shared** new loads. Adding A to B gains 21,806 loads and loses 3,616. Adding B to A gains 51,712 and loses 6,426. Joint contention means these changes cannot be inferred by summing independent totals. [Paired demand loads](attribution.csv) · [By instruction](instructions.csv) · [All seeds](load_pairs.csv)

**The temporal order is less convincing.** In the same joint replay, shuffled history beat ordered history by 370 ± 1,206. Scalar A trailed by 449 ± 1,027. Predicting only the estimated residual after B added 1,517 ± 1,104. None of those differences exceeds two paired seed SDs. The compact TCN retained 95.8% of the locked net with 17.7k logical bytes for the whole design, down from 24.2k. The [standalone A study](a/README.md) shows that removing the distance histogram nearly eliminates the gain. Its earlier booking convention differs from the joint calendar.

![Controls for the two address paths](ablation.png)

## What B found, and what it missed

BFS BUStep reads a pointer at `0x4042b4` and consumes it at `0x4042be`. CC Afforest uses the value returned at `0x4047ac` plus four bytes at `0x4047cb`. The original detector matched zero of the audited BFS commit anchors and 43,641 CC anchors. The new discovery stream often recognized the relation after the current consumer had already issued. [The timing audit](b/observability.csv) separates recognition, visibility at demand, and enough lead for memory service.

| Later consumer, both graphs | Net vs preset | A-only new loads | B-only new loads | Joint minus minimum-displacement B |
|---|---:|---:|---:|---:|
| BFS `0x4042be` | 53,723 | 16,945 | 33,561 | +10,800 |
| CC `0x4047cb` | 21,249 | 3,731 | 15,634 | −1,634 |

The two PCs account for about 94% of the total net gain. Looking ahead matters. Using the current operand gave +41,703 instead of +79,421. The independent discovery test found fewer distinct matching gap consumers with attention and delta than with minimum displacement, 194,297 versus 196,718. After timing and scheduling, the joint learned plan gained 26,715 and lost 18,361 relative to that same geometric control. It used about 161,000 more A, root and child issues. See [paired controls](paired_summary.csv) and [seed differences](differences.csv).

**Delta memory earned no clear place here.** Attention with a simple displacement vote reached +83,180. Removing delta improved all five seeds by 3,759 ± 1,123 on average. This is a later diagnostic. We kept the early lock for all primary claims. At an extra cap of four requests per 1,024 cycles, learned discovery trailed the geometric control 30,210 to 31,004. At eight they were close, 57,498 to 56,542. At sixteen the learned plan led 77,098 to 69,870. The caps are equal, actual issue counts differ. [Cost and latency sweeps](stress_summary.csv)

## Why the second indicator failed to transfer

The selected 16 → 16 → 2 plan MLP could anticipate a future gap. Its later risk AP was 0.930. Estimating whether this particular launch would help was much harder. Utility AP fell from 0.295 on early development offers to 0.033 on later logged offers, where 0.019 were positive. The learned root-distance head also abstained on a new BFS phase. Its optimistic later coverage rose from 1,881 to 50,660 distinct fragments when forced to choose a distance. A fixed eight strides reached 59,638 under the same logging conditions.

Holding the main address generators fixed, the full second gate reduced issues to 506,602 and net reach to +24,342. A risk-only test at the original risk cutoff gave +70,839 on 1.61 million issues. A smaller gate applied only to the child supplied the best early gated alternative. The [indicator report](c/README.md) separates the fixed-logger AP tests from these live decisions.

![Workload and omitted-program results](windows.png)

Refitting the locked trainable components without each tested program gave +82,533. The all-heads model fell to +10,158. These fits reuse the selected architecture, distance and original frozen admission trace. They test parameter transfer on the available graph runs. Entirely unseen workloads and a new instruction schedule remain untested.

## Decision for discussion

Retain A's per-load distance evidence and B's early root fetch. Compare a compact A with attention-only B against minimum displacement at equal budgets. Keep the original indicator and treat another gate as an optional traffic control. The next question is whether the extra requests save processor time after translation, cache pollution, queueing and outstanding misses are allowed to change demand timing. That requires a separate closed-loop gem5 experiment.
