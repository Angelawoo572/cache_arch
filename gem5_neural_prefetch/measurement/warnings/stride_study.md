# M10 supplement · What does a native Stride break tell us?

[Return to the combined Conventional study](README.md). This diagnostic restricts residual demands to the original NoPF L2-miss cohort. The main analysis uses all Fast loads.

**Yes, for a subset of demands. A change in stride is a narrow trigger.** In the 16 GAP windows, the first observed break after a confident Stride match accounted for 2.00% of the stall weight that Stride and SPP left behind. The larger opportunity was to ask, at a load's commit, whether a later access at this PC would still be waiting for memory.

At 32 loads of lookahead, the full probe flagged **58.30% of sampled residual stall weight** with at least 144 cycles of lead when allowed to select the highest-scoring 10% in each later window. A simpler 15-input probe reached 59.84% in an exploratory comparison. The difficult part was keeping the alert rate near 10% on workloads the predictor had yet to see.

These are offline warnings from new gem5 traces. An alert names a stream and a risk. M10 does not supply the future line to hardware, issue learned requests, or measure neural IPC.

[Experiment protocol and reproduction](methods.md) · [Demand classification](failures.md) · [New gem5 captures](captures.csv) · [Micro controls](micro_native.csv) · [M9 reference](../traversal/results/README.md)

## 1. Where a stride warning can help

![Residual stall distribution and opportunity at native first breaks](opportunity.png)

We restored the same Fast B2 checkpoints on Sacramento and captured 92,796,399 committed loads and 29,274,539 native Stride calculations. The original timing, cache, fill, prefetch and pressure streams match the M9 records byte for byte in all 16 GAP windows and both micro controls. The new trace observes confidence, stride and generated candidates before queue filtering. We also collected architectural values in the same execution.

There are two ways to describe a change.

* **Program order.** At one load PC, three equal virtual-line moves followed by a different move account for 2.32% of the remaining stall weight. Histories outside the short categories account for 93.64%. Those histories may still contain longer patterns. SPP supplied 6,086 of the 16,345 timely first uses on stable breaks. A change in stride alone would have interrupted useful conventional work.
* **Native observation order.** After a confident matched step, we observed 151,919 first breaks with a committed owner. Of these, 27,780 still took the expected virtual step in program order. The native prefetcher works on a filtered, out-of-order sequence of physical lines. In the fixed-stride control all 682 native breaks kept the programmed virtual step. In CSR all 183 did. The two definitions count different events.

Only 74,481 first breaks were also Fast gaps in the original NoPF L2-miss cohort. They carried 10.65M of 533.27M residual stall cycles. Of those 74,481 loads, 21,092 remained gaps in the D32 table execution. In contrast, **94.30% of all Fast residuals produced no new Stride candidate at their own notification**. That statistic describes the notification at the demand. A previous request could already have targeted the line.

Looking back up to one, eight and 32 matched native steps leaves at least 144 cycles before 20,942, 55,659 and 55,667 respective gap targets. These counts allow perfect selection among eligible triggers. The opportunity nearly saturates at eight native steps.

[Per-window native counts](native.csv) · [Program-order counts](failure_summary.csv) · [Per-window classification](failure_windows.csv)

## 2. What information improves an early warning?

![Cumulative input comparisons for native and commit-time predictions](inputs.png)

A small gradient-boosted tree ensemble measured information content before choosing a neural architecture. We trained on the earlier region of each program and graph, then scored the eight later regions. The two tasks have different positive rates, so compare rows within a panel. AP means average precision.

| At eight steps | PC only | Through timing | Through feedback | Add semantics | All inputs |
|---|---:|---:|---:|---:|---:|
| Native first-break AP | 13.01% | 20.59% | 20.35% | 20.35% | 20.23% |
| Future Fast-gap AP at commit | 23.56% | 28.77% | 32.78% | 34.60% | 32.87% |

**Native warning.** A Level 1 reaction sees the mismatch after issue. For advance warning, the same-PC history probe already captured most of the signal. Adding the latest retired value and a short writer signature did little for first-break AP. Restricting each tree to three leaves yielded 21.92% AP with history, compared with 20.35% for seven leaves and 19.54% for fifteen. More capacity did not help on this comparison.

**Commit-time warning.** Address history, observed service time and instruction semantics were useful. We repeated the input sweep at 32 loads after seeing the strong lead-time result. That second comparison is exploratory. Under the same 10% ranking budget, adding semantics to history moved the share of sampled residual stall weight warned at least 144 cycles early from 49.70% to 59.84%. All inputs reached 58.30%. Dropping semantics alone from the full probe yielded 56.95%. The effects depend on what else the model sees.

These are context proxies. A recent register writer can miss an earlier producer. Coarse low bytes and value magnitude do not test the value of exact address arithmetic. The commit control also repeats the PC tag in its recent-PC group, so dropping only the explicit PC feature does not remove PC identity.

[Native scores and ablations](probes.csv) · [Native window results](by_window.csv) · [Training cutpoints](thresholds.csv) · [Commit scores](control.csv) · [Commit window results](control_windows.csv)

## 3. Warning time and the 90/10 idea

![Lookahead sensitivity and fixed-threshold drift](lead_time.png)

The commit-time control sampled one in 16 load positions and asked about the first, eighth or 32nd future load at that PC. Each distance has its own eligible sample. The table gives shares of **sampled Fast residual stall weight** with at least 144 cycles between warning and issue. The top 10% are chosen separately within each test window.

| Predictor | 1 load | 8 loads | 32 loads |
|---|---:|---:|---:|
| Random | 0.96% | 5.57% | 8.79% |
| PC tag | 8.52% | 33.20% | 40.83% |
| PC, address, timing and history | 8.61% | 47.20% | 49.70% |
| All 26 inputs | 8.55% | 49.31% | 58.30% |
| All inputs, target algorithm held out | — | 22.75% | 53.94% |

At 32 loads, 312,413 alerts from 3,124,119 eligible sampled queries flagged 144,600 future gaps before issue. Of those, 107,447 had 144 cycles of lead and **44,665** also remained late or missed in D32. The latter intersection is a promising target set for address studies. The lead time comes from Fast. D32 changes execution timing.

The signal differed sharply across workloads. With a separate 10% budget in each window, the 32-load full probe flagged 90.63% and 95.65% of the two BFS windows' eligible stall weight with that lead. The two PageRank windows reached 12.96% and 16.68%. Ranking by gap probability and prioritizing expensive stalls are different objectives.

**A global threshold drifted.** A threshold calibrated to 10% on the training sample fired on 14.73% of later 32-load queries. It fired on 43.26% and 43.90% in PageRank, only 21 and eight times in the two BFS windows, and zero times in SSSP. Its stall share was 53.29%. With the target algorithm excluded from training, the fixed threshold fired on 5.49% and the share fell to 31.03%. The ranking comparison measures potential under equal budgets. A deployed gate must allocate that budget causally.

## 4. What a native alert buys

![Native warning budget and delay sensitivity](budget.png)

At eight steps, 1,450,188 scoreable native triggers in the later regions could warn about 12,749 distinct gap demands before issue. Taking the top 10% per window with the full probe identified 6,517 of them. The median lead among these distinct gaps was 988 cycles. A total of 5,935 retained at least 144 cycles, representing **0.50% of all Fast residual stall weight in the later regions**. Ranking by lower confidence alone retained 5,640. Charging 16 cycles plus each observed demand service time instead left 5,409 with the full probe. The actual latency of a speculative request remains unknown.

One [recorded BFS example](examples.csv) illustrates the distinction. In the later urand window, a frozen-threshold alert preceded load 2,938,072 by 199 cycles. It passed the 144-cycle screen. The demand itself took 204 cycles, so it failed the stricter service-time screen. The examples table selects the warning closest to median lead in each window with a successful frozen native warning.

## 5. Decision for discussion

Keep the first-break signal as a low-cost feature and widen the question to expensive future gaps. As a starting point, retain PC, address and timing history, completed service times and load semantics. Test the richer value and cross-PC inputs when they identify an actual producer. The 15-input result needs confirmation on fresh data. H=32 is the strongest of three **warning** distances in this sample. It is not a selected prefetch distance.

The next study should ask which early warnings can already name a legal line or a feasible producer plan. Measure that separately for new addresses beyond D32 and earlier delivery of known addresses. Require a fair test of hardware size and traffic before committing to TCN, attention or delta memory. No learned prefetcher has been enabled in this stage.
