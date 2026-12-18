# How long should A remember a path?

[Architecture](architecture.png) · [All 35 inputs](priority_ipc.png) · [Per-input measurements](priority_windows.csv) · [Eight encoders](focus_ipc.png) · [Methods and commands](methods.md) · [Run audit](audit.csv)

**The new path helps repeated pointer chasing. Its strongest evidence is for long retention of addresses and short neural decisions.** The previous system already had Fast, two neural gates, A's key and pointer mechanisms and B. Adding a temporal convolutional network (TCN) and giving active walks priority raised geometric mean IPC by **0.327%** over that system. The complete predictor was **29.19% faster than Fast** and **57.28% faster than NoPF** on 35 inputs.

The five repeated lists improved by **2.24%** over the previous system. They contributed 11.67 million of the 11.99 million total CPU cycles saved per fit. With those five inputs removed, the average improvement falls to **0.011%**. The new history costs another **30.03 KiB**. These results support studying the mechanism for repeated traversal. Its cost as a general extension remains hard to justify.

![Paired results before and after priority](paired.png)

## What changed in the running hardware?

![Architecture of the additional A path](architecture.png)

A retired source can leave behind the next four observed destinations at distances of two through five **line visits**. The addresses need no spatial relationship. On a later L1 miss for that PC tag and line, A can predict destinations before the load returns. The network scores which destinations deserve service. The prior key and pointer logic continues to follow real returned values. B still reads producers early and uses their data to construct consumer addresses.

The [selected TCN](selected.csv) processes the current event and three previous admissions through two causal layers with delays one and two. It has four channels and 177 parameters. For each candidate a shared readout combines this vector with eight features of its recorded route. Each of the five fits selected a maximum of four proposals and its own cutoff. Scores can reject all four. Only admitted hits change the network state. Weights remain fixed throughout simulation.

The [cost estimate](hardware.csv) is 272 MACs per update, 17 reserved inference cycles and at least 21 cycles to the first handoff. The TCN uses 449 bytes of coefficients and tables, 14 bytes of state and 146 bytes of scratch. The 512 association rows alone occupy 28 KiB. With other buffers and the one-byte priority setting, storage above Fast grows from 76,607 to 107,357 bytes. The new network averages 0.147 MACs per retired load. These are modeled hardware costs. SRAM energy, comparator wiring and physical timing remain unmeasured.

## Why give key walks priority?

The initial 35-input TCN run [lost 0.213%](transfer_summary.csv) against the prior system. It lost 9.23% and 8.62% on two radix layouts. A second pass tested an occupancy check after seeing this failure. The [threshold sweep](priority_screen.csv) used only the two development key streams. Once four walks are active, a new history hit skips inference. We reran all 35 inputs with the same policy. The two regressions shrank to 0.43% and 0.23%. The 155 runs outside the four branching inputs matched their initial cycles exactly.

The severe losses occurred even when the new path almost always abstained. On the four-way evaluation trie, cross-attention issued **zero** new grants during every measurement window. It still ran an average of 7,079 times, with 5,528 failed reservations for the original query walker. With priority, it ran 164 times and the walker recorded 383 failed reservations. IPC moved from −29.46% to −0.37% relative to the prior system. This is direct evidence of competition for compute before a prefetch reaches the memory system.

[Development contention](contention.png) · [All eight trie reruns](radix_priority.csv) · [Original windows](transfer_windows.csv) · [Follow-up windows](priority_windows.csv)

## Which neural model helped?

![Five-input live comparison with the same historical lines](focus_ipc.png)

The [development IPC sweep](screen.csv) put TCN first at +1.006%, followed by MLP at +0.950% and temporal GNN at +0.856%. TCN's 0.056 percentage point lead over MLP is small relative to fit variation. On the five initial evaluation inputs MLP had the smallest average loss. The table above compares every encoder **before priority**. The extra [priority experiment](radix_trials.csv) compares them again on the four-way trie. Only the development winner ran the complete 35-input sweep with and without priority.

* **Repeated list.** On 98,304 nodes, TCN improved IPC by 1.864%, MLP by 1.863% and one-head self-attention by 1.855%. On a new 114,688-node list, self-attention led by about 0.004 percentage points over TCN and MLP. Neither first traversal got any additional proposals.
* **Branching.** One history can send a later query down the wrong subtree. On the unseen tree, [selection with hindsight](context.md) among eight histories raises the feasible count from 7,723 to 13,883. The sequence of recent PCs captured little of this gap. The prior query-conditioned walker has a reason to stay.
* **Double indexing.** Even the eight-path oracle reaches only three timely residual loads. Reusing a source address does not imply reusing its returned index. This is a case for B's value-based prediction.

![Input and order effects on development tails](signals.png)

[Retraining without order](sensitivity.csv) moved single-head self-attention's proxy score by −0.00004 on average. Removing ages, time gaps and stability moved it by −0.0263. In [120 additional fits](dense.md), a denser history of retired line visits trailed the sparse history on all six matched mean scores. A weak order effect at width four and eight tokens did not offset extra projection latency.

The [frozen state intervention](horizons.md) separates remembered lines from neural recurrence. Suppressing associations older than 65,536 retired loads reduced the MLP's distinct timely targets from 3,525 to 464 on the development tails. Resetting cross-attention to only the current event lost 1,457 targets. Keeping just the current and three preceding events recovered all but one of those targets on average. The two recurrent models showed no consistent advantage from state older than 64 admitted hits. These are replay diagnostics, separate from live IPC.

## Where did the cycles go?

| Pooled metric | Fast | Prior system | TCN with walk priority |
|---|---:|---:|---:|
| Useful / issued | 39.42% | 47.65% | 47.89% |
| Timely coverage of NoPF misses | 6.71% | 39.11% | 39.51% |
| Useful / (useful + late) | 71.87% | 67.75% | 67.93% |
| DRAM bytes per 1,000 instructions | 4,353 | 4,734 | 4,733 |
| Mean controller read queue | 4.20 | 6.43 | 6.43 |
| L1D MSHR blocked cycles per 1,000 instructions | 518.86 | 159.50 | 159.85 |
| L2 MSHR blocked cycles per 1,000 instructions | 0 | 2.39 | 2.47 |
| Average MACs per retired load | 0 | 12.47 | 12.64 |

The full system beat Fast on 28 inputs, tied six and regressed by 0.022% on the smaller hash. Its timeliness ratio was lower than Fast's and DRAM traffic rose by 8.73%. Against the earlier full system, the count was 16 faster, eight ties and 11 slower. DRAM traffic fell by 0.028%. The [full counters](priority_summary.csv) include issue and job queue saturation, translation attempts and faults, DTB misses and all three MSHR levels. [Each run](priority_live.csv) has its own measured instruction and traffic denominators.

Relative to the prior system, 1,630,816 previously untimely loads became timely and 1,560,291 went the other way, averaging a net **70,526** per fit before rounding. Relative to Fast, the net was **5,699,792**. Gained and lost loads are changes between whole executions. They cannot be attributed to individual issued lines.

The repeated lists account for 69,661 net timely loads. On those five inputs the reduction in measured pending cycles at the ROB head equals the 11,673,163 fewer elapsed CPU cycles, on average. Across all inputs, total pending time fell by 11.99 million cycles. On loads that neither complete system covered on time, pending time instead rose by 0.45 million. These aggregates show where the time changed. They cannot establish that a network independently inferred a critical dependency chain.

The [loss-weight check](weight.csv) kept the TCN inputs, targets and training schedule fixed and recalibrated each fit. Weighting positives by Fast ROB-head wait improved development IPC by only **0.0164%** over unweighted training, with a 0.0154 percentage point standard deviation. It changes offline learning in A. Gate B has the same weights in both cases.

## Reading the evidence

* The [audit](audit.csv) verifies 845 distinct completed gem5 runs. All runs use fixed instruction windows. New simulations ran on Tacoma. Five fits measure sensitivity to training. The inputs include related sizes and layouts, so this spread is not an estimate of population uncertainty.
* IPC uses geometric means with equal input weights. Counts sum over inputs and average across fits. Ratios pool events. The mean controller queue averages run-level occupancy. DRAM totals include the post-window drain on their own instruction denominator.
* The two BFS control runs have different returned-value streams for Fast and NoPF despite matched committed PCs and addresses. Excluding both gives +30.36% over Fast and +0.358% over the prior system. Excluding the original development tree gives +30.00% and +0.336%, respectively.
* The initial failures motivated the scheduling follow-up. It reuses the evaluation inputs. A new independent suite is needed before treating the priority result as a blind generalization estimate.

[All inputs](priority_ipc.png) · [Queue and coverage tradeoffs](priority_tradeoffs.png) · [Paired groups](paired.csv) · [Network definitions](networks.md) · [Terminal commands](methods.md)
