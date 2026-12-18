# Three ways to choose a subtree

[Architecture and commands](methods.md) · [Storage](hardware.csv) · [Paired gem5 results](tree_results.csv) · [All 60 runs](tree_live.csv) · [Previous design](../compare/README.md) · [Why Gate A picks 16](../lead_probe/README.md)

**[The precision follow-up](#would-a-broader-range-let-more-queries-benefit)** also tested a 12 KiB option and found a better balance of hit rate and depth at 24 KiB.

**The useful change was remembering deeper entry points.** A 24 KiB directory with two prefix lengths improved IPC by 0.96% over the previous 32 KiB directory on three tree sizes excluded from selection. All three scorers benefited. The MLP had the lowest cost and the highest measured IPC on those three inputs. The main transfer experiment uses the single head selected on the original tree's early window.

![Discovery, lookup, candidate ranking and real reads](design.png)

The previous A chose a single line to retain while visiting nodes. The new A writes compressed key ranges at two resolutions. A later query can match two different lines. One might have come from the last search that touched a broad range, the other from an older search into a smaller subrange. A scores distinct lines once, at lookup. The key can already be in a register. This mechanism supplements the future-key and temporal paths. It leaves B in place.

## Why does the choice of line matter?

![Hit rate and observed search depth at six storage points](depth.png)

The [three-tree replay](depth.csv) contains 22,253 searches. The old directory matched 55.0% of searches and skipped 13.98 links on a hit. The selected compact layout matched 30.4% and skipped 16.14 links on a hit. Per search, **including misses**, the mean fell from 7.68 to 4.91. At depth 21 or later, where the [prior analysis](../compare/retirement.png) found substantial retirement wait, entries rose from 262 to 1,064 per fit. Every selected line was on the eventual path in this static-tree replay.

More precise bounds let the previous search retain a deeper, narrower subtree. The next key is less likely to belong to it. The [live prefix sweep](screen.csv) shows why neither hit rate nor the sum of skipped levels is enough to select the design. Directly measuring IPC favored fewer, deeper starts. This comparison changes retention cost as well as which lines are available.

## What does attention add?

There were 6,766 directory hits, but only **722** offered two distinct lines after merging duplicates. In **234** of those decisions, the two lines came from different earlier searches. Candidates from the same search can also indicate different depths. A query with only one line goes straight to the walker. Raw age exceeded the eight-bit clock range on 6,024 of 7,488 candidates, and modular age placed an older line first in 116 of the 722 choices. A raw timestamp comparison would need more bits.

| Three evaluation trees | MLP | Cross-attention | Two heads |
|---|---:|---:|---:|
| Changed line vs MLP, per fit | 0 | 80.6 | 121.6 |
| Changed line when origins differ | 0 | 11.6 | 15.2 |
| Higher / lower replay credit at equal latency | — | 21.2 / 21.8 | 38.4 / 30.6 |
| Total multi-match credit at MLP latency | 2,487.4 | 2,478.6 | 2,483.8 |
| Two-line rank MACs | 240 | 464 | 464 |
| Two-line rank cycles, before four setup cycles | 13 | 39 | 55 |
| Image + scratch | 180 B | 626 B | 626 B |
| Complete learned system above Fast | 76,161 B | 76,607 B | 76,607 B |
| IPC vs previous directory | **+0.975%** | +0.960% | +0.955% |
| Across-fit SD in percentage points | 0.114 | 0.111 | 0.121 |
| IPC vs comparison walk disabled | +1.929% | +1.913% | +1.908% |
| IPC vs Fast | +3.898% | +3.882% | +3.877% |

![Matched comparisons of three neural rankers across tree sizes](trees.png)

Both attention models lost 12 of 15 pairs against the MLP on the three evaluation trees. The IPC differences are small. The advantage of the MLP is its shorter inference time and smaller footprint. A second head has little room to help here. A stronger test of attention would need many more decisions with multiple useful, incompatible histories. This experiment only changes the subtree scorer. The field selector on the regular key stream remains an MLP, and B retains its earlier model.

## Fewer timely loads and less time waiting

![Matched pivot depth and ROB pending breakdown](wait.png)

In full gem5 executions the selected design improved IPC against the previous directory in all 15 evaluation pairs. It gained 8,224 timely loads and lost 8,429 per fit. Coverage moved from 12.607% to 12.514%, and DRAM traffic fell 0.19%. **The elapsed CPU time fell by 513,442 cycles** across the three windows per fit.

The [paired load accounting](wait_outcome.csv) shows why counting loads gives a different answer. The newly timely group spent 673,225 fewer pending cycles at the ROB head, about 82 per changed load. The lost group cost 290,133 cycles, about 34 each. Loads that remained untimely saved a further 177,406 cycles. Outside the original NoPF misses, wait increased by 47,056 cycles. Both-timely loads had unchanged aggregate pending time. The sum agrees with the independently measured elapsed cycle reduction on these runs.

At [pivot depth 21 and beyond](wait.csv) the gain was 1,824 net timely loads and 350,365 fewer pending cycles, **68%** of all the wait saved. The depth threshold only labels the plot. The network was trained to rank possible timely paths. The measurements locate the change in retirement stalls. They do not show that the model learned which loads were on the critical path.

The previous directory scored verified updates. The new one scores only competing lines. Total inference demand fell from 54.96 to 40.29 MACs per committed load for the complete system on these trees. The compact design still writes a large number of rows, and parallel bank access consumes energy. No RTL timing, power or area measurement was made.

## Would a broader range let more queries benefit?

The deeper matches came with a lower hit rate, so we [varied endpoint precision](precision.csv) after the original choice. All rows still occupy eight bytes. Fewer sub-bits have a counterintuitive effect. They make it harder to store a tiny range at a very deep node. The earlier, shallower entry survives more often and can help a wider range of future queries.

![Precision, matched searches and early IPC](precision.png)

We changed one variable per budget on the original million-instruction prefix. The 12 KiB MLP peaked at three bits and the 24 KiB single head at two bits. We then [ran the smaller option](small.csv) and [compared all three scorers at two bits](mid.csv) in separate full executions. The workload mix and models in the main 35-input comparison stayed fixed.

![Storage, replay depth and full gem5 performance of seven configurations](alternatives.png)

**The 24 KiB, two-bit MLP is the most promising tree configuration.** Relative to the old 32 KiB directory, hit rate rose from 55.0% to 59.6%, depth per hit rose from 13.98 to 14.67 and levels skipped per search rose from 7.68 to 8.74. On the three evaluation trees, full gem5 IPC rose 1.191% over that system and 4.121% over Fast. The two-bit MLP beat the four-bit single-head plan by 0.229%, winning all 15 pairs. Its complete learned state above Fast is 76,161 bytes.

Increasing candidate availability gave attention a stronger test. Replay found 2,853 two-line decisions, including 1,321 with different historical origins, up from 722 and 234. In live execution the one-head and two-head alternatives each won two of 15 comparisons against the MLP. Their IPC fell by 0.059% and 0.063% relative to it. A more expressive scorer still had little advantage on these candidate sets.

The two-bit MLP gained 10,718 timely loads and lost 6,780 relative to the old directory. [Wait at the ROB head](mid_wait.csv) fell by 634,899 cycles. Its biggest improvement over the four-bit setup was in the earlier part of the tree. At pivot depths below 21 it saved 373,094 cycles against the old directory, compared with 154,638 for the four-bit single head. It also saved 253,474 cycles at depth 21 or deeper. A maximum-depth objective alone misses that tradeoff.

**When storage is tighter**, the 12 KiB layout needs 63,873 bytes total above Fast. It gained 0.197% IPC over the prior 32 KiB design with a 0.112 percentage point SD, winning 14 of 15 comparisons. This setting gives up 0.755% against the main plan in exchange for 12,734 fewer bytes of total state.

The supplemental comparisons are tree-only follow-ups. All seven settings use the same learned B and the same revised Gate A. A blind test on another implementation would be useful before choosing the two-bit version for deployment.
