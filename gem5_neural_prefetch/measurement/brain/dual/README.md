# Can two consumers predict a better producer read?

[Architecture](architecture.png) · [Methods and commands](methods.md) · [Figures](Consumer-Forecasts.pdf) · [Component and ROB study](../groups/README.md)

## What the neural model decides

Fast issues independently. The neural Indicator controls two paths. A proposes nearby cache lines. B uses cross-attention to identify a source and validates the transform from its value to a consumer address. The new experiment adds a small encoder and a parallel decoder **between a B grant and the actual index read**. It asks how far ahead to read for each of up to two consumers. It can use a single lead for both, or request two elements. The same returned index can point to two unrelated cache lines.

![Architecture and two distinct uses of attention](architecture.png)

The new attention operates on two consumer descriptions. It can learn how one consumer changes the best lead for the other. It cannot observe a future index. With just one consumer, attention has only one possible weight. This matters for PageRank. Neither PageRank window supplies a paired example in the [later sample](samples_2.csv).

## BC has a real sharing opportunity

In BC Kron, `0x4043e1` reads an index. The access at `0x4043e9` uses that index at scale four. It matches all 1,527,256 fields. The conditional access at `0x4043ca` uses it at scale eight with a different base. It matches 298,251 fields, about 19.5%. These are observed address matches to the nearest preceding index. For the conditional load only 223 matches also identify that index as its latest observed register producer. Another operand can be ready last.

![Address compatibility and the two timing budgets](deadlines.png)

For the first consumer, waiting until the actual index returns already leaves a median deficit of 223 cycles. For the conditional consumer the median margin is positive by 10 cycles, but 116,359 of its 255,649 Fast gaps still have negative margin. Its Fast pending cycles total 68.63M, compared with 7.15M for the other load. In the 52,009 cases where both loads had Fast gaps, `0x4043e9` issued first 51,867 times and the two tied 142 times. The median separation was 343 cycles. D32 was timely on both 17,913 times, fixed completion 14,688 times and the earlier wait MLP 11,625 times. [Index matches](../groups/elements.csv) · [Same-field outcomes](../groups/shared.csv)

The **forecast** is a different measurement. Out of 16,384 sampled BC queries, 5,003 have any feasible Fast target in the twelve-position grid. Only 905 have a target for each consumer. In 434 one position suffices. In 471 they need different positions. This is an offline ceiling before decoder and queue delays. The feasibility test can match different future demands for each position.

## Isolate the attention operation

Train on the same residual label with four hidden units and identical learning rate, epochs, inputs, seed order and aggregation. Vary the number of heads. On the 38,288 paired later queries, a model can collect each dynamic target only once.

![Same-delay comparison with the cost of each decoder](paired.png)

| Model | Native delay | Timely targets | At 35 cycles | Lead 8 | Added storage |
|---|---:|---:|---:|---:|---:|
| Shared MLP | 13 cycles | 1,306.6 | 1,145.8 | 99.2% | 1,485 B |
| One head | 24 cycles | 1,216.2 | 1,146.6 | 97.2% | 2,336 B |
| Two heads | 35 cycles | 1,138.2 | 1,138.2 | 97.6% | 2,403 B |

The shared scorer has the most timely targets at its modeled latency. Charging 35 cycles to all three almost removes the gap. The [matched experiment](matched.csv) also replays the same trained weights with each consumer looking only at itself, then combines the two sets of logits at the original cost. Removing communication changes 2.82% of one-head choices and 2.76% of two-head choices. It reaches 34.2 and 27.2 more targets respectively but loses 1,295 and 1,259 cycles of Fast exposure. Coverage and exposed time can move in opposite directions even with a fixed set of candidate addresses. A replay cannot say how much faster the program runs.

The high concentration on one lead motivated an extra control. An [early sweep of constants](constant_screen.csv) chose eight for maximum exposed cycles and sixteen for the most distinct targets. The live constant arm uses eight at the same cost as the shared MLP. This diagnostic was added after the matched comparison and is excluded from model selection.

## Does the Indicator need a new label?

The [new gate](gate/choice.json) learns which eligible local plans could reach a residual gap that stopped retirement in Fast. The original gate learned which plans could reach a residual gap on time. Both use the same A candidates. The smaller selected gate uses service, interval, recent B uses, spatial witnesses, peak mass, occupied bins, byte step and relation presence.

![Input and label controls on the later sample](indicator.png)

| Local gate | Pending AP | Admissions | Fast cycles reached | At equal admissions |
|---|---:|---:|---:|---:|
| Previous 12 → 8 → 1 | 0.0746 | 25,591 | 384,157 | 384,157 |
| Timely 8 → 2 → 1 | 0.0779 | 28,949 | 381,415 | 382,437 |
| Pending 8 → 2 → 1 | 0.0955 | 24,460 | 382,969 | 384,445 |

The pending gate costs 18 MACs, five isolated cycles and 61 packed bytes compared with 104 MACs, seven cycles and 207 bytes. Better ranking has little room to increase the covered exposure. The original cutoff already reaches 99.46% of the 386,234 available Fast cycles in this [shadow sample](gate/summary.csv). Every target with nonzero pending time in that local sample comes from BFS. This result says little about new opportunities in other programs.

## Which change won early?

The [early IPC screen](early_rank.csv) held the completion parent fixed and ran seed 811 across eight checkpoints. The smaller local Indicator trained with pending cycles won the screen at **+0.225%** over the parent. It improved three windows and its largest regression was 0.364%. The one-head consumer decoder gained 0.093% and the shared MLP gained 0.025%. The two-head decoder lost 1.608%. Letting the two consumers choose separate elements reduced this loss only to 1.523%.

The one- and two-head winners use different objectives and eligible events. The one-head model runs on pairs. The two-head winner also runs on single-consumer offers. The [fixed projections with uniform weights](probe.csv) expose why an IPC win for the latter can be misleading.

| Early window | Parent IPC | Two heads | Uniform weights | Same compute, fixed 32 | Fresh pairs |
|---|---:|---:|---:|---:|---:|
| BFS Urand | 0.406317 | 0.442261 | 0.442261 | 0.407110 | 0 |
| PageRank Kron | 0.831196 | 0.816480 | 0.816480 | 0.810141 | 0 |
| BC Kron | 0.322815 | 0.322594 | 0.324695 | 0.321349 | 24,911 |
| SSSP Kron | 0.594791 | 0.519988 | 0.519988 | 0.590976 | 23 |

BFS Urand gained 8.85% on a system containing two attention heads, yet it had no fresh pair to compare. Its mean primary lead was 15.34 producer steps, including fallback and reuse. Forcing the original 32 steps at the same nominal computation removed almost the entire gain. In SSSP Kron the mean lead was 19.69. The same change was costly there. Different distances can matter much more than how a decoder combines the two consumers. [Run counters](early.csv) · [Frozen early selection](choice.json) · [Added controls](methods.md#are-the-learned-attention-weights-responsible)

## What happened in the later gem5 runs?

**Keep the fixed 32-step lead for the next comparison.** All three learned position models slowed the parent down. The smaller local Indicator saved 146 bytes of storage and 86 MACs per evaluation. Its early IPC gain disappeared on the later windows.

The [528 audited runs](later_audit.csv) cover 13 variants on eight windows with five fits, plus eight replays of the parent at seed 811. The parent still learns which producer to use. Its fixed lead sets how far ahead to read that producer. D32 is the separate conventional baseline.

![Paired IPC change for each later window](outcomes.png)

| Change to the neural parent | IPC vs D32 | IPC vs parent (SD) | DRAM bytes per 1,000 instructions vs D32 |
|---|---:|---:|---:|
| [Parent](../groups/README.md) | +6.76% | Reference | +21.97% |
| Smaller local Indicator | +6.65% | −0.10% (0.10) | +22.29% |
| Shared MLP for position | +5.47% | −1.21% (0.14) | +21.48% |
| One attention head for position | +5.48% | −1.20% (0.06) | +21.35% |
| Two heads for position | +1.50% | −4.93% (0.71) | +19.68% |
| Two heads with separate reads | +1.11% | −5.29% (0.75) | +19.61% |
| Broader root cutoff | +7.47% | +0.67% (0.30) | +22.63% |
| Rules with the original compute reservations | +7.82% | +0.99% (0.20) | +27.13% |

Each entry averages eight-window geometric changes over five fits. Parentheses give the sample standard deviation of the paired IPC change in percentage points. [All variants and windows](results.csv) · [Per-fit results](results_by_seed.csv)

### What did attention buy?

![Two-head IPC against a forced lead and uniform mixing at the same decoder cost](controls.png)

The two-head decoder lost **1.09%** against the parent even when forced to return 32. Letting it choose the position cost a further **3.88%** against that same-cost control, with a loss in all five fits. In BC Kron it chose a mean primary lead of 12.3 steps, including reuse and fallback, and lost 11.62% against the forced 32. SSSP Kron lost 14.90%.

Replacing learned mixing weights with a 50/50 average barely changed IPC. Learned weights were ahead in three fits and behind in two, with a mean difference of −0.046% and a standard deviation of 0.088 percentage points. This comparison tests interaction between consumers in the position decoder. B still uses cross-attention to discover producers in both runs.

### Which decision deserves another experiment?

Relaxing just the root cutoff raised IPC by 4.94% in BC Kron relative to the parent. The gain across the other seven windows was only 0.07%. The broader cutoff still trailed D32 by 9.66% in BC Kron and 1.05% in PageRank Kron. The rules control was fastest on average in this batch, with the highest DRAM traffic. It changed both gates, A's ranking and B's producer choice together. The [producer study](../producer/README.md) separates those decisions and measures the cost of removing their computation.
