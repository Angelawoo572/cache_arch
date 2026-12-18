# Can a small temporal memory get ahead of a pointer chase?

[Architecture](architecture.png) · [Methods and reproduction](methods.md) · [Four-way tries and double indexing](transfer.md) · [All 450 runs](live.csv) · [Paired changes and SD](effects.csv) · [Storage and timing](cost.csv)

A useful path can survive for hundreds of thousands of intervening loads. Blocking access to those old paths in gem5 cost real execution time. The effect was much larger on a repeated list than on a search tree. Once the path was available, the choice of scorer had a smaller effect.

## What reaches the CPU?

![IPC and cost with all four alternatives](runtime.png)

Each model runs alongside the same Stride + SPP (Fast), Gate B and producer–consumer B. The [previous A](../relay/README.md) already had a temporal memory and a learned pointer-field predictor. The new versions change the replacement policy, reuse identical field decisions, adjust Gate A and replace the hop scorer. The new CNN convolves over saved **hops**. Earlier graph studies used a spatial CNN over **address bins**. The earlier graph and IMP measurements belong to that older design.

The main study includes 15 inputs × 5 fits × 4 new designs and 150 paired controls. We verified 328,528,920 committed load records. Each comparison measures the same two million instructions after a 500,000-instruction warm-up. [Aggregate results](groups.csv) weight each input and fit equally in IPC geometric means. The first 13 inputs have appeared in prior development. The final two are new instances. The additional indexing and trie tests are separate.

| A beside Fast+B | IPC vs Fast | IPC vs Fast+B | IPC vs previous A | MACs per load | Net timely vs Fast+B |
|---|---:|---:|---:|---:|---:|
| Previous A | +3.701% | +0.662% | — | 16.18 | +39,834 |
| A1 GRU | +3.744% | +0.703% | +0.041% | 10.61 | +40,380 |
| A2 cross-attention | +3.788% | +0.746% | +0.084% | 10.30 | +44,584 |
| MLP | +3.802% | +0.759% | +0.097% | 10.23 | +48,761 |
| CNN | +3.809% | +0.766% | +0.103% | 10.49 | +48,505 |

Net counts sum the 15 inputs, then average across fits. System MACs divide the total modeled work across both paths and gates by the total retired loads. Most of the reduction on lists comes from reusing a field decision when its full input recurs. On the 98,304-node list, system MACs per load fell from 9.92 to 1.25 with CNN. On the new tree they rose from 41.32 to 41.55.

**CNN led the early IPC screen and the full mean.** Its paired advantage over MLP averaged only 0.0066% across the five per-fit geometric means, with sample SD 0.0097 percentage points. Two fits favored MLP. MLP needs 120 rank MACs versus 344 for CNN, and the first issue comes seven cycles earlier. For a constrained implementation I would keep the MLP timing point as well as the CNN performance point. Between A1 and A2, single-head cross-attention costs fewer MACs and has the higher observed mean.

| Input | Previous A | GRU | Cross-attention | MLP | CNN | CNN system vs Fast |
|---|---:|---:|---:|---:|---:|---:|
| List 24,576 | +1.831% | +2.091% | +2.550% | +2.788% | +2.853% | +4.887% |
| List 65,536 | +2.023% | +2.025% | +2.018% | +2.022% | +2.027% | +4.311% |
| List 98,304 | +1.375% | +1.377% | +1.380% | +1.375% | +1.382% | +2.358% |
| List 131,072 | +1.014% | +1.008% | +1.026% | +1.013% | +1.013% | +1.475% |
| First walk 1 | +0.011% | +0.011% | +0.011% | +0.011% | +0.011% | +0.006% |
| First walk 2 | +0.016% | +0.016% | +0.016% | +0.016% | +0.016% | +0.009% |
| Tree 1,048,576 | +0.395% | +0.472% | +0.501% | +0.517% | +0.502% | +2.577% |
| Tree 524,288 | +0.484% | +0.566% | +0.642% | +0.611% | +0.624% | +1.806% |
| Tree 786,432 | +0.494% | +0.517% | +0.538% | +0.542% | +0.542% | +1.828% |
| Hash | +0.034% | +0.034% | +0.034% | +0.034% | +0.034% | −0.024% |
| Deeper hash | +0.617% | +0.771% | +0.807% | +0.794% | +0.812% | −0.156% |
| CSR gather | 0 | 0 | 0 | 0 | 0 | +39.536% |
| Stride | 0 | 0 | 0 | 0 | 0 | 0 |
| New list 114,688 | +1.188% | +1.191% | +1.215% | +1.188% | +1.196% | +1.849% |
| New tree 393,216 | +0.475% | +0.498% | +0.489% | +0.519% | +0.516% | +2.175% |

The five A columns report mean paired IPC changes from Fast+B. The last column uses Fast alone. Both hash chains still trail Fast despite positive contributions from A. CSR's gain is already present with B alone. The new list and tree together put CNN **0.025%** above the previous A. The larger aggregate gain depends heavily on the cache-resident list.

Across the pooled runs CNN packet accuracy was 18.35%, first-use timeliness 29.06% and timely coverage of the NoPF misses 4.85%. Previous A gave 17.92%, 28.45% and 4.67%. For CNN, DRAM bytes per instruction rose 0.48% on average relative to Fast+B across defined input-fit ratios. [Full counters](effects.csv) include the read queue, MSHR blocking, translation and MAC queueing. The new tree gained 633 timely loads and lost 214 relative to Fast+B. Its DRAM rate increased 1.48%.

![Gate admissions and distance by fit](decisions.png)

The [small-list sensitivity](decisions.csv) matters. GRU fits 811 and 1627 allowed 5,202 and 5,052 of the same 5,202 path hits. One proposed hop 5 on 5,167 occasions, the other on three. The corresponding IPC changes from the previous A were +1.31% and −2.00%. This points to a difference in hop selection after permission. The comparison changes both sets of fitted weights and thresholds, so it cannot isolate a single cause.

## Do old rows actually save cycles?

We reran selected inputs with the same neural images. The diagnostic suppresses temporal reads older than 65,536 intervening loads. The field path, B and the replacement policy stay active. In all 15 matched pairs, allowing the older paths improved IPC. [All interventions](age_live.csv) · [Paired changes](age_effects.csv)

| Input and scorer | IPC with all ages vs masked | Fit SD in pp | CPU cycles saved | Net timely | DRAM change |
|---|---:|---:|---:|---:|---:|
| New list, GRU | +0.971% | 0.0035 | 1,477,235 | +4,716 | −0.030% |
| New tree, GRU | +0.059% | 0.0236 | 9,877 | +206 | +0.818% |
| New tree, cross-attention | +0.056% | 0.0233 | 9,290 | +204 | +0.847% |

This post-hoc experiment measures the effect of permitting old reads **including** the follow-up requests they enable. It leaves open how much of the gain comes from the original table, its replacement scores or the neural ranking. ROB wait is a measurement only. The [earlier paired key and pointer test](../relay/README.md#why-drop-the-rob-weight) explains why we do not equate ROB-head wait with a learned critical path.

## Which paths deserve space?

![Capacity and pre-gate reach](memory.png)

The 256-entry memory uses [live pointer values](../../../analysis/path_memory.hh) to validate consecutive links. It can preserve a short segment even if the next query is hundreds of thousands of loads later. On the new shuffled list, the median source reuse distance was **229,376 retired load positions**. The 256 rows reached 3,405 distinct residual targets in a 21-cycle replay, up from 850 at 64 rows. The previous collision policy reached the same counts. Capacity dominates replacement on that walk.

On the new tree, the learned policy reached **332** targets at the same size and delay. The previous table reached **130**. Changing which rows survived added 227 targets and lost 25. On the deeper hash chains it added 715 and lost 205. These are opportunities before a gate, a score cutoff or a live issue queue. They count load identities rather than packets.

The learned retention model compressed to one priority bit per row. It favors a complete, observed prefix at a collision. The lower-priority group can still persist when it faces no stronger competitor. The first, more aggressive model dropped the early list's reach from 2,568 to 1,829. The selected version preserved 2,568 and raised the tree's reach from 52 to 124 on the early calibration split. [Training offers](memory_training.csv) · [Replacement sweep](retention.csv) · [Three early gem5 windows](choice.csv)

![How old hits relate to timely opportunities on four trees](age.png)

Across four trees, 14.0–16.7% of table hits needed a record older than 65,536 intervening retired loads. Masking those reads in the recorded stream removes 74.3–85.5% of distinct timely opportunities before the gate. With 30 more cycles for translation the corresponding share is 81.0–90.3%. This distinction matters when deciding what a table should protect. Counting the number of times a record is read gives every hit equal weight. The opportunity metric asks whether any other on-time route to that load survives. [Distance bounds](distance.csv) · [Age cutoff replay](distance_cuts.csv)

## When should A predict, and how far?

![How a miss and previously retired data feed A, B and the shared issuer](architecture.png)

A record contains positions two through five along a previously observed path. The neural network chooses which of those addresses to propose and in what order. That distinction matters on tree traversals. More computation cannot restore a missing successor or discover an unseen key comparison from the path alone. On the two first walks, the pre-gate temporal replay had zero hits. A can still follow a word in a returning line on these visits.

The nine-input Gate A combines service, age, stability, length, spacing and address geometry. On the early list, all three original finalists granted all 667 table hits. On the early tree, the cross-attention policy granted an average of 144 out of 326. Opening the gate while keeping the hop cutoff and charging the same gate latency lowered the tree's validation score by 0.055. The corresponding change for GRU was only −0.005. The gate and the rank cutoff can filter many of the same proposals. [Gate sweep](gate.csv) · [Timing and gate replay](timing_effects.csv)

## What does each model buy?

![Early validation and full training-window IPC](networks.png)

| Model | Validation at 21/51 cycles | With modeled delay | Rank MACs | First handoff | Total A bytes |
|---|---:|---:|---:|---:|---:|
| MLP | 0.703 | 0.702 | 120 | 23 cycles | 8,679 |
| CNN | 0.702 | 0.698 | 344 | 30 cycles | 8,735 |
| A1 GRU | 0.694 | 0.656 | 408 | 53 cycles | 9,319 |
| A2 cross-attention | 0.700 | 0.662 | 172 | 49 cycles | 8,993 |
| Two-head cross-attention | 0.700 | 0.619 | 172 | 69 cycles | 8,993 |

The score counts distinct reachable loads and penalizes proposals, averaging two translation cases equally. It is on a 0–1 scale. It does not measure IPC. The MAC and latency columns assume four valid hops. Add 40 MACs for Gate A on a table hit. The handoff includes the gate and assumes no queueing and a translation hit. The two attention heads split a fixed width and serialize normalization on the same unit. Their MAC count therefore misses much of the cost.

The long-lived memory is shared across model alternatives. GRU resets its state at each lookup. It has at most four steps to process. Cross-attention uses the source state to query the saved hops. With the same short handoff, every one of the 13 models scores between 0.691 and 0.704. Once latency is charged, the two-head self-attention model drops to 0.487. CNN led the three-window gem5 screen at +0.099% over the previous A. GRU followed at +0.089%. This screen used a single fit and guided which models received the longer study.

[Model sweep](sweep.csv) · [Integer calibration](integer.csv) · [13-model IPC screen](all_models.csv) · [Replay on 15 evaluation inputs](reach.csv) · [Cost by path length](cost.csv)
