# Where A needs a better prediction

[Measured gem5 baseline](README.md) · [Diagnostic replay](../../../analysis/relay_context.py) · [Bounded table and decision reuse](../../../analysis/relay_reuse.cc)

The useful question for A is how to know a future address **while there is still time to fetch it**. A can learn the right word in a node and still arrive late. We tested three possible changes on recorded Fast executions. These results do not change the installed model or count as additional IPC measurements. The tree labeled `tree_confirm` was generated after the earlier admission study. It is now part of the diagnostic data.

![Comparison precision and the effect of translation delay on timely prior paths](context.png)

## 1. Reuse a decision on a repetitive layout

The new field network consumed roughly nine extra MACs per retired load on the 98,304-node list. The network often saw exactly the same input. We replayed the published field histories from an empty start, using recorded Fast misses and the compact integer model from fit 811. We swept 0, 1, 2, 4, 8 and 16 direct-mapped entries. Each hit must match both the number of candidate fields and the complete ordered input vector. The entry contains a decision for each position. The current line still supplies the address. All hits were checked against fresh integer inference.

| Input | Queries | Exact hits in one entry | Field MACs/load without reuse | With one entry |
|---|---:|---:|---:|---:|
| Training walk | 499,980 | 499,925 | 9.000 | 0.0010 |
| Repeated walk, 98,304 | 499,988 | 499,953 | 9.000 | 0.0006 |
| First walk | 499,997 | 499,982 | 9.000 | 0.0003 |
| Deeper hash | 172,104 | 89,355 | 7.436 | 3.575 |
| Original tree | 115,907 | 719 | 7.462 | 7.416 |

[All reuse sizes](score_reuse.csv) count only field scoring. One row requires 64 input bits, two count/valid bits and two output bits. A design would also carry tags to result publication. This probe limits the write queue to eight, publishes after seven cycles at one write per cycle and never uses a same-cycle publication. It omits shared MAC contention and the cost of comparing the tag. It cannot establish a new total MAC count, energy or IPC for the live system. A cache hit on a first walk still cannot supply the address before its data arrives.

## 2. Distinguish an available comparison from an early address

The [tree source](../../../workloads/micro/tree.c) alternates between keys read from an array and keys generated in a register. The binary reads the left field and uses an unsigned compare and conditional move with a memory operand for the right field. Both addresses can be present in the retired stream, regardless of which child is used.

For the original tree we found 7,104 searches beginning in the window. Exactly 3,552 had a query load. We identified the three offset-zero load roles by frequency **offline**, checked every observed comparison against the following address and excluded register-only queries. The [matched subset](comparison_inputs.csv) contains 32,087 residual transitions with an observed source miss and an already retired query key. This is 42.6% of the 75,263 total residual loads. It is an availability test. A real implementation would need a dynamic relation between the query operand and the node comparison, plus recovery on a squash. No benchmark PC is installed.

* We learned which field follows each unsigned comparison outcome from earlier retired transitions. With matching high bits the probe abstained. Using the top 16 bits resolved 23,659 of 32,087. At 24 bits it resolved 32,035. There were no wrong selections among those resolved. The [width sweep](key_compare.csv) measures direction when the node key becomes known. It says nothing about having the node key in advance.
* On 28,987 of these transitions, a matching source fill was visible in the Fast cache log. From the first observed L2 or LLC fill to the next demand, [median lead](return_lead.csv) was **11 cycles**. Median target service was **318 cycles**. None had sufficient lead to hide its entire observed service even with zero added delay. The repeated list had 9 cycles versus 318 and 0 of 494,580 fit. Earlier partial completion can still save time. A correct field comparison could avoid an unwanted sibling, but usually cannot make that next access timely by itself.
* Could we jump straight from a query to a remembered path? We tested 256 direct-mapped rows indexed by the high bits of the query, storing the first or last four observed L1 miss lines of the preceding complete search. On the training tree the largest count with sufficient lead used eight bits and the first four lines. That choice on the original tree offered 13,151 addresses. Just **187 of 32,420** eligible residual targets both matched and had enough lead from query retirement before extra costs. [All variants](key_paths.csv) use earlier queries only. This is a limited implementation of key-prefix reuse, not a reproduction of a published system.

## 3. Measure distance and latency together

We examined the first load of each distinct-line visit on verified linked paths. A transition qualifies when one of the first three words in the preceding visit equals the destination's first byte address. We require a source L1 miss, a residual target and valid target issue and service. Ordered rows come from one Fast execution. The test for an address to fit is

```text
source miss time + assumed issue delay + observed target service <= target issue time
```

[Horizon results](horizons.csv) give three different counts for each delay. The first assumes the correct destination. The second requires an address match to the previous linked traversal in unlimited history, with its end retired over three cycles earlier. The third uses the actual 256-row path table with retirement, delayed updates, replacement and read conflicts. The last two count correct addresses only. Horizon rows have different eligible loads and can overlap. They must not be summed. The 21-cycle case approximates the old first handoff. The 51-cycle case adds the 30-cycle translation miss penalty. Neither scenario asserts that the model can see the future TLB outcome.

| Original tree | Hop 2 | Hop 3 | Hop 4 | Hop 5 |
|---|---:|---:|---:|---:|
| Correct and in time, unlimited last path, 21 cycles | 7,494 | 5,551 | 3,695 | 2,476 |
| Correct and in time, 256 rows, 21 cycles | 54 | 32 | 22 | 12 |
| Correct and in time, unlimited last path, 51 cycles | 1,664 | 4,948 | 3,585 | 2,473 |
| Correct and in time, 256 rows, 51 cycles | 7 | 30 | 22 | 12 |

The best individual count moves from hop 2 to hop 3 in all four trees. The **larger problem is losing the useful trigger**. A perfect ranking network cannot retrieve a discarded path. On the repeated walk, 392,956 second-hop targets matched earlier paths and fit at 21 cycles. Only 1,018 met that condition in the bounded table. On the first walk, no such previous path existed at any distance.

The bounded replay starts empty at the measurement boundary and uses recorded Fast demand callbacks, with one path-table read per cycle. It stops before neural filtering, launch conflicts, queueing and closed-loop effects. For the fill diagnostic we match the physical source line between its first recorded L1 miss and retirement, using the first fill at L2 or LLC. Level 0 in the CSV means both levels pooled. We charge no extraction or wire time in the zero-delay scenario. The replay measures a timing opportunity and omits competition from its own predictions.

## An A design worth testing

1. **Keep Fast and B.** Keep Gate A responsible for whether an earlier traversal is worth using. Compare today's four adjacent offsets with a compact far target plus continuation information, including the saved bits in the number of entries. A table entry should earn retention by repeatedly enabling a useful early start. A small sample of evicted entries is needed to measure the opportunity lost to replacement.
2. **Move the learning target earlier.** Train a shared small scorer at insertion and use it on a table hit. Inputs available online include past recurrence, hop agreement, measured issue spacing, prior demand and translation service, recent late and timely feedback, and current issuer occupancy. An insertion decision sees only the completed path. The query decision can choose stop, a stored jump or a jump with bounded continuation. Generate addresses from validated data. Sweep jump spacing, entry formats, state lifetimes, neural width and action thresholds on training inputs with one total bit budget. A single noisy 21-versus-51 split does not justify a hard-coded hop rule.
3. **Separate three labels.** Predict whether a target will recur on the next visit, whether it is still needed beyond Fast+B and whether there is enough lead. Distinguish a useful late request from a timely one and from an unused request. Learn these outcomes offline. Calibrate the actual decision in full training windows using IPC, extra traffic and work. Do not label individual loads with the total elapsed time of a group delay. Keep per-load ROB outcomes for validation.
4. **Use a comparison only when the operand is genuinely available.** Learn the load, compare and select relationship from committed dataflow. Preserve the current lookup's ready key when the producer can be identified. An earlier speculative jump can then follow a real child instead of forking. A residual edge with no reliable direction should be allowed to stop. The observation above provides no implementation of operand recovery.
5. **Control cost.** Try one exact decision entry first, then test whether it is preferable to move scoring to history changes. Charge lookup ports, stored tags and contention. Compare full execution against the current A and Fast+B on new inputs. Do not claim a timing or energy win for these changes from the replay alone.

## Ideas from the literature

| Paper | What is useful here |
|---|---|
| [Roth and Sohi, Effective Jump-Pointer Prefetching](https://www.cs.cmu.edu/afs/cs/academic/class/15740-f02/public/doc/discussions/uniprocessors/cache_perf/roth_isca99.pdf) and [Push Prefetching](https://scholars.duke.edu/publication/851955) | Jumping over serialized loads and beginning the next dereference in the memory hierarchy both have prior art. |
| [Triangel](https://arxiv.org/pdf/2406.10627#page=7) and [Streamline](https://www.cs.utexas.edu/~lin/papers/hpca26.pdf#page=4) | Tune how far ahead to store a relation separately from how many requests to send. Reduce duplicate temporal metadata. |
| [Path Prefetching](https://ceca.pku.edu.cn/docs/20190308094948971838.pdf#page=2) | Neighboring search keys can share traversal paths in ordered indexes. The original mechanism has software help for the key. The prefix experiment above tests a much smaller hardware hypothesis. |
| [ICP](https://arxiv.org/pdf/2605.15645) and [Load Driven Branch Predictor](https://arxiv.org/pdf/2009.09064) | Use committed dependencies and returned data to reconstruct the computation. Check live operands and the time at which the computation can start. A conditional move matters even without a direction branch. |
| [A2P](https://link.springer.com/article/10.1007/s42979-024-02989-w) and [Attention, Distillation, and Tabularization](https://arxiv.org/abs/2401.06362) | Multi-label prediction is useful for multiple actions. A spatial delta bitmap cannot encode every random pointer. Reduce repeated neural work where the inputs recur. |
| [Pythia](https://arxiv.org/pdf/2109.12021#page=5) | Separate late, useful, unused and skipped requests and consider resource pressure. This can inform supervised targets without adopting online reinforcement learning. |

These are design references. No paper is a measured baseline in this experiment.

## Reproduction

After the [gem5 runs](methods.md#reproducing-the-study), in the same prepared environment run

```bash
g++ -O3 -std=c++17 -Wall -Wextra analysis/relay_reuse.cc -o raw/brain/relay/reuse
python -B analysis/relay_context.py
python -B analysis/relay_context_plot.py
```
