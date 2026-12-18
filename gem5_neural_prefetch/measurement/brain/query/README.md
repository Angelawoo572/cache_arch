# Starting a pointer traversal from a future query

**[Follow-up on all 21 inputs](../compare/README.md)** · [Revised Gate A + MLP](joint_scope.png) · [Matched gate and field choices](joint_factorial.png) · [Register keys on binary search trees](../compare/design.png)

[Architecture](architecture.png) · [Methods and commands](methods.md) · [Discovery code](../../../analysis/qdiscover.hh) · [Live walk](../../../sim/np_ext/query_path.hh) · [Six field selectors](transfer_effects.csv) · [Wider evaluation](effects.csv) · [Hardware](hardware.csv)

The earlier A could jump ahead on a repeated list. On a four-way trie it often knew where the last query went while the next query took a different branch. Only [14.8% of repeated departures](../retain/transfer.md) from a parent in the residual set chose the same child. The new A learns which bits of a possible query value are associated with each outgoing pointer. It can then fetch a future query and start walking before the CPU reaches it.

![Architecture and timing](architecture.png)

## An example of what the hardware discovers

Imagine that a load keeps returning unrelated 64-bit values from consecutive addresses. Some of the next loads return pointers into lines visited immediately afterwards. A groups those observed pointers by position in the line and distance along the path. Suppose the values associated with word 3 always have one particular bit set while those associated with word 4 always have it clear. That bit becomes evidence about the next branch. Hardware discovers which bit and which two words to compare by watching execution.

Once enough history agrees, Gate A selects a lead. A projects the key **address** using observed strides and reads the actual word. A remembered prefix can skip several upper nodes. At a fork the neural selector chooses a word from those it has seen. The selected word still has to be read from a translated, accessible cache line. This gives the next pointer. On a chain with no eligible key, A retains its earlier temporal jump and returned-field mechanisms. Gate B and B keep their own descriptors and decision path.

The system can discover this particular kind of dependence without receiving a node layout, PC list, key shift, branching factor or benchmark identity. Its assumptions still matter. It needs an observable stream of aligned 64-bit keys, stable bit-to-field associations, a repeated starting line and a sequence of visible links. It cannot in general reconstruct keys that never appear as load values or evaluate arbitrary comparisons between a query and a node.

## How much does the current key matter?

![Key ablations](key.png)

The [early fits](field_selected.csv) reached 100% accuracy **conditional on the correct field being in the candidate list**. All 61,099 validation rows reduce to 208 distinct neural inputs. Only 68 distinct inputs remain after masking the key features. Retraining cross-attention without those features reduces the mean of the two programs to about 37%. The hardware has already isolated strong predictors before any neural computation starts. Export checks compared all 7,331,880 logit positions across six families and five fits with the integer C++ implementation.

In [separate replay](association.csv) on the new four-way layout, the detector found 13,896 candidate starts. The online eligibility test accepted 13,894 of these starts. Substituting independent random words only for the candidate keys reduced this to eight with seed 811. No branch model weights were updated online. The experiment tests dependence on the association even with the same node addresses and pointer values. It cannot show that a neural selector is required.

## Launch timing and memory

![Lead and storage sweep](screen.png)

On the two [early gem5 programs](train_effects.csv), waiting for the current key gave 1.001× the IPC of the previous A. Projecting eight queries ahead gave 2.642×. Both comparisons kept the original eight-walk geometry and the cost of scoring all possible leads. The best early capacity used prefix depth 4, 256 entries, 16 concurrent walks and a 24-level bound. Keeping more walks in flight lets the machine serve independent queries while each one waits for its next pointer. The sixteen walks share eight packet slots and the same cache ports with B.

## Four branching inputs in gem5

These results cover two new synthetic inputs with two or four children, reversed key traversal relative to training at that fanout, changed field offsets and independent seeds, plus two earlier radix layouts. We ran all six selectors on each input and all five fits. [All 164 rows](transfer_live.csv) include 120 new measurements and 44 controls. All branching comparisons use 500,000 warm-up instructions and two million measured instructions on an x86 O3 core. The previous A includes Fast, B and the [earlier temporal MLP](../retain/README.md).

![Field model IPC and cost](runtime.png)

| Selector | IPC ratio vs previous A | Fit SD in pp | IPC ratio vs Fast | Accuracy | Timeliness | Coverage | MACs per load |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous A | 1.000 | — | 0.998 | 48.54% | 98.95% | 2.02% | 2.69 |
| Single-head cross-attention | 1.811 | 33.86 | 1.808 | 93.75% | 97.60% | 62.72% | 44.39 |
| Two-head cross-attention | 1.591 | 19.48 | 1.589 | 93.25% | 97.48% | 55.30% | 40.45 |
| Single-head self-attention | 1.430 | 11.52 | 1.428 | 91.81% | 96.94% | 41.75% | 87.73 |
| Two-head self-attention | 1.215 | 3.69 | 1.213 | 89.19% | 97.95% | 23.18% | 60.72 |
| Recurrent encoder–decoder | 1.837 | 35.64 | 1.834 | 93.82% | 97.68% | 63.02% | 65.00 |
| Independent MLP | 2.331 | 80.86 | 2.327 | 93.18% | 96.59% | 73.74% | 37.79 |

[Aggregate ratios](transfer_groups.csv) are geometric means across programs and fits. Plot bars show per-program arithmetic means. Fit SD uses the five per-fit geometric means. Each selector improved IPC in all 20 of its paired runs here. Variation is large. On the new four-way input, MLP ranged from about 1.3× to 4.1× the previous A. A single fit would be misleading.

A [paired replay](field_errors.csv) isolates field selection from runtime. Across the same 3,445,650 scored branch events, including repetitions across five fits, single-head self-attention selected the correct pointer 3,444,761 times. The independent MLP got 3,444,740 right. That is **21 extra correct choices** for self-attention. Its live path had 38,703 rejected neural reservations per fit versus 3,294 for the MLP. The replay includes 300 choices where the correct field was absent. A replay choice follows the recorded branch even after an error. A live walk can diverge or stop.

Four-way field inference needs 9 cycles with the MLP, 35 with single-head cross-attention and 98 with single-head self-attention. The shared unit serializes the heads. Self-attention compares each field to every other field even when the visible key bits already distinguish them. The encoder–decoder encodes and rereads a short candidate list. These are tiny online architectures. They do not evaluate a full sequence model on all future nodes.

![Packet and load outcomes](traffic.png)

Relative to the previous A, single-head cross-attention gained a net 149,086 timely loads per fit across these four inputs. The independent MLP gained 176,159. Cross-attention raised first-use packet accuracy from 48.54% to 93.75%, while first-use timeliness declined from 98.95% to 97.60%. Fast already had high conditional timeliness on a much smaller set of first uses.

Mean DRAM bytes per instruction decreased by 0.76% for cross-attention. Read queues still grew. Roughly the same number of bytes moving in fewer cycles requires greater throughput. On the route-at-zero layout the shared engine rejected an average of 9,906 neural operations per fit on the query path. The [per-input measurements](transfer_effects.csv) include translation misses, MAC queueing, update drops and MSHR blocking. The added query hardware is 7,998 B with cross-attention, including 4,096 B for saved prefixes and 368 B for the field network and its scratch state. A together with B and shared state totals 49,677 B over Fast under the [storage model](hardware.csv).


The new four-way input illustrates the pressure on translation. The ML translation miss counter rose from 1,495 to 80,111 for single-head cross-attention and the average DRAM read queue rose from 1.77 to 3.10. L2 and L3 MSHR blocked cycles remained zero on the four inputs for this model. Packet bytes alone do not capture the cost of reading each successive pointer.

## How much did Gate A learn about timing?

![Duplicate decisions and matched lead policies](gate.png)

Suppose query 20 asks for query 28 and query 24 also asks for query 28. A label that credits each source independently pays twice. A change in lead can skip another destination. On the early validation set, two of the original five fits repeated 299 and 376 targets among 5,219 sources. They also had the lowest four-input IPC ratios. We kept the original training data, ran the [calibration again](unique.csv) with at most one credit per destination and charged every request. This changes model selection, including width and label. It does not add a runtime duplicate table.

| Cross-attention policy | IPC vs previous A | Fit SD in pp | Accuracy | Timeliness | Coverage | Net timely loads per fit |
|---|---:|---:|---:|---:|---:|---:|
| [Original Gate A](transfer_groups.csv) | 1.811× | 33.86 | 93.75% | 97.60% | 62.72% | +149,086 |
| [One credit per target](unique_groups.csv) | 2.050× | 0.81 | 94.57% | 98.27% | 66.68% | +158,815 |
| [Force lead 8 after scoring](lead_groups.csv) | 2.066× | 0.13 | 83.66% | 86.82% | 59.57% | +141,358 |

The revised gate chose 16 on 320,690 live decisions and skipped four. Its eight hidden units cost 184 MACs, 16 modeled cycles and 228 B including scratch space. The original gate used two units, 46 MACs, eight cycles and 78 B. The lead-8 diagnostic used the best forced lead from the early sweep and kept the cost of the original gate. The two gates are different configurations. The comparison cannot isolate the loss function alone.

Charging each target once made the results more stable here. There is little evidence of useful per-query adaptation on these inputs. A larger net count of timely loads also failed to guarantee a higher geometric mean IPC. Each program has a different number of misses, and execution depends on which delays overlap.

Both the revised gate and the decision reuse study below were prompted by the first results on the four layouts. They are follow-up measurements. Their settings came from the two early programs. Neither changes the primary results above or the broader test below.

## How much inference can repeated inputs save?

![Exact reuse of field decisions](reuse.png)

After warm-up the two-way layout repeatedly produced the same small set of tokens. On that input every measured multi-field choice in the reuse variant hit a cached decision, even though A still needed the actual words for all those pointers. On the other three inputs about 28–30% of completed cross-attention choices hit. A matching entry supplies only the winning position. A different current pointer can lead to a different child even on a hit.

The [initial indexing experiment](reuse_screen.csv) had few hits. Repeated features canceled in an XOR fold. We used the early observations to choose seven individual bit positions that distribute those snapshots across more entries. The [early gem5 sweep](bits_screen.csv) selected 128 rows. Each decision lookup now adds three cycles. The extra 4,743 B includes the full input for equality, a compact result, publication time and index positions. The table is private to the installed selector.

| Matched change over the same model | Reused decisions | System MACs per load | IPC change | Faster pairs |
|---|---:|---:|---:|---:|
| Cross-attention with reuse | 44.46% | 44.39 → 30.60 | +7.045% | 19 / 20 |
| Independent MLP with reuse | 45.67% | 37.79 → 25.44 | +2.685% | 17 / 20 |

The [reuse runs](reuse_live.csv) retain the original gate. Adding the table to the MLP yielded the largest four-input ratio observed, 2.393× the previous A. The fit SD was 86.74 percentage points. It costs 12,427 B beyond the previous A, including the 7,684 B query extension. Reuse is more compelling for the slower cross-attention model if MAC throughput is limiting. A design with little spare storage can omit it. Combining the revised gate with reuse would require another measurement.

## What transfers beyond the branching programs?

![Twenty-one inputs, with a separate scale for the seventeen other cases](scope.png)

The [full comparison](groups.csv) uses the original gate and single-head cross-attention throughout. Relative to Fast, IPC rose **18.03%** across 21 inputs. Relative to Fast+B it rose **12.60%**. Relative to the previous temporal A it rose **12.00%** with a fit SD of 4.07 percentage points. These ratios describe this mix of microbenchmarks. It includes four closely related branching programs and several sizes of the same traversal.

| Group | Pairs | IPC vs Fast | IPC vs previous A | Faster / equal / slower vs previous A | Eligible starts |
|---|---:|---:|---:|---:|---:|
| Four query layouts | 20 | +80.832% | +81.130% | 20 / 0 / 0 | 344,790 |
| Other seventeen inputs | 85 | +6.757% | +0.018% | 9 / 70 / 6 | 0 |
| All inputs | 105 | +18.030% | +11.996% | 29 / 70 / 6 | 344,790 |

The [per-group counts](scope.csv) average starts per fit. This table sums starts across all five fits. The [two new layouts](paired.csv) averaged 2.216× the previous A, compared with 1.481× on the two earlier layouts. All 20 branching pairs improved. Across all 21 inputs, first-use packet accuracy, timeliness and coverage were 36.55%, 48.93% and 13.03%, up from 31.18%, 43.04% and 10.59% for the previous design. These ratios pool counts. The geometric mean IPC gives each input equal weight.

### Why different programs respond differently

- **Repeated lists.** The previous A already handles remembered hops. The new path found no eligible start on these lists. Their matched cycle counts stayed identical.
- **Binary search.** In the [tree program](../../../workloads/micro/tree.c), half the query keys come from a pseudorandom generator and the others use random loads. Comparing a key with the current node determines the next direction. [Retired evidence](discovery.csv) contained thousands of pointer transitions but no eligible starts. Stable query bits at a given depth do not capture that comparison.
- **Indirect arrays.** In the [index tests](../../../workloads/micro/multilevel.c), a producer returns a 32-bit array index. B already knows how to combine such a value with a base and scale. The full design gained 30.90% on single indexing and 32.25% on double indexing over Fast, while the new A launched zero queries on either. Hashing also remains unresolved. The full system was 0.024% and 0.174% slower than Fast on the two hash inputs.

For fourteen of the other seventeen programs all five fits were cycle-identical to the previous A. In the remaining three cases an extra observation queue and wakeups can perturb issue timing even when no new walk launches. Single indexing changed by −0.0111%, double indexing by +0.0068% and CSR by +0.3076%. The CSR effect ranged from −0.215% to +0.565%. We give the query predictor no credit for these differences. In particular, double indexing changed 132,367 misses to timely and 132,149 in the opposite direction per fit. The net change was only 218. The detector also dropped 403,644 observations per fit there. The opportunity to simplify idle observation and its effects on shared scheduling remains open.

## What the experiments support

With a stable relation between query bits and pointer positions, the hardware can discover a stream, read a future key, reuse the start of a path and overlap the rest with current work. On the four layouts, cross-attention covered 62.44% of the original misses that Fast, Fast+B and the previous A all left unresolved under the residual definition in the [methods](methods.md). It saved 16.62 million execution cycles on average per fit summed over the four inputs. The cumulative time that loads spent pending at the ROB head fell by 16.76 million cycles. Those two totals cannot attribute individual saved cycles to a learned critical path.

For this evidence I would keep A and B separate. Their triggers and operands differ, and the implementation already shares the expensive resources. No experiment here trains a joint A+B model. For the new field choice I would carry forward the independent MLP as the lower-latency option. It beat single-head cross-attention in 19 of 20 matched runs. The gain from knowing the future query is much better established than a gain from attention or a variable lead. The [per-fit data](lead_by_fit.csv) retain the slow seeds.

The next challenge for a general-purpose predictor is a search key that never appears in a regular load stream, or a decision that depends jointly on the key and a value in the node. Any design addressing those cases must explain when the key and comparison operands are available.
