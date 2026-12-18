# Compact subtree prediction and full-system IPC

[All inputs and per-fit IPC](ipc.csv) · [Evaluation groups](summary.csv) · [Tree design and retirement wait](trees.md) · [Gate A](../lead_probe/README.md) · [Pressure](pressure.csv) · [Reproduction commands](methods.md)

**Over 35 evaluation inputs, the complete system improved geometric mean IPC by 28.77% over Fast and 56.76% over NoPF.** It was faster than Fast on 27 inputs, tied six and was slower on two hashes. Across five fits the standard deviation of the aggregate improvement over Fast was 0.05 percentage points. The mix includes several inputs from the same program. This dispersion measures sensitivity to fitting the weights.

The biggest gains came from reading future keys on four branching workloads. Excluding those four reduces the improvement over Fast to **15.11%**. On eight graph windows the gain was **44.62%**. All 40 graph pairs were faster. Neither the graph windows nor SpMV invoked the new subtree ranker. Their speedups belong to the complete system.

## Which system did we run?

Stride and SPP stay active as Fast. The learned system adds the existing temporal and returned-field paths, the future-key path, the comparison walker, B and their indicators. They share issue and address translation resources with an L2 target. The earlier [shared producer path](../transfer/README.md) and Gate B retain their weights and timing. A true data read supplies the next pointer. The same [plan per fit](plans.csv) runs on every input.

A regular stream of search keys uses the revised Gate A and a **two-hidden-unit MLP** to choose the next pointer field. A separate trigger recognizes a key at a retired comparison, including one generated in a register. Two prefix banks with four-bit local endpoints supply subtree lines. When two different addresses qualify, a **single-head cross-attention** model ranks them. This plan won the initial early-window sweep. The [precision follow-up](#which-a-would-we-use-next) tests a stronger alternative on the trees.

| Input group | Inputs | Full vs Fast | Full vs NoPF |
|---|---:|---:|---:|
| Four branching layouts | 4 | +207.15% | +212.05% |
| Binary search trees | 4 | +4.04% | +4.30% |
| Repeated lists | 5 | +2.95% | +4.17% |
| First traversals | 2 | +0.008% | +0.004% |
| Single/double indexing and CSR | 3 | +34.31% | +61.12% |
| Hashes | 2 | −0.10% | −0.13% |
| Original stride | 1 | 0.00% | +0.01% |
| Eight graphs | 8 | +44.62% | +94.96% |
| SpMV | 1 | +24.90% | +73.34% |
| Stencil | 1 | 0.00% | +230.83% |
| Regular streams, varied work per load | 4 | 0.00% | +77.47% |
| **All evaluation inputs** | **35** | **+28.77%** | **+56.76%** |

The complete system matches Fast cycle-for-cycle on all six ties. In particular, stencil and the four streams show strong speedups of Fast itself over NoPF. The original stride input barely benefited from Fast. Two hashes regressed by 0.024% and 0.174% against Fast.

![Complete system IPC on 35 inputs, showing both denominators](ipc.png)

**Scope.** The 21 traversal inputs improved 31.03% vs Fast and 35.33% vs NoPF. The 14 [additional programs and graph windows](../compact_extra/README.md) improved 25.45% and 95.45%. Each row is a complete O3 gem5 measurement window, after warm-up, of two or twenty million retired instructions. The previously used development tree is included. Excluding it gives +29.56% vs Fast. The two BFS control captures agree on every ordered load PC and byte address but differ in return-value hashes. Excluding these two gives +29.89%. All runs used live operands.

We also measured five training-only inputs with the same predictor images. The [combined file](ipc.csv) identifies them explicitly. Pooling all 40, **including training**, gives +34.40% vs Fast and +59.90% vs NoPF. Use the 35-input result for comparisons. The [scope table](ipc_sets.csv) separates these means. The eight graphs participated in earlier B development, so evaluation here means evaluation of the updated A on the stated set.

## Which A would we use next?

**Use a 24 KiB directory, two bits per endpoint and the eight-hidden-unit MLP as the next tree candidate.** The old directory used 32 KiB. On three evaluation trees, the two-bit MLP increased the hit rate from 55.0% to 59.6% and the average depth on a hit from 13.98 to 14.67. Actual full-system IPC rose by 1.19% over that prior directory and by 4.12% over Fast. A 12 KiB option also beat the prior directory by 0.20%. The [tree report](trees.md) separates the replay depth from the live IPC measurements.

![Subtree storage options, rank costs and effects on matched gem5 windows](alternatives.png)

The main plan required 76,607 B above Fast. The follow-up two-bit MLP needs 76,161 B at the same directory size and the 12 KiB option needs 63,873 B. These are logical storage estimates with modeled latency. A two-line ranking takes 240 MACs and 13 compute cycles with the MLP, 464 and 39 with one attention head, or 464 and 55 with two. Lookup and scheduling cost additional cycles. Most queries never invoke a ranker. The complete system averaged 12.47 MACs per committed load over the 35 inputs.

On the original 21 inputs, adding the new four-bit compact directory in place of its predecessor gained 0.177% overall. All 85 non-tree pairs tied the prior directory in elapsed cycles. This isolates the contribution of this particular change within that suite.

### Why keep the existing lead gate for now?

The [202-run study](../lead_probe/README.md) found that the replay reward saturated, the gate ranked larger distances monotonically and the threshold almost never blocked an eligible key. It effectively chose a 16-key lead. Forcing 16 while charging the same inference cost changed IPC by +0.17% with a 0.29 percentage point standard deviation. Forcing 32 improved packet timeliness but reduced IPC by 6.87% as concurrent walks filled. The smaller eight-distance model lost 5.14%. These results support keeping the current configuration for this experiment. They leave open whether learned distance selection adds value.

## Traffic and retirement tradeoffs

| 35 evaluation inputs | Fast | Complete |
|---|---:|---:|
| Packet accuracy | 39.42% | 47.65% |
| First-use timeliness | 71.87% | 67.75% |
| Timely coverage of original misses | 6.71% | 39.11% |
| DRAM bytes per thousand instructions | 4,352.69 | 4,734.02 |
| Mean memory read queue | 4.20 | 6.43 |
| L1D MSHR blocked cycles per thousand instructions | 518.86 | 159.50 |
| L2 MSHR blocked cycles per thousand instructions | 0.00 | 2.39 |
| L3 MSHR blocked cycles per thousand instructions | 0.00 | 0.00 |
| DTLB read miss rate | 14.83% | 13.72% |

Timely coverage gained 5.772 million loads and lost 0.143 million per fit, a net gain of 5.629 million. Many additional requests arrived late. The [pressure counters](pressure.csv) show **8.76% more DRAM bytes per instruction** overall and 17.94% more on the graphs. The supplemental path encountered about 340,248 full-issuer events and 627,560 rejected translations per fit. These are events, which can include retries. Packet rates pool events, the queue averages weight inputs equally and the MSHR and DRAM rates here pool the measured statistics intervals. [Methods](methods.md) gives the denominators.

At the original four-bit setting, the three evaluation trees had 205 fewer timely loads per fit than the prior directory, yet elapsed time fell by 513,442 cycles. The newly timely loads carried much more ROB-head wait per changed load. At two bits both coverage and elapsed time improved. The two observations suggest looking at which requests switch status and where retirement actually waits. Neither result establishes that the model learned the critical path.
