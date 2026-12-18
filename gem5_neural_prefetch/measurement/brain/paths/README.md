# Learning a pointer path that survives the next traversal

[Design and commands](methods.md) · [Architecture](architecture.png) · [Paired results](effects.csv) · [150 executions](live.csv) · [Delay interventions](delay_summary.csv) · [Code](../../../analysis/path_memory.hh)

On the 98,304-node shuffled list, a 256-entry table retained enough old paths to improve IPC by **0.932% over Fast+B**. The [previous temporal design](../temporal/README.md) gained nothing on this input. This version also improved IPC on two new shuffled lists larger than the 2 MiB last-level cache. A first traversal with no repeated nodes still offers no usable path.

## What did A change?

An L1 miss on a node can trigger prefetches for the second through fifth successors before the current next pointer returns. The source must match an older table entry, and each recorded transition must have matched a returned word to the following node's address. B can use a new producer value to generate indirect addresses. Fast continues to run Stride and SPP independently.

![How Fast, the two Indicator networks, A and B interact](architecture.png)

The [prior spatial A](../temporal/removing_spatial.csv) had a small mean effect on the earlier graphs. Removing it lost 0.087% IPC on average and 2.875% on BFS Urand. Those measurements motivated a separate investigation of long recurrence. The results below measure the new temporal A on ten intact program windows. The original graph, SpMV and IMP results refer to **earlier designs**. Replacing spatial A throughout that suite remains untested.

## Does it help at runtime?

We compared Fast+B with two versions of temporal A. Both update history online and keep weights fixed. Timing predicts whether A can reach a demand left late or missed by Fast and Fast+B. The ROB-weighted policy emphasizes targets that blocked retirement while waiting for data under Fast. We used only the two early windows for selection. See [workloads, labels and training](methods.md#what-was-selected-before-testing).

| Input | Timing A vs Fast+B | ROB-weighted A vs Fast+B | Fast+B and timing A vs Fast alone |
|---|---:|---:|---:|
| 24,576 nodes, cache-resident | +1.354% | +2.030% | +3.359% |
| 65,536 nodes, new shuffle | +1.320% | +1.280% | +3.588% |
| 98,304 nodes | +0.932% | +0.894% | +1.903% |
| 131,072 nodes, new shuffle | +0.687% | +0.650% | +1.148% |
| Deeper hash chains | +0.463% | +0.386% | −0.502% |
| Search tree | +0.043% | +0.012% | +2.109% |
| Original hash | +0.010% | +0.004% | −0.048% |
| Original list, first traversal | 0 | 0 | −0.005% |
| CSR gather | 0 | 0 | +39.536% |
| Fixed stride | 0 | 0 | 0 |

![Five-fit IPC, net timely loads and DRAM change measured in gem5](live.png)

Five seeds improved IPC on each repeated walk under both policies. The three larger walks favor timing A on average. The small walk favors ROB weighting, with no DRAM traffic during measurement. Gains on deeper hash chains recover only some of the loss to Fast. On CSR, B accounts for the observed speedup. Temporal A sent zero packets there, on stride and on the first traversal. The results support a narrow claim about repeating dependent traversals.

### Where did the time go on the 98,304-node list?

| Five-fit mean | Fast+B | Timing A added | ROB-weighted A added |
|---|---:|---:|---:|
| IPC | 0.01310 | 0.01322 | 0.01321 |
| CPU cycles saved vs Fast+B | 0 | 1,409,459 | 1,353,635 |
| Timely loads gained / lost | — | 5,277 / 209 | 5,119 / 208 |
| Net timely loads | 0 | 5,068 | 4,910 |
| Timely coverage of NoPF misses | 0.659% | 1.673% | 1.641% |
| Useful packets per issued packet | 8.834% | 19.700% | 19.402% |
| Timeliness among useful or late uses | 100% | 98.278% | 98.806% |
| Change in DRAM bytes per instruction | — | −0.015% | −0.010% |
| Average controller read queue | 1.050 | 1.070 | 1.068 |
| Translation misses / rejections | 19,699 / 135 | 24,675 / 133 | 24,490 / 134 |
| Executed MACs per retired load | 0.749 | 0.924 | 0.972 |

Timing A sent 5,171 packets with 4,937 local first uses on average. The packet quality figures in the table pool all paths. This run saved as many pending cycles at the ROB head as elapsed cycles. All three policies recorded zero issuer-full events and zero MSHR-blocked cycles at L2 and L3. Independent rounding can change differences by one. The [raw rows](live.csv) include counters for translation, queueing, MAC waits and dropped decisions.

## Which load actually controls progress?

The 98,304-node loop loads a key and a next pointer from one line. The earlier instruction at `0x4007b0` adds the key to a sum. The following instruction at `0x4007b3` supplies the next node address. We found that **every** newly timely load with a shorter service interval in the intervention group was a key. Every partner pointer got the same reduction in service time and was unmarked by the timely-use counter. We verified that each pointer value in the Fast trace matched the next node's address.

![Same visits and identical delay, applied to one field at a time](delay.png)

| Five-fit means on identical visits | Timing | ROB-weighted |
|---|---:|---:|
| Matched key and pointer pairs per execution | 5,277 | 5,119 |
| Total delay applied to either field, cycles | 1,530,872 | 1,483,473 |
| Pending cycles at ROB head for keys under Fast alone | 1,607,849 | 1,559,299 |
| Pending cycles at ROB head for pointers under Fast alone | 0 | 0 |
| Original pending cycles at ROB head for keys under Fast+B | 1,599,478 | 1,550,015 |
| Original pending cycles at ROB head for pointers under Fast+B | 0 | 0 |
| Extra elapsed cycles delaying only keys | 0 | −2,648 |
| Extra elapsed cycles delaying only next pointers | **1,475,617** | **1,477,491** |

Delaying the next pointers slowed every rerun. Delaying keys left nine of ten executions unchanged. One ROB-weighted rerun took 13,239 fewer cycles. The perturbation is applied after data returns. It can shift other requests, dependent issue and retirement. Consequently, a delayed execution can give back more time than A originally saved.

The earlier key can occupy the ROB head while the pointer is still pending. By the time the pointer reaches the head its data can already be ready. Yet that value determines when the next iteration can issue. These results show **execution sensitivity to the readiness of the pointer chain** on this input. They do not establish that the network can recognize individual critical loads. The paired intervention is a follow-up to the key result and uses one workload.

The Fast-only weights also concentrate on the key. This suggests using ROB exposure as a line-level training weight while retaining a separate signal for whether a value feeds a later address. A model that predicts dependency importance would need validation on new programs, especially when several independent chains overlap.

[Key plans and counters](delay.csv) · [Pointer plans with matched key hashes](delay_link.csv) · [Five-fit means](delay_summary.csv) · [Validation procedure](methods.md#dependency-test-on-the-repeated-list)

## What does the network contribute?

![Memory lifetime and eight ways to rank the same paths](memory.png)

**Remembering a useful key is the first bottleneck.** On the 98,304-node list a matching query follows its previous committed visit by 196,608 load positions and a median of 30.31 million cycles. In the [fixed-size replay](distance.csv), overwriting on collision, or protecting a row for 2²⁰ or 2²⁴ cycles, yielded zero hits. With 2²⁸-cycle protection, 1,046 lookups found a path and 4,091 distinct targets had enough estimated time. The live simulation saw 1,302 hits per fit after warm-up. These windows are shorter than the longest protection interval, so they do not determine its ideal upper limit.

**Most retrieved paths already have useful choices.** Under the timing objective and a common delay, a two-head attention model reached 15,607 targets across all ten inputs with at most two outputs. The compact MLP reached 15,613. At the modeled 171-cycle and 21-cycle handoffs, these became 7,958 and 15,613. These are five-fit means from [offline replay](encoder_summary.csv), where the short cache-resident walk contributes many targets. A more parallel attention design could reduce the latency penalty. Equal-delay results provide little evidence for additional predictive value from multi-head mixing here.

**A smaller gate is adequate for the large lists.** All five timing fits admitted all 912 calibration queries. At runtime every timing fit also granted all 1,302 table hits on the 98,304-node walk. These experiments support using temporal memory with a small scorer. They leave the value of neural filtering on this input unresolved.

![Variation of gate admissions, issued packets and IPC with training seed](variation.png)

On the cache-resident walk, timing A sent between 5,746 and 19,020 packets, with an IPC standard deviation of 0.728 percentage points. ROB weighting reduced that SD to 0.185 points and sent more packets on average. Both the gate and per-hop cutoff matter. Fit 12829 granted all the timing queries but issued the fewest packets. The two policies differ in gate width, loss and calibration, so the full difference cannot be attributed to a single training change.

### Hardware decision

For the next evaluation of long, repeated walks I would use the timing model with a 6 → 2 → 1 Indicator and a shared 14 → 2 → 1 scorer. The 256-entry table occupies 6,784 B. With buffers and model state A adds **7,842 B**. A hit costs 14 MACs for the gate and up to 120 after permission. The estimate for the first handoff is 21 cycles on a full path before contention. The [hardware ledger](methods.md#how-much-hardware) explains which costs are modeled. Using one model across all inputs keeps this comparison free of workload-specific switching.
