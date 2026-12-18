# Can A predict the next nodes before the pointer returns?

The useful distinction is **what the processor knows at the moment of prediction**. B can turn one fetched index into two addresses. Temporal A uses a prior visit to forecast a path as soon as the current node misses in L1. This experiment replaces the spatial CNN and its gate while preserving the [existing Fast+B policy](../admission/README.md).

## Where does A save time?

![Matched gem5 outcomes and the number of reachable targets](live.png)

We measured three policies in each of eight windows with five fits. The main comparison includes [120 live runs](live.csv). A separate [compact scorer test](compact.csv) adds 15 executions and reuses 15 matched controls. We checked each retired load's PC and virtual address, the ROB counters and the reference cycles. The replay audit matched all 417,300 integer gate and rank score evaluations between C++ and Python.

| Input | Timing A vs Fast+B | ROB-weighted A vs Fast+B | Compact ROB-weighted A vs Fast+B |
|---|---:|---:|---:|
| Original list | 0 | 0 | — |
| 98,304-node repeated walk | 0 | 0 | — |
| Original hash | 0 | 0 | — |
| Deeper hash chains | +0.110% | +0.073% | +0.089% |
| Tree | +0.018% | +0.026% | +0.022% |
| CSR gather | +0.147% | 0 | — |
| Stride | 0 | 0 | — |
| 24,576-node walk, follow-up | +0.892% | +0.834% | +0.878% |

The [summary by input](effects.csv) includes variation across five training fits. In the smaller walk, timing A saved 188,263 elapsed CPU cycles and 188,263 pending cycles at the ROB head per fit on average. It gained 9,762 timely loads and lost 2,008. These figures describe the same execution from different perspectives. All three policies and their Fast+B control recorded **zero DRAM bytes during measurement**. This result supports earlier delivery for a cache-resident walk. The original and larger walks still have no IPC improvement from A.

The [compact scorer](compact_summary.csv) kept the same pending gate and reduced the ranker from 360 to 90 MACs per granted query. On the small walk it reduced total neural work from 4.56 to 3.42 MACs per load, winning all five pairs against the eight-unit pending ranker. Timing A still had the best mean IPC on this diagnostic. The three compact checks are targeted follow-ups.

On deeper hash chains, the timing policy sent 948 A packets per fit and the pending policy sent 377. Throttling reduced IPC gains here. Even with timing A, the complete machine ran 0.85% slower than Fast alone. CSR had only 2.4 local packets per fit and no locally attributed first uses, so its IPC change cannot be credited directly to accurate A predictions. Queueing can change the timing of other requests.

## Why change A?

Across eight graph windows and five fits, the spatial system gained 44.75% IPC over Fast. Fast+B gained 44.62%. [Removing the spatial gate and CNN](removing_spatial.csv) changed IPC by −0.087% on average, with a sample SD of 0.119 percentage points across fits. DRAM traffic fell 2.81%. The average hides a real cost on BFS Urand, where the removal lost 2.87% in the five-fit mean. On the original list and hash kernels the two systems took identical time in all five pairs.

The full system executed 20.08 MACs per retired graph load, compared with 14.64 for Fast+B. Those are pooled counts of executed operations, including both address paths and permission checks. The hardware has 32 parallel lanes. A fresh neural decision can require several cycles even when average activity is low.

## What does the network do?

Suppose a prior walk visited X, P, Q, R and S. At the next miss on X, A can suggest P, Q and S before the CPU knows the value of X.next. They may be megabytes apart. If this is a hash lookup, the search may end before Q. The scorer estimates which of those future lines are worth requesting. The stored lines supply the addresses. The model chooses a subset.

```mermaid
flowchart TD
  F["Fast • L1 Stride + L2 SPP"] --> I["Shared issue budget"]
  C["Retired loads"] --> H["Remember past line transitions"]
  X["L1 read miss on X"] --> R{"History for PC and X?"}
  H --> R
  R -->|yes| G["Gate A • 6 → 8 → 1 MLP"]
  G -->|grant| K["One shared scorer for P, Q and S<br/>14 → 8 → 1 MLP per candidate"]
  K -->|0 to 2 lines| Q["Translation and filtering"]
  C --> E["B discovers and verifies producer relations<br/>Single-head cross-attention"]
  E --> B["Gate B • original 12 → 8 → 6 MLP<br/>Use the B score"]
  B -->|grant or reuse| P["Early producer read"]
  P --> V["Returned value → up to 2 consumer addresses"]
  V --> Q
  Q --> I
  I --> L["Accepted learned lines enter L2"]
```

The two gates operate on different events. A can run on a miss while B is working on a different producer. Either, both or neither may contribute. Fast runs continuously. A history miss requires no neural computation on A. The diagram omits the queues and the producer read's own trip through the shared issuer.

| Step | Information available online | Decision |
|---|---|---|
| History write | Retired loads in program order. Consecutive accesses to the same line form one visit. | Once four later line transitions have retired, record the lines at +1, +2 and +4, past service, time separation and repeated matches. |
| History lookup | Load PC tag and exact byte address of the current L1 read miss | Read the previously published row. The PC and full address identify state. They do not enter either MLP as numbers. |
| Gate A | Previous source service, age, maximum target service, best and worst stability, and a repeated-target flag | One scalar decides whether to score three targets. |
| Scorer | Six query fields plus a three-bit lag identity, past target service, stability, separation, page match and a binned line-address XOR | Apply one set of weights three times. Drop the source line and duplicate lines. Keep up to two scores above the cutoff, highest first. |

Weights remain fixed. The path and stability counters update online. The rows capture recent line transitions from any load, including accesses interleaved with a pointer chain. Thus a remembered transition can be a wrong prediction for a different lookup. An unseen random pointer has no history to retrieve.

## Can attention choose better?

![Timing and ROB-weighted comparisons](rank.png)

The [model comparison](families.csv) holds the parent gate, candidate lines, labels, fit seeds and rank budget fixed within each loss. For the comparison below we disable only the final score cutoff and let every granted query choose up to two valid lines. Counts sum across seven test inputs within each fit and average over five fits. The rows use the timeliness objective. These are **offline distinct targets** with sufficient estimated lead.

| Ranker | Width | MACs per triple | First handoff estimate | At equal 28 cycles | At modeled delay |
|---|---:|---:|---:|---:|---:|
| Shared MLP | 6 | 270 | 25 | 368.8 | 369.6 |
| 1D CNN over lag order | 2 | 186 | 23 | 367.8 | 369.4 |
| Single-head query over three keys | 6 | 327 | 40 | 368.4 | 357.2 |
| Two heads over three keys | 6 total | 330 | 53 | 369.0 | 237.6 |

The CNN picked the best first line more often than the MLP picked it (75.1% versus 73.0% among granted queries with a timely candidate). With two choices, the difference nearly disappeared. With each early cutoff restored, the MLP reached 325.2 targets on 922.8 proposals. The CNN reached 257.8 on 810.8 proposals. The cutoff changes the traffic, so this second comparison addresses a different question.

The width sweep with the gate fixed selected six units for the timing MLP and two for the ROB-weighted MLP. The main gem5 pair uses the earlier joint sweep, which ties both widths at eight. The network-family comparison uses a common 360-MAC ceiling. Its attention delay assumes one shared exponent table and serialized heads. Different hardware would change these estimates.

## What limits the prediction?

| Test input | Full transition history | After sampling | After 256 direct-mapped rows |
|---|---:|---:|---:|
| Original list | 0 | 0 | 0 |
| 98,304-node repeated walk | 394,952 | 6,933 | 0 |
| Original hash | 671 | 2 | 1 |
| Deeper hash chains | 53,853 | 812 | 350 |
| Tree | 7,664 | 89 | 48 |
| CSR gather | 2 | 0 | 0 |
| Stride | 0 | 0 | 0 |
| 24,576-node walk, follow-up | 442,808 | 7,737 | 7,737 |

[Capacity replay](capacity.csv) counts distinct Fast+B residuals with a candidate that could arrive at a 28-cycle minimum plus observed service. It allows every candidate to issue and ignores contention. Full history removes sampling, replacement and port limits while retaining the same three lags and earlier retirement requirement. This estimates an opportunity bound for this mechanism. It does not give a bound on other temporal predictors.

The original walk does not repeat within the observed interval. The 98,304-node walk repeats, but the table loses the entire sampled opportunity. Under the selected hash, the smaller diagnostic preserves it. The main obstacle is how to represent enough useful transitions before they are overwritten. The 24,576-node input was added after seeing the large-table conflict result and stays separate from the test set.

## What should change next?

The [sampling sensitivity](walk_rates.csv) keeps the same 256 rows and varies only the admission interval in replay. Changing from one in 128 to one in 512 recovers 561 candidate targets on the large repeated walk. It loses 5,819 of 7,737 on the smaller walk. This diagnostic leaves the measured policy unchanged. It motivates a history that keeps stable transitions through a full traversal and measures the cost of extra metadata reads.

For the next pointer experiment, separate the address source from the neural decision. At a demand miss, retrieve a remembered path. Where the next link is unknown, a future field read can extend a verified chain only after its value returns. Measure how much farther a second trip can start under a fixed storage budget. Have a small shared scorer choose the lookahead and the stopping point. Reconsider attention if several plausible continuations survive for the same query. Keep the original B path and its independent gate as the control.

[Methods, cost and reproduction](methods.md) · [Inputs](inputs.csv) · [Gate and rank choices](selected.csv) · [C++ inference](../../../analysis/successor.hh) · [gem5 integration](../../../sim/np_ext/brain_path.hh)
