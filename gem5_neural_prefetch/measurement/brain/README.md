# Where can a neural prefetcher help?

**[Selected Indicator, A and B](admission/README.md)** · [Online datapath](schedule/path.pdf) · [Graph measurements](groups/fixed_system.csv)

On the eight later graph windows, the full system gained **44.75% IPC over Stride + SPP** and **7.47% over D32**. It used 22.63% more DRAM traffic per instruction than D32. Against rules using the same paths and modeled compute delays it gave up 0.32% IPC and reduced traffic by 3.54%. The transfer and delayed-load tests use this same neural policy.


**[B scheduling and pressure](schedule/README.md)** · [Whole-window Fast and Slow experiments](transfer/README.md) · [All results](producer/comparison_dual.csv)

**[Neural decisions, producer heads and list width](producer/README.md)** · [Load readiness and retirement](critical/README.md)

**[Observed address overlap and measured ROB stalls](groups/README.md)** · [Figures](groups/Fast-Slow-and-Retirement.pdf) · [Methods](groups/methods.md)

**[Paired consumer forecasting and a smaller local Indicator](dual/README.md)** · [Figures](dual/Consumer-Forecasts.pdf) · [Methods](dual/methods.md) · [Discussion](dual/discussion.md)

**[Earlier results on routing, local attention and load wait](routing/README.md)** · [Figures](routing/Routing-and-Wait.pdf) · [Methods and commands](routing/methods.md) · [Discussion](routing/discussion.md)

**[Follow-up with multiple consumers and cache placement](lists/README.md)** · [Updated figures](lists/Address-Lists.pdf) · [Reproduction](lists/methods.md)

## Original joint design

The joint prefetcher raised IPC **23.43% ± 0.14 percentage points** over Stride plus SPP. It finished ahead of the stronger D32 engine on both BFS and both connected-components windows. Across all eight windows, **D32 was faster and used less DRAM traffic**. The neural design had 8.36% lower IPC and 10.33% more traffic than D32.

[English briefing](Neural-Prefetching.pdf) · [Architecture on one page](architecture.pdf) · [Inputs, labels and execution](design.md) · [How to reproduce](methods.md) · [Hardware budget](storage.md)

![IPC and DRAM changes by workload](performance.png)

## The main experiment

Each gem5 simulation restores a later checkpoint, runs 5M warm-up instructions and measures the next 20M. These are live cache accesses with delayed data return, shared computation and issue limits. Every arm runs Stride and SPP, called **Fast** below. D32 is a conventional relation table running alongside Fast. Fast, stepped D32 and full D32 are deterministic. Learned configurations use five training seeds. The reported spread is the standard deviation of the five per-seed geometric changes. It describes sensitivity to training sample selection, data order and initialization on the same workload set.

| Supplement to Fast | IPC | IPC change vs. Fast | DRAM bytes per kinst vs. Fast | IPC change vs. D32 |
|---|---:|---:|---:|---:|
| None | 0.3813 | reference | reference | −25.75% |
| D32, one link | 0.4955 | +29.96% | +3.72% | −3.51% |
| D32, full | 0.5136 | +34.69% | +3.62% | reference |
| Neural Indicator + spatial CNN + typed attention | 0.4707 | +23.43% | +14.32% | −8.36% |
| Neural Indicator + B, A disabled | 0.4918 | +28.98% | +11.48% | −4.24% |
| Replace B attention with geometric selection | 0.4732 | +24.11% | +13.51% | −7.86% |
| Refit excluding each test algorithm | 0.4129 | +8.27% | +14.85% | −19.61% |

The fastest neural configuration in these long runs was **Indicator + B**, evaluated as a follow-up after observing the shorter runs. It beat D32 on five of eight windows but trailed it by 4.24% overall and used 7.58% more DRAM traffic. The joint design remains the preselected primary result.

The joint model gained **22.99% without PageRank** at a 20.19% traffic increase relative to Fast. Remove BFS and CC instead and it gained 16.92% over Fast, but fell 27.12% behind D32. The worst case was betweenness centrality (BC). D32 more than doubled Fast IPC there while the neural path improved it by only 0.37%.

| Later workload | Joint IPC | vs. Fast | vs. D32 | DRAM vs. Fast |
|---|---:|---:|---:|---:|
| BFS Kron | 0.850 | +11.14% | +10.54% | +45.47% |
| BFS Urand | 0.320 | +13.04% | +12.18% | +28.94% |
| CC Kron | 0.504 | +57.41% | +18.68% | +30.49% |
| CC Urand | 0.851 | +45.81% | +19.83% | +24.73% |
| PageRank Kron | 0.449 | +20.59% | −15.12% | −1.18% |
| PageRank Urand | 0.297 | +29.05% | −8.51% | −2.09% |
| BC Kron | 0.219 | +0.37% | −50.96% | +0.44% |
| SSSP Kron | 0.706 | +19.63% | −25.93% | −1.63% |

[Per-window means](windows.csv) · [Aggregates](summary.csv) · [Training seeds](seeds.csv) · [Long runs](full.csv) · [Deterministic controls](control.csv) · [Reproduction checks](checks.csv)

## What each network learned

**Indicator.** The selected [12 → 8 → 6 integer MLP](c/README.md) predicts separate A, B and joint scores, plus three timing logits. Root distance was the most important individual input in the controlled early refits. Masking it cut B average precision from 0.126 to 0.051. A linked opportunity needs a supported, published relation. Model discovery continues on ordinary committed loads. Only a permitted trigger can launch a root.

**A.** A [five-tap spatial convolution](a/README.md) scores eight forward distance bins. On the earlier replay, allowing up to four lines recovered 63,846 net timely loads, versus 57,128 from the strongest four-line count rule. It fell one window short of the earlier six-of-eight acceptance test. The full simulator tells a different part of the story. Of 3.13M completed CNN evaluations, 2.87M returned no lines. Of the 338,625 local issues that remained after all checks, about 81% were in BFS Urand. A may justify its cost on a subset of streams. Always querying it is hard to justify.

**B.** [Cross-attention](b/README.md) ranks candidate producers and legal arithmetic transforms against a learned null key. The predicted plan reads a future producer address. Only the real returned value determines the child. The early search chose eight recent candidates, a four-dimensional projection, two confirming pairs and separate leads of 8, 32 and 2 occurrences for direct, scaled and bitmap links. The published table holds one relation per producer. A producer feeding multiple consumers exposes a failure mode that a better attention score alone cannot fix.

![Neural actions and issue counts](activity.png)

Across the eight windows the gate completed about 45.62M decisions. Of those decisions, 28.40% permitted work on an address path, averaged across seeds. The other decisions retained Fast alone. About 4.38M additional triggers lost an input or compute queue slot. No quota enforces an activation split.

**Both paths were never authorized together in the main runs.** Only a small number of training examples offered independently useful targets on the same trigger. The learned joint head and the requirement that both individual scores pass gave no evidence of a useful joint action. A and B nonetheless served different opportunities in the same simulation.

## How often did a new request arrive in time?

The instrumented Fast run matched the archived outcomes of all **49,991,121 committed loads**. To compare coverage, hold fixed the 7,895,041 loads with an original L2 miss when prefetching was disabled. An ordinary hit is insufficient evidence of a timely prefetch. The scorer requires a marked first use and resolves split-line conflicts by giving priority to late merges and repeated misses.

| Paired transition from Fast | Five-seed mean across eight windows |
|---|---:|
| Newly timely | 1,872,592 |
| Lost timely use | 64,167 |
| Net change | **+1,808,425 ± 11,855** |
| Change in timely share | +22.91 percentage points |
| Still late under the joint design | 1,442,221 |
| Repeat miss under the joint design | 3,517,899 |

The B-only follow-up gained 1,988,073 and lost 65,002 timely first uses, for **+1,923,071 ± 6,817** versus Fast. The geometric-B control gained a net 1,804,037, close to joint, and the held-out fits gained a net 637,007. The B-only arm had 1.63M late merges and 3.22M repeat misses. More timely uses can coexist with more late merges when fewer accesses miss outright.

About 77% of the joint model's net timely gains came from the two PageRank windows. They still accounted for 3.88M of 4.96M remaining late or missed loads. In PageRank Urand alone, about 1.12M still merged too late. On this workload, accurate addresses without enough lead cannot remove the stall.

![Gained and lost timely uses](timely.png)

The joint engine reached **447,158 of D32's 2,628,646 remaining gaps** in time, or 17.01%. D32 reached **2,726,940 of the joint engine's 4,960,120 residuals**, or 54.98%. On CC Urand the joint engine reached 69.77% of D32's residuals. On BC the fraction was only 2.03%. These are matched outcomes from separate executions. Launching both engines would change demand timing and contention.

![Cross-coverage of residual loads](complement.png)

[Outcome definitions](coverage.md) · [Paired totals](timely_summary.csv) · [Per-seed totals](timely_seeds.csv) · [Load transitions](coverage_transitions.csv) · [Fast audit](coverage_audit.csv) · [Leading PCs](coverage_pc.csv) · [D32 comparison](overlap.md) · [Cross-coverage table](overlap_summary.csv)

## Where the remaining misses cluster

In each window the same PC ranked first under every training seed. Together these eight sites account for **4,666,760 of 4,960,120 residual loads**. Of those 4.67M, 2.03M also remained late or missed with D32. A PC identifies where to look, but the same instruction can need different help on a different input.

* **BFS** loads a pointer at `0x4042b4`. Its consumer `0x4042be` accounts for 91% of the remaining gaps on Urand. Only 9% of this consumer's residuals were late merges there, compared with 68% on Kron. A policy that only advances outstanding requests leaves most Urand misses unexplained.
* **CC** still struggles at `0x40415d`, one link downstream of `0x4047cb`. The relation is easy to recognize. Extrapolating the irregular middle load's address by 32 steps rarely works. The [earlier stream](fanout/README.md) into `0x4047cb` is much more regular, which makes the choice of starting point important.
* **PageRank** uses the same scaled expression at `0x40443f` in both inputs. The late share among that instruction's residuals changes from 11.7% on Kron to 57.6% on Urand. The service delay, producer progress and observed late merges can distinguish these situations. The current lead is fixed for the whole transform class.
* **SSSP** concentrates 96% of residuals at `0x4046fa`. Only 4.8% of residuals there were late. D32 was timely for 58.4% of these same accesses. That gap warrants investigating which eligible roots reach the issuer, in addition to the lead time.

The PC ranking and outcome counts come from live runs. The candidate expressions come from the separate Fast trace. The most common expression by Fast residual stall weight at a PC need not describe every dynamic use of that PC. A repeated miss can reflect a missing request, a wrong address, an expired request or eviction.

![Leading load in each window](residuals.png)

[Matched PCs and address expressions](residual_sites.csv) · [D32 outcome pairs by load](overlap_pc.csv)

## Why BC fails

One producer, `0x4043e1`, feeds two loads. The consumer `0x4043ca` needs `0x82ac70 + 8 × value`. Its relation accounts for 86.26% of Fast's residual stall weight in that window. The other consumer `0x4043e9` uses `0x17e9050 + 4 × value`.

On the independent Fast trace, attention chose the first relation **182,882 times**. Every completed update lowered the competing record's support, and one update remained pending at the end of the window. The first relation never reached the published table. A shadow replay that stores a second record recovers eligibility, but estimated timely matches depend heavily on how long a prefetched line is allowed to survive. A pending job has a deadline. An already resident line can still be reused later.

We kept lookup and scoring latency and allowed every valid B relation that reached a completed decision. Over five full paired runs, root plans rose from 105,332 to 1,395,618. IPC went from **0.2190 to 0.2301**, a 5.07% ± 0.20 point gain with 0.28% less DRAM traffic. It was still 48.48% behind D32.

The two loads explain why. The net timely gain over Fast for `0x4043e9` rose from 13,279 to 197,369. For the higher-stall `0x4043ca`, it rose from 50 to 103. Opening B mostly helped the consumer that already had a record. These live outcomes are consistent with the conflict in the Fast replay. They do not measure a two-record implementation.

[Relation conflict analysis](fanout/README.md) · [PC-level follow-up](bc_sites.csv) · [Paired long runs](bc_pairs.csv)

## What changes over the full interval?

**Cost of A.** Disabling the local path raised IPC **4.50% ± 0.12 percentage points** and lowered DRAM traffic by 2.49% relative to the joint network. The result replicated the short-window direction. The B-only arm kept the jointly trained Indicator and skipped the query whenever B lacked an eligible relation. It completed 2.81M fresh gate evaluations instead of 12.94M. Indicator work fell from 1.86B to 405M MACs. Total MACs fell from 2.29B to 754M.

* **SSSP Kron** got 37.09% faster. The joint system issued only 78 local lines despite 480,943 A permissions. With A disabled, combined lookup and Indicator queue drops fell from 2.04M to 8,823. Eligible B links barely changed at 1.02M, but issued child lines rose from 311,613 to 600,043. The penalty was largely upstream of local memory traffic. Excluding SSSP leaves a 0.52% ± 0.09 point B-only advantage.
* **BFS Urand** lost 2.33% IPC when A was removed. This window had 274,454 local issues in the joint arm. It is a reason to preserve A as a selective option. The experiment measures the net effect of an entire path. It cannot separate the value of a local address from the lookup and scheduling costs of requesting it.

![Joint and B-only counters for the two extreme outcomes](local_path.png)

**Cost of attention.** At the same eight windows, replacing attention with the smallest absolute base among legal relations raised IPC **0.55% ± 0.13 points** and reduced traffic 0.70% relative to the locked network. All five paired IPC changes were positive. The effect was concentrated in BFS Kron, which gained 5.43%. Excluding that window, the rule trailed by 0.13% ± 0.11 points. The rule avoids projection cost and always accepts a legal candidate when one exists. The result cannot isolate the value of the learned ranking from these other changes. The short comparison below charges the rule for the missing arithmetic as well.

[Leave one window out of the performance average](sensitivity.csv) · [Paired changes per seed](seeds.csv)

![Paired long controls](paired.png)

## Which components earn their cost?

These paired ablations restore the same later checkpoints but use 250k warm-up and 1M measured instructions. The joint baseline gains 11.70% over Fast here. Compare changes **within this shorter interval**. It exercises different phases from the full runs.

| Change from the joint model | IPC vs. joint | DRAM vs. joint |
|---|---:|---:|
| A only | −8.38% | −1.98% |
| B only | +4.43% | −2.47% |
| Four-line count rule for A | −0.07% | +0.48% |
| Geometric B with matched rank cost | +0.04% | −0.02% |
| Neural Indicator with count A and geometric B | −0.02% | +1.22% |
| Direct-pointer B only, A retained | −4.63% | −1.38% |
| Use fresh gate decisions every time | −6.79% | −1.98% |
| Pass every valid B after a completed gate lookup | +7.88% | +5.59% |
| Admit all available paths and still charge the gate | +8.92% | +5.50% |
| Admit all available paths and skip gate compute | +12.73% | +7.88% |

The neural Indicator with both simple generators came within 0.018 percentage points of joint IPC, with a 0.256-point paired standard deviation. The B-only configuration improves both IPC and traffic on these short runs. It keeps the joint Indicator weights and only queries the gate if a supported B edge exists. This saves shared compute as well as removing local traffic. Opening B after the gate increases IPC at a traffic cost. Skipping gate computation buys still more speed. These comparisons show two distinct costs, missed opportunities and time on the shared MAC array.

![Paired ablations](ablations.png)

[Matched short runs](short.csv) · [Exact changes for each arm](methods.md)

## Transfer to held-out programs

The held-out fits delivered **+8.27% ± 1.76 percentage points over Fast**, compared with +23.43% for the pooled model. DRAM intensity increased 14.85% over Fast. The shift reduced IPC by 12.28% relative to the joint model. It was largest on CC, where the drop was 29.53% on Kron and 29.63% on Urand. On the two BFS inputs the differences stayed within half a percentage point. Without PageRank the transferred model still gained only 7.85% relative to Fast.

The [fixed-trace B study](b/README.md) traced a large loss to producer lead selection. In short live runs, the held-out fit gained 6.55% over Fast. Restoring pooled leads raised that to 8.20%, still below the joint model at 11.70%. Access timing, relation selection and admission interact in a live machine. Restoring the pooled leads uses information from the omitted program, so this comparison helps explain a failure but cannot certify generalization.

The five algorithms are BFS, connected components, PageRank, betweenness centrality and single-source shortest paths. When holding out an algorithm we exclude both graph inputs where both are present. Model shapes and the system schedule remain shared. B recalibrates leads by removing the held algorithm’s rows from the shared first-seed screen. That screen used pooled weights. This tests transfer of weights and fitted parameters under a common design. It does not test unseen graph families or a fully nested architecture search.

## How the parameters were selected

![Selection among six trained configurations](selection.png)

The first system screen included 16 joint configurations plus Fast on eight early checkpoints. It mostly captured initialization. Extending it to 5M warm-up plus 5M measured instructions exposed B in CC and SSSP but left BC and PageRank without a usable edge. The final selection therefore used **5M warm-up plus 20M measured instructions** on all eight early checkpoints. These end before the first later checkpoint at 30M instructions. The winning policy retains a gate answer for up to 1,024 cycles with a matching key, uses up to two links, lets A generate up to four lines, and spaces learned launches four cycles apart.

Fixed 1,024 won by only 0.25% IPC over adaptive 1,024. The fixed version therefore charges all six output scores but ignores the predicted timing class when determining reuse. The experiment supports reuse more strongly than any particular rule for expiration. Selection used the initial training seed and all early windows. The five later seeds measure sensitivity after that choice.

[Protocol and changes](protocol.md) · [All screens](selection.csv) · [Early ranking and settings](finalists.csv) · [Measured early runs](tune.csv) · [Per-run fingerprints](runs.csv)

## Pressure and physical cost

| Measurement | Fast | Full D32 | Joint |
|---|---:|---:|---:|
| Mean occupied L2 MSHRs at demand | 6.34 | 10.94 | 8.24 |
| Controller read queue, mean across workloads | 4.94 | 7.66 | 6.31 |
| Additional translation misses | 0 | 11.09M | 5.39M |
| Mean supplemental issue queue at demand | 0 | 1.91 | 0.12 |
| Incremental logical storage | reference | 9,292 B | 31,219 B |

The 32-lane shared compute array uses 18.83% of nominal MAC capacity over the measured interval. The Indicator accounts for 81.2% of its operations. About 71.6% of completed decisions are reused. Reuse lowers average decision latency to 6.57 cycles including lookup and contention. Average utilization hides bursts that overflow the eight-entry queues.

The B-only follow-up bypassed A without changing the provisioned hardware. It used 6.34% of the array and averaged 4.48 cycles per completed decision. Eliminating the physical local path would require a new accounting for the shared queues and feedback.

The three weight fields take **301 B** altogether, including biases and some operating fields. Most of the storage goes to history, pending work and tags. The packed design uses **30.49 KiB**, about 3.36 times the [D32 estimate](../traversal/hardware.md). Wider fields raise it to 35.65 KiB. Issuer queues also have different capacities. These are modeled fields and pipeline costs. The study provides no RTL area, power measurement or timing closure.

![Pressure and translation costs](pressure.png)

![Storage by block and arithmetic by network](hardware.png)

[Field-level hardware accounting](storage.md) · [All components in bits](storage.csv)

## What I would test next

Use gated B as the starting point for the next experiment. Keep A available when a load shows local distance evidence. Test this against always requesting a decision and against B alone. A useful gate should learn the extra benefit of each action. A useful positive label needs an address that the actual generator can produce, enough time to deliver it, and a measurable benefit after competition for bandwidth. The current opportunity labels can reward a correct warning even if the generator ultimately abstains.

Evaluate retaining two independently supported consumers for one producer at the same issue budget in a separate experiment. Keep learning from demand accesses even when the local generator is idle. A multi-line count rule and geometric B should remain the controls. Any deeper network has to beat those controls at matched traffic.
