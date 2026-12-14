# M11 · Where can we get an address early enough to help?

**I would keep A at consumer commit and B at producer return and conventional fill.** These three routes retain 5,964,811 of the 5,971,747 gaps that all six routes can name in time under ideal selection. A smaller four-output version reaches 31.96% of Fast gaps under resource limits, compared with 32.43% for all routes. The expensive question for A is which line to predict. For B it depends on whether we see one returning value or an entire line of possible values.

[Seven figures in PDF](M11-Three-Triggers.pdf) · [Evidence from M0–M10](evidence.md) · [Protocol, code and reproduction](methods.md) · [99 profiles](options.csv) · [Summary](summary.csv) · [Per window](windows.csv) · [Matched gains and losses](paired.csv) · [State estimate](hardware.csv)

**Scope.** Sacramento replayed the 16 recorded gem5 Fast B2 windows with 92,796,399 committed loads. Fast is L1D Stride and L2 SPP under the shared cap. We kept all 11,309,996 M10 gaps, including late merges and demand L2 misses. For the 522,160 [split gaps](split.csv), 406,276 required both lines. We counted a demand once only when all missing lines qualified. Stall weight is the time each Fast load waited for its data at the head of the ROB. These results estimate opportunity. No neural requests ran in gem5 and no IPC improvement has been established by M11.

## 1. Which tap can name which demand?

![A and B reach by tap, compared on a common population](reach.png)

A chooses a signed line offset or a line on a recent page. B uses an M9 relation already published at the tap. B can use a scalar, select fields from a conventional response or arm a one-hop plan that waits for a predicted root on a future Fast fill. We never supply a future value at the time the plan is made.

| Trigger | A reachable | B reachable | Either alone | Needs both | Union | Fast stall weight |
|---|---:|---:|---:|---:|---:|---:|
| Earlier commit at the consumer PC | 1,770,305 | 136,772 | 4,276 | 1 | 1,902,802 | 26.95% |
| Linked producer returns a value | 498,263 | 2,328,509 | 108,497 | 30 | 2,718,305 | 36.06% |
| Conventional prefetch fills L2 | 757,989 | 2,243,116 | 2,338 | 1 | 2,998,768 | 16.00% |
| All three, deduplicated | 1,775,495 | 4,522,347 | 326,160 | 65 | **5,971,747** | **59.67%** |

The reference assumes 16 decision cycles, three translation cycles and 128 service cycles, plus lookup, address work and handoff. Each row grants ideal choices before limiting outputs. The [six-way intersections](patterns.csv) give **1,449,335 A-only** loads, **4,196,187 B-only**, 326,160 where either path suffices and 65 split loads that require one line from each. Another 5,338,249 have no timely solution under this contract. Removing commit, return or fill loses 651,991, 1,978,195 or 2,045,025 loads respectively, including loads needing multiple taps.

**The test changes both time and available information.** A physical fill has no trusted virtual anchor. P requires a published edge. C can use local history with no active edge. Restricting every tap to a matching relation and A to the same four recent page positions lowers the union from 52.80% to 44.64%. C, P and F then reach 7.60%, 24.02% and 21.54%. Early data and the local address stream each contribute.

## 2. Where does the opportunity come from?

![Different algorithms favor different paths and respond differently to limits](workloads.png)

PageRank contributes 7,757,014 Fast gaps and 3,752,514 B-only opportunities. Excluding it leaves 1,008,024 A-only and 443,673 B-only opportunities. BFS favors A. BC benefits most from producer return. For CC, M10 found strong early-warning evidence in producer history, yet M11 finds 404,624 A-only demands and just 17,577 B-only. **A producer can tell us when to look without supplying the best way to build the address.**

The M9 D32 run left 4,243,476 residuals in the original NoPF cohort. Of those, 4,101,728 also have a Fast gap here. Ideal choices reach 2,036,469 of that intersection (49.65%). The four-output packing reaches 1,242,829 (30.30%), carrying 46.54% of its Fast stall weight. This is a same-load comparison. The clocks and cache states belong to Fast. Only a future closed-loop run can establish incremental value over the actual D32 engine.

M10 also raised the question of a first gap. Among all 3,269,505 gaps immediately following a healthy load at the same PC, ideal choices reach 1,795,565 (54.92%) and the packing reaches 1,382,273 (42.28%). Here every load is eligible. M10's sampled first-gap forecast used a different denominator.

## 3. How much time is left?

![Sensitivity to decision, service and translation delay](latency.png)

With a legal name at any positive lead, 10,197,177 gaps qualify. Charging the reference delays removes 4,225,430 of them. Another 1,112,819 lack a permissible name and trigger even before these costs. That group includes inadequate history, missing edges, intervening demand uses and the finite horizon. It is not evidence that those addresses are inherently unpredictable.

Moving from 16 to 64 decision cycles costs 450,184 reachable demands. Changing translation from three to 33 cycles costs 263,267. Reducing the entire lookahead from 1,024 to 512 cycles drops reach from 52.80% to 34.94%. Widening recent history from four to 32 positions buys just 50,013 loads. Removing the delayed root option loses 2,672. That last result applies to passive waits on Fast responses. M9 separately measured the benefit and traffic of actively fetching a root.

## 4. What does a simple predictor actually choose?

![Rule-based address generation, raw proposal counts and gap matches](rules.png)

The [fixed rules](fixed_actions.csv) generate addresses before checking future targets. A steps a stable stream to the next distinct line. It recovers only 6,211 gaps across all taps, despite the much larger direct address vocabulary. This control often repeats the conventional opportunity. A learned direct output would need to discover useful offsets that this rule misses.

B follows up to four distinct projections in detector slot and field order. At producer return it reaches 2,325,110 gaps while proposing 28,460,426 lines. The arithmetic already works on this trace. We need to identify the small subset worth sending. On fills it reaches 623,783 against an ideal 2,243,116. Field choice and output width both matter. The combined rules reach 25.98% before limiting traffic. This is an unconstrained candidate test. The fixed choices have no knowledge of future labels, though the trace omits squashed loads.

## 5. What survives a shared budget?

![Effect of outputs and activation credits](budget.png)

We reserved the 8,555,361 observed Fast handoffs in their original epochs. We then let a greedy scheduler see future useful lines and deadlines, with a four-cycle initiation interval, four outputs, 32 pending entries and one token per ten committed loads. It spends tokens only on successful launches. This favorable assumption isolates competition for resources. The result is an achievable packing for this abstract schedule, with no claim of optimality or online decision accuracy.

| Scope | A alone | B alone | Same demands in both independent runs | Joint A + B schedule |
|---|---:|---:|---:|---:|
| Commit | 1,727,972 | 68,752 | 2,269 | 1,792,601 |
| Return | 494,634 | 1,332,589 | 91,412 | 1,728,637 |
| Fill | 752,273 | 935,393 | 1,393 | 1,685,630 |
| All | 1,737,131 | 2,258,481 | 233,508 | **3,667,898** |

The combined schedule covers 32.43% of gaps and 52.30% of stall weight. It spends 2,716,953 launches (2.93% of commits) and 3,773,042 [extra handoffs](resources.csv). Periodically considering every tenth event at each tap under the same limits reaches just 11.35%. The 10% figure is an allowance. A real indicator must also pay for false alarms.

Removing Fast reservations while retaining the cap adds just 4,786 net gaps in this packing. Halving the allowed activation rate to 5% costs 484,260. Increasing the initiation interval from four to 16 cycles costs 214,658. Actual traffic, queue and MSHR pressure may dominate once wrong guesses enter the memory hierarchy.

## 6. How small can we start?

![Compact route comparison and packed state](compact.png)

| Design | Gaps reached | Stall weight | Additional handoffs | Estimated state |
|---|---:|---:|---:|---:|
| All six paths, K = 4 | 32.43% | 52.30% | 3,773,042 | 6,999 B |
| Compact, K = 4 | 31.96% | 52.11% | 3,717,846 | 4,986 B |
| Compact, K = 8 | 36.18% | 53.26% | 4,220,379 | 5,054 B |

Compact retains A offsets at commit, B scalar transforms at return and B fields at fill. It drops the page directory, stored producer values and delayed plans, with eight pending entries. The [state estimate](hardware.csv) includes the detector, buffering and control, before neural weights, neural activations, physical ports or SRAM rounding. Single-tap observations motivated the comparison after we saw these windows. There are no algorithm or PC-specific choices in the implementation.

Compact K = 4 reaches 39.78% in earlier windows and 27.21% in later ones. Full K = 4 reaches 40.19% and 27.72%. The smaller design tracks the larger one across phases. The change in absolute coverage makes unseen inputs important. No transfer claim follows from these related windows.

![Service-time sensitivity and matched gains and losses](tradeoffs.png)

Increasing compact K from four to eight adds 572,864 demands and loses 95,628, a net gain of 477,236. PageRank supplies 456,431 of that net change. Extra handoffs grow by 13.52% while the stall share rises 1.15 percentage points. The queue holds eight outputs, so a nominal K of 16 adds nothing in that compact configuration.

**The trigger ranking changes with service time.** At 128 cycles, producer return leads on stall weight. Substituting each observed demand service gives commit 22.82%, return 16.77% and fill 13.22%. A demand's service is only a sensitivity check for a speculative request. It cannot be an input at prediction time.

## Decision for discussion

I would keep K = 4 as the smaller reference and compare selective widening on fills. The three questions for a future indicator are which direct offsets are worth predicting, which already-computable producer transforms are worth issuing, and which fields in a returned line should share the available slots. The choice should depend on predicted time and value, with the option to do nothing. M12 remains open for discussion.
