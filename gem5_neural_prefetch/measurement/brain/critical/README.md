# Does earlier load data let the core retire sooner?

The test compares **one neural policy, `root_broad`, with Fast (Stride + SPP)** on eight graph windows. A load can miss its prefetch deadline and still receive data earlier. If that earlier return matters to the core, withholding the result should delay dependent instructions, retirement, or both. The main outcome is the change in CPU cycles for the same retired instructions.

[Independent replication on Tacoma](replica/README.md) · [Intervention and commands](methods.md) · [Neural root calibration](../dual/methods.md) · [Previous ROB observations](../groups/README.md)

**[Five-fit delay results on Tacoma](replica/README.md#does-earlier-data-still-help-without-timely-coverage)** · [Figures](replica/Load-Readiness.pdf)

Delaying earlier ML results on loads without timely coverage increased execution time in all 40 window and fit pairs. The eight-window cost averaged 61.32 million cycles. With the same total delay applied to matched groups in the first fit, loads that blocked retirement under Fast cost 3.41 million cycles more than loads that did not. The replication uses fresh timing references on Tacoma. The measurements below use the original Sacramento runs.

## Where did the cycles go?

Across the eight graph windows, Fast spent 459.58 million CPU cycles and the full neural system averaged 313.51 million. With the same measured work in each pair, execution fell by **146.06 million cycles**. Cycles with no retirement while a load at the head of the ROB awaited data fell by **147.70 million**. The totals differ because the rest of the execution changed too.

![Observed differences in elapsed and pending cycles](accounting.png)

[Cycle breakdown](accounting.csv) · [Per fit](accounting_by_seed.csv) · [Recalculate](../../../analysis/retirement_accounting.py)

## Which loads account for the change in ROB stalls?

![Newly timely loads account for most of the reduction in pending cycles. PageRank Urand also adds stalls on loads that both systems missed or served late.](cohorts.png)

The first three groups below comprise all original NoPF L2 demand misses that Fast missed or served late. The last two groups complete the accounting for all 49,991,121 retired loads in the eight windows. Positive values mean fewer cycles waiting at the ROB head with ML. We sum each fit across windows before averaging.

| Same dynamic loads | Mean loads per fit | Fast minus ML pending cycles, millions |
|---|---:|---:|
| Fast late or miss, ML timely | 3,766,840 | +140.45 |
| Both late or miss | 2,876,100 | −9.72 |
| Fast late or miss, ML other | 132,773 | +11.97 |
| Fast timely, ML lost that outcome on an original miss | 70,123 | −2.27 |
| Outside these groups | 43,145,284 | +7.27 |
| All loads | 49,991,121 | **+147.70** |

**Timing changed most on the loads that became timely.** They account for 95.1% of the net reduction in pending cycles. This is a decomposition of observed stalls. It does not assign 95.1% of the IPC gain to individual prefetches. The newly timely count here includes only Fast gaps. The [broader gain count](../admission/README.md) also includes original misses that Fast classified as other.

**The distinction between a miss and an unmarked hit matters.** The [observer](../../../sim/np_ext/brain_outcomes.hh) assigns *other* when it records no marked first use, late merge or L2 miss. Combining this group with the strict late-or-miss group gives a 2.25 million cycle reduction. Restricting the comparison to both systems recording a late use or miss gives a 9.72 million cycle increase. PageRank Urand alone adds 17.63 million cycles in that strict group. In the same window, newly timely loads save 46.78 million pending cycles.

[Five-fit means](cohorts.csv) · [All fits](cohorts_by_seed.csv) · [Reproduce the split](../../../analysis/retirement_cohorts.py)

## Why test loads that neither system covered in time?

A prefetch can arrive after the demand issues and still bring the data back sooner. Whether those cycles matter depends on the older instructions in the ROB and on the next instructions that need the value. We match original L2 misses by dynamic load ordinal, PC and address. We keep loads that Fast missed or served late and that ML also failed to cover in time.

For each load, measure service from issue to data return in both unperturbed executions. The experiment holds back the earlier value after the response arrives. It records consumer wakeup, the time spent at the ROB head, the effect on other instructions and any change in the prefetch stream. A change in one load's readiness can alter subsequent overlap or request order. The original wait alone cannot establish how many execution cycles the load cost.

### Five fits reproduce the original executions

The [first 16 observations](observe.csv) and [remaining 32](repeat.csv) repeated Fast once and all five neural fits on each of eight windows with the delay instrument enabled and no delays requested. For each execution the checksums matched the archived load waits, ROB records, prefetch outcomes, demand accesses and fills. [First checks](observe_audit.csv) · [Remaining checks](repeat_audit.csv)

| Original Fast gaps with no timely ML outcome | Mean load count per fit | Fast minus ML pending cycles, millions | Planned delay, millions of cycles |
|---|---:|---:|---:|
| Shorter service under ML | 2,071,657 | +48.31 | 421.28 on ML |
| Shorter service under Fast | 775,919 | −45.69 | 88.14 on Fast |
| Equal service | 161,297 | −0.37 | 0 |
| All | 3,008,874 | +2.25 | Separate interventions |

The net stall count hides two large opposing effects. On the loads that completed service sooner under ML, the total service advantage was 421.28 million cycles. Much of that time can overlap another miss or work in the core. Some of those loads never reached the ROB head while waiting. We test the effect by delaying each earlier result by its own measured service advantage. [First fit plans](observe_plans.csv) · [Four additional fits](repeat_plans.csv)

### Matched loads for the first fit

For fit 811 there were 3,008,992 original Fast gaps without a timely ML outcome, including the *other* category above. ML service was shorter on 2,070,069 loads, longer on 776,878, and unchanged on 162,045. A load can reach the ROB head at different times even with the same service.

The [delay plans](observe_plans.csv) match 458,462 loads that blocked retirement under Fast with the same number that did not. Each group receives 108,116,490 planned delay cycles in one test and 458,462 in the one-cycle test. Planned delays can overlap. Only measured execution time shows how much delay reaches the CPU.

## What changes in gem5?

![The experiment delays the notification after data returns, then measures dependent issue, ROB stalls and elapsed CPU cycles](intervention.png)

The neural system keeps Stride and SPP active. Two neural gates control spatial A and relation B. The broader root cutoff lets B start more producer reads. Scaled relations use a lead of 32 producer strides. Each rerun retains the original predictor and memory hierarchy. Only the measurement harness sees the delay plan.

| Comparison | Training fits | Question |
|---|---:|---|
| Delay ML where ML received data sooner | 5 | How much longer does the same instruction window take? |
| Delay Fast where Fast received data sooner | 5 | How sensitive is Fast to its own earlier returns? |
| Delay matched groups under ML | 1, seed 811 | Does a previous stall under Fast predict greater sensitivity to the same planned delay? |
| Repeat the matched comparison at one cycle per load | 1, seed 811 | Does the difference persist at a small delay? |

Compare each rerun with its own undelayed execution. Check the delay actually delivered before interpreting differences between groups. These interventions measure sensitivity to result availability. They cannot assign a share of the original IPC gain to an individual prefetch.

## Does a prior stall predict sensitivity to a delay?

![Effects of matched delays under the neural policy](matched.png)

In the [48 reruns for fit 811](pair.csv), the [delivery checks](pair_audit.csv) confirmed every requested delay on the intended retired loads. The two matched groups have equal counts, equal total dose and the same distribution across window, PC and service bins. Exposed loads had stalled retirement in Fast. Hidden loads had not.

| Delay per target | Extra CPU cycles for exposed loads | Extra CPU cycles for hidden loads | Difference | Windows with larger exposed cost |
|---|---:|---:|---:|---:|
| Matched service difference | +19,006,762 | +15,535,358 | +3,471,404 | 7 of 8 |
| One cycle | +940,020 | −681,180 | +1,621,200 | 4 of 8 |

The larger matched delays were costlier on previously exposed loads. The two PageRank windows account for 3.08 million of the 3.47 million cycle difference. We matched measured service and service advantage in logarithmic bins. Execution order, other outstanding misses and the identities of dependent instructions can still differ.

**One extra cycle can change later scheduling.** For the exposed group, holding each result for one cycle increased zero-retirement cycles on the targets by 304,553 and elsewhere by 660,000. The same execution issued 75,197 fewer supplemental packets. The total change can exceed the injected delay because later requests, traffic and overlap change. The one-cycle experiment split evenly across windows. This limits how reliably a prior stall can identify the next critical load.

![Target stalls, other stalls and changes in supplemental packet count](feedback.png)

[Per-window execution changes](pair_changes.csv) · [Matched differences](paired_by_seed.csv) · [Dependency and delay definitions](methods.md#follow-the-effect)
