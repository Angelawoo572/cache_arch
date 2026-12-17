# Load readiness on a second gem5 build

[Six figures](Load-Readiness.pdf) · [Delay results](#does-earlier-data-still-help-without-timely-coverage) · [Original measurements on Sacramento](../README.md) · [How to reproduce the study](../methods.md#repeating-the-experiment-on-tacoma) · [Active neural design](../../admission/README.md)

## Does the performance gain repeat?

**Yes, on all eight graph windows.** On Tacoma the full neural policy gained 44.70% IPC over Fast (Stride + SPP). Across the five fits, window gains ranged from 9.52% in BFS Kron to 85.01% in BC Kron. All five training fits beat Fast in every window. These are the same inputs used in the original study. [Separate kernels](../../transfer/README.md) test generalization.

| Host | Neural wins | IPC gain | SD across fits, percentage points | Fewer CPU cycles, millions | Fewer cycles waiting for an issued load at the ROB head, millions |
|---|---:|---:|---:|---:|---:|
| Sacramento | 40/40 | +44.75% | 0.25 | 146.06 | 147.70 |
| Tacoma | 40/40 | +44.70% | 0.37 | 146.00 | 147.64 |

Each window retires 20 million instructions after 5 million instructions of warmup. IPC gains use the geometric mean of within-host ratios. For cycle differences we sum the eight windows for each fit, then average the five sums. The standard deviation measures sensitivity to training initialization on this fixed suite.

On Tacoma, Fast took 459.64 million CPU cycles and ML averaged 313.64 million. The ROB spent 147.64 million fewer cycles retiring nothing while an issued head load awaited data. Other parts of execution took a net 1.64 million more cycles. This is why a reduction in one kind of stall can exceed the change in total runtime.

![CPU cycles and zero-retirement cycles spent waiting for a load in each window](accounting.png)

[Both hosts by window](hosts.csv) · [Cycle accounting](accounting.csv) · [Each fit](accounting_by_seed.csv) · [Calculation](../../../../analysis/retirement_accounting.py)

## What was held constant?

The weights, gates, timing parameters, measured instructions and ordered load addresses match the original study. The [input audit](inputs.csv) covers 49,991,121 retired loads. Three NoPF L2 miss masks changed. No Tacoma execution reproduced all the original timing records, and individual cycle counts differed by up to 2.48%. The analysis uses a new local NoPF reference, Fast baseline and neural observation for each comparison. Each host has its own timing records and delay plans.

[First 16 observations](observe.csv) · [First checks](observe_audit.csv) · [Other 32 observations](repeat.csv) · [Remaining checks](repeat_audit.csv)

## Which loads can still benefit from earlier data?

Of the 147.64 million fewer pending cycles, 140.46 million came from loads that became timely under ML. On the strict subset where both systems recorded a late use or a miss, ML incurred **9.92 million more** pending cycles. The 132,708 unmarked outcomes under ML saved 11.97 million. Combining those last two groups gives the 2.06 million reduction below. The choice of group changes the sign.

[Outcome groups](cohorts.csv) · [All five fits](cohorts_by_seed.csv) · [Group definitions](../methods.md#reconcile-stalls-with-load-outcomes)

Consider original NoPF misses that Fast missed or served late and ML did not mark timely. The observer allows an unmarked outcome in ML, including an ordinary hit. All loads in this group had valid issue, response and writeback timestamps on both sides.

| Earlier data return measured from issue | Mean loads per fit | Mean sum of service differences, millions of cycles | Fast minus ML pending cycles, millions |
|---|---:|---:|---:|
| ML | 2,067,857 | 420.29 | +48.24 |
| Fast | 777,553 | 88.43 | −45.81 |
| Equal service | 161,623 | 0 | −0.37 |
| All | 3,007,032 | | +2.06 |

Counts are rounded independently. Service intervals can overlap. Each intervention withholds a load result **after** the data arrives by the measured service advantage of that load. We compare each rerun to its own undelayed baseline. A later writeback can shift dependent issue, queueing and retirement. It leaves the original cache response and its predictor feedback intact.

[Plans for fit 811](observe_plans.csv) · [Other four fits](repeat_plans.csv) · [Hook and matching procedure](../methods.md#the-intervention-point-in-gem5)

## Does earlier data still help without timely coverage?

**Yes. Delaying those earlier results slowed retirement and increased elapsed CPU time.** We tested this on loads for which Fast recorded a late use or a miss and ML recorded no timely use. In each of 40 neural runs, delaying the results that arrived sooner under ML made the same instruction window take longer. The opposite intervention also slowed Fast in all 40 comparisons. These tests include both explicit misses and unmarked outcomes. They do not isolate a single prefetch packet.

![Changes in elapsed time and stalled retirement in the two delay experiments](sensitivity.png)

| Delayed execution | Targets per fit | Applied cycles, millions | Extra CPU cycles, millions ± SD | Pooled IPC change | Windows slowed |
|---|---:|---:|---:|---:|---:|
| ML where ML received data sooner | 2,067,857 | 420.29 | +61.32 ± 0.27 | −16.35% | 40/40 |
| Fast where Fast received data sooner | 777,553 | 88.43 | +26.41 ± 0.22 | −5.43% | 40/40 |

IPC here compares each delayed execution with its own baseline, pooling cycles over the eight windows for each fit. The doses and target sets differ. The two elapsed changes cannot be subtracted to recover the original IPC advantage. As a scale check, ML took about 14.6 additional CPU cycles for every 100 cycles of injected delay, compared with 29.9 for Fast. Overlap and changes to later instructions affect these ratios.

| Fit | Extra CPU cycles under ML | Extra CPU cycles under Fast |
|---|---:|---:|
| 811 | 60,914,086 | 26,555,033 |
| 1627 | 61,636,550 | 26,034,118 |
| 3203 | 61,292,249 | 26,525,996 |
| 6419 | 61,451,202 | 26,385,344 |
| 12829 | 61,325,834 | 26,562,188 |

[Per window](changes.csv) · [Per window and fit](changes_by_seed.csv) · [All six figures](Load-Readiness.pdf)

## How does the delay reach retirement?

![Dependent load issue, stalls on delayed loads, other stalls and elapsed cycles](dependents.png)

1. **Dependent issue.** In the ML intervention, an average of 182,292 later loads per fit retained the same producer in the measured register dependency chain. Of these, 96.5% issued later relative to the producer’s data return, pooling the five fits. The observer traces the uniquely latest register writer through intervening instructions. Most links involve intermediate instructions. The count excludes children that received their own delay.
2. **Retirement.** Delayed target loads accounted for 104.19 million more cycles with no retirement at the head of the ROB. Other instructions accounted for 41.77 million fewer. Together they added 62.43 million stalled cycles. Changes in cycles with retirement and the remaining cycles offset another 1.11 million, leaving 61.32 million extra CPU cycles.
3. **Feedback.** The ML runs issued 294,551 more supplemental packets per fit after the delay. The target loads spent 77.30 million fewer cumulative cycles between issue and data return, even as their cumulative time to writeback rose by 342.99 million cycles. Later memory requests and overlap changed. Adding all load service times would miss this effect.

In PageRank Urand, delaying the earlier ML results cost 24.09 million CPU cycles, the largest change in any window. Yet the strict group of loads late or missed under both policies waited **17.73 million more** pending cycles in the unperturbed ML execution. The first comparison intervenes on the subset where ML had shorter service and includes unmarked outcomes. The second covers all strict misses in both directions. An earlier result can matter for one dependency even when other loads in the same program wait longer.

## Does a previous stall help identify a critical load?

![Matched delays and one-cycle tests for seed 811](matched.png)

We used the same first fit as the original experiment. Both groups contain 458,617 loads under ML. For each load that had blocked retirement under Fast, the control group supplies a load from the same window, PC and service bins that had not blocked retirement. The two groups receive equal planned delays in separate executions.

| Delay plan | Total dose per group | Extra cycles if previously blocking | Extra cycles if previously hidden | Difference | Windows with larger cost on previously blocking loads |
|---|---:|---:|---:|---:|---:|
| Matched service advantage | 108,242,384 | +18,222,151 | +14,811,069 | +3,411,082 | 7/8 |
| One cycle per target | 458,617 | +348,604 | −419,489 | +768,093 | 5/8 |

The original [Sacramento comparison](../README.md#does-a-prior-stall-predict-sensitivity-to-a-delay) gave a 3.47 million cycle difference in 7/8 windows. On Tacoma, the two PageRank windows contribute 87.2% of the 3.41 million difference. The one-cycle test is less consistent across windows and hosts. A previous stall provides a useful signal at the group level. This test cannot identify every load on the critical path, or the fraction of the 146.00 million saved cycles caused by a particular prefetch.

![Changes elsewhere in the core and in the prefetch stream after a one-cycle delay](feedback.png)

[Matched differences](paired.csv) · [Breakdown by fit](paired_by_seed.csv) · [Dependency tracking](../methods.md#follow-the-effect)

## Verification

The 112 delayed executions comprise 80 directional tests and 32 matched tests. All 16,061,515 planned deliveries to retired loads matched the selected identities and delays, totaling 2,761,021,567 cycles across the reruns. The simulator also recorded 3,868 squashed attempts, of which 1,548 had already released the result. These are counted separately. The intervention changes result visibility after the memory response. It does not hold a cache miss entry until release.

[First 48 reruns](pair.csv) · [Checks](pair_audit.csv) · [Cycle changes](pair_changes.csv)

[Other 64 reruns](confirm.csv) · [Checks](confirm_audit.csv) · [Cycle changes](confirm_changes.csv)
