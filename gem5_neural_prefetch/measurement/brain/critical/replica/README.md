# Load readiness on a second gem5 build

[Original measurements on Sacramento](../README.md) · [How to reproduce the study](../methods.md#repeating-the-experiment-on-tacoma) · [Active neural design](../../admission/README.md)

## Does the performance gain repeat?

**Yes, on all eight graph windows.** On Tacoma the full neural policy gained 44.70% IPC over Fast (Stride + SPP). The smallest gain was 9.52% in BFS Kron and the largest was 85.01% in BC Kron. All five training fits beat Fast in every window. These are the same inputs used in the original study. [Separate kernels](../../transfer/README.md) test generalization.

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
