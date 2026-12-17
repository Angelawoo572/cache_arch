# Does earlier load data let the core retire sooner?

The test compares **one neural policy, `root_broad`, with conventional D32** on eight graph windows. A load can miss its prefetch deadline and still receive data earlier. If that earlier return matters to the core, withholding the result should delay dependent instructions, retirement, or both. The main outcome is the change in CPU cycles for the same retired instructions.

[Intervention and commands](methods.md) · [Neural root calibration](../dual/methods.md) · [Previous ROB observations](../groups/README.md)

## Where did the cycles go?

Across eight windows D32 took 336.45M cycles and the neural policy averaged 313.51M. The drop of **22.94M cycles** is close to the reduction in cycles with no retirement while an issued head load awaited data. The match partly reflects cancellation across windows. In BFS Urand the neural design saved 8.84M cycles and the pending count fell by 8.81M. In BC Kron it cost 4.79M cycles and the pending count rose by 4.96M. PageRank Kron cost 0.40M cycles and its pending count rose by only 0.17M. This is a decomposition of observed execution time. It leaves the effect of any one load unsettled.

![Observed differences in elapsed and pending cycles](accounting.png)

[Cycle breakdown](accounting.csv) · [Per fit](accounting_by_seed.csv) · [Recalculate](../../../analysis/retirement_accounting.py)

## Why test loads that neither system covered in time?

An [earlier wait-trained design](../groups/README.md) used 11.05 million fewer CPU cycles than D32 across the eight windows. Among Fast gaps that neither system covered in time, the retirement-wait estimate fell by 9.07 million cycles. Direct observation of the reorder buffer showed 9.09 million fewer cycles when nothing retired while the head load awaited data.

Those figures describe the earlier design. They motivate this test but cannot tell us how much elapsed time depended on those loads. Another instruction can take over the stall when the load returns earlier.

### Which loads are eligible for a timing intervention?

The first fit (811) reproduces the original eight D32 and eight neural runs. Among NoPF misses where Fast was late or missed, **1,874,001 loads** lacked timely coverage from either D32 or the neural system. Both executions supplied an issue time, a return and a writeback for each. In this set, D32 spent 133.47M cycles with an issued load blocking retirement and the neural design spent 125.25M, a difference of 8.22M. This set includes the other outcome category when neither system was timely. The [plans](observe_plans.csv) report the stricter late-or-miss counts separately.

| Which system had shorter service? | Loads | Sum of service differences | ROB pending under ML | ROB pending under D32 |
|---|---:|---:|---:|---:|
| Neural | 861,315 | 125.98M | 38.21M | 83.99M |
| D32 | 885,306 | 122.78M | 79.15M | 41.54M |
| Equal service | 127,380 | 0 | 7.90M | 7.93M |

The two sums of service differences are close. The ROB effects differ because concurrent loads overlap, each system changes the issue schedule, and a stall can move to another instruction. A shorter service time can coincide with more waiting elsewhere. For example, on BC Kron the neural policy saved 0.62M pending cycles in this subset while losing IPC overall.

The matched test pairs 215,856 loads that previously blocked retirement under Fast with the same number that did not. Their respective Fast pending totals are 16.29M and zero. Each arm requests 33,211,932 delay cycles. The one-cycle sensitivity check requests 215,856 in each arm. These are assigned delays. Elapsed time and actual delivery come from the perturbed executions.

[Unperturbed executions](observe.csv) · [Per-load hashes and counters](observe_audit.csv) · [Target counts and assigned delays](observe_plans.csv)

## What changes in gem5?

![The experiment delays the notification after data returns, then measures dependent issue, ROB stalls and elapsed CPU cycles](intervention.png)

The neural system keeps Stride and SPP active. Two neural gates control spatial A and relation B. The broader root cutoff lets B start more producer reads. Scaled relations use a lead of 32 producer strides. Each rerun retains the original predictor and memory hierarchy. Only the measurement harness sees the delay plan.

| Comparison | Training fits | Question |
|---|---:|---|
| Delay ML where ML received data sooner | 5 | How much longer does the same instruction window take? |
| Delay D32 where D32 received data sooner | 5 | How sensitive is the conventional baseline to its own earlier returns? |
| Delay matched groups under ML | 1, seed 811 | Does a previous stall under Fast predict greater sensitivity to the same planned delay? |
| Repeat the matched comparison at one cycle per load | 1, seed 811 | Does the difference persist at a small delay? |

Compare each rerun with its own undelayed execution. Check the delay actually delivered before interpreting differences between groups. These interventions measure sensitivity to result availability. They cannot assign a share of the original IPC gain to an individual prefetch.
