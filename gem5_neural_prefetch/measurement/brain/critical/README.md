# Does earlier load data let the core retire sooner?

The test compares **one neural policy, `root_broad`, with Fast (Stride + SPP)** on eight graph windows. A load can miss its prefetch deadline and still receive data earlier. If that earlier return matters to the core, withholding the result should delay dependent instructions, retirement, or both. The main outcome is the change in CPU cycles for the same retired instructions.

[Intervention and commands](methods.md) · [Neural root calibration](../dual/methods.md) · [Previous ROB observations](../groups/README.md)

## Where did the cycles go?

Across the eight graph windows, Fast spent 459.58 million CPU cycles and the full neural system averaged 313.51 million. With the same measured work in each pair, execution fell by **146.06 million cycles**. Cycles with no retirement while a load at the head of the ROB awaited data fell by **147.70 million**. The totals differ because the rest of the execution changed too.

![Observed differences in elapsed and pending cycles](accounting.png)

[Cycle breakdown](accounting.csv) · [Per fit](accounting_by_seed.csv) · [Recalculate](../../../analysis/retirement_accounting.py)

## Why test loads that neither system covered in time?

A prefetch can arrive after the demand issues and still bring the data back sooner. Whether those cycles matter depends on the older instructions in the ROB and on the next instructions that need the value. We match original L2 misses by dynamic load ordinal, PC and address. We keep loads that Fast missed or served late and that ML also failed to cover in time.

For each load, measure service from issue to data return in both unperturbed executions. The experiment holds back the earlier value after the response arrives. It records consumer wakeup, the time spent at the ROB head, the effect on other instructions and any change in the prefetch stream. A change in one load's readiness can alter subsequent overlap or request order. The original wait alone cannot establish how many execution cycles the load cost.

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
