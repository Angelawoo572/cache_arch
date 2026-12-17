# Measuring the effect of earlier load results on retirement

[Overview](README.md) · [Run matrix](../../../sim/hold_trials.py) · [Delay plans and checks](../../../analysis/hold_design.py) · [Cycle accounting](../../../analysis/hold_results.py)

## Establish a common baseline

We compare `root_broad` and Fast (Stride + SPP) on the same eight later graph windows in x86 O3 gem5. Each run restores the original checkpoint, warms up for 5 million instructions and measures the next 20 million. We retain the original input, retired instruction stream, prefetchers and predictor settings.

The neural policy uses a local gate for A and a pooled root gate for B. It keeps the spatial CNN, single-head producer attention, completion trigger, 32-stride lead for scaled relations and L2 destination. Only the root cutoff differs from the earlier fixed parent. It comes from the lowest admission price in the [early calibration sweep](../dual/root_screen.csv). The intervention uses no new training or parameter selection.

* For each neural fit and window, the driver retrieves the original descriptor from the [neural run](../dual/later.csv) and checks its manifest against the [audit](../dual/later_audit.csv). It verifies model and configuration hashes, arguments, input and checkpoint stamps before using the simulator with the delay hook.
* Fast uses one deterministic, undelayed observation per window, indexed by seed 0. The driver reuses an existing observation when its manifest matches. The [original Fast executions](../groups/head.csv) and [audit](../groups/head_audit.csv) provide the reference. Fast supplies the independent stall observation for the matched comparison.
* Before generating delay plans, the audit requires the same measured work, execution ticks, load counts, DRAM bytes, supplemental issues and uses, and ROB stall counts. It compares SHA-256 hashes for all five streams of per-load waits, outcomes, ROB records, demand addresses and issue times, and prefetch fills.

## Reconcile stalls with load outcomes

The [cohort analysis](../../../analysis/retirement_cohorts.py) reads the eight Fast executions and all 40 original ML executions. It verifies the per-load outcome and ROB stream digests, then checks each retired load's ordinal, PC and virtual address against the common reference. It counts cycles with no retirement while this load was pending at the head of the ROB. Each observed cycle belongs to one head load.

The first three rows below partition the original NoPF L2 demand misses that Fast missed or served late.

| Group | Definition |
|---|---|
| Recovered | ML provided timely data. |
| Both late or miss | ML also reported a late use or a miss. |
| Other unresolved | ML reported a different outcome without a recorded timely use. |
| Lost | A NoPF L2 demand miss was timely under Fast and lost that timely outcome under ML. |
| Outside | All remaining loads, including those timely under both systems. |

The analysis reconciles all five groups with the pending-cycle counter in every window and fit. For each group it also reports the subset that had a later retired load linked through Fast's recorded register dependencies. A producer contributes once even if several consumers use its value. The group labels come from observed outcomes and never enter the predictor. The totals describe where stalls appeared. Delaying data in a new execution tests whether the core depends on those earlier returns.

## Select loads and assign delays

Match each retired load across executions by ordinal, PC and virtual byte address. Start with loads that missed in L2 without prefetching and were late or missed under Fast. Retain these loads when `root_broad` also lacks a timely outcome. This includes unmarked outcomes. Each plan also reports how many targets were explicitly late or missed on both sides.

Require a valid first issue, data callback and executed writeback in both undelayed runs. Measure service from first issue to data return in CPU cycles, rounding partial cycles up. For each load let `d = service_Fast − service_ML`.

| Case | Execution to delay | Target and requested delay |
|---|---|---|
| `restore` | ML | For `d > 0`, delay by `d` cycles |
| `reverse` | Fast | For `d < 0`, delay by `−d` cycles |

We repeat both cases for fits 811, 1627, 3203, 6419 and 12829. Each fit determines its own target sets and timing differences, including those applied to Fast. Compare each intervention with its own undelayed execution. The two directions target different loads and can inject very different total delays. Their difference measures asymmetric sensitivity and cannot decompose the IPC gap.

### Matched comparisons for seed 811 only

Within positive-`d` targets, classify a load as **exposed** if it spent at least one cycle awaiting data at the ROB head while Fast retired nothing. The **hidden** group contains the remaining targets. These classes describe the Fast execution.

Match within the same window and PC, using base-two magnitude bins for both ML service and `d`. Sample equal numbers from each group at evenly spaced ranks in retirement order. Pair by rank and assign each member the smaller service advantage of the two.

Run ML separately with each group's plan (`exposed` and `hidden`). Repeat using one cycle per target (`exposed_one` and `hidden_one`). The comparison subtracts the hidden group's elapsed-cycle change from the exposed group's change. Both plans must start from the same baseline and agree in target count and total planned delay. Compare delivered counts and cycles separately. Matching leaves possible differences in instruction context and memory overlap.

## The intervention point in gem5

The [linker wrapper](../../../sim/np_ext/brain_hold.cc) intercepts the call from LSQ writeback to `IEW::instToCommit` after `completeAcc`. It delays the notification that leads to writeback arbitration, dependent wakeup and commit readiness. The release event runs before the CPU tick. The predictor still sees the original data return. The intervention holds no MSHR or DRAM queue entry, so it cannot reproduce all effects of a later fill. Subsequent scheduling, cache contents and service times can change.

Only the measurement harness sees a plan. Each entry contains a retired load ordinal, PC, virtual address and delay. The wrapper estimates the ordinal from older live loads on the single-thread core. At retirement it checks the identity and delay of each treated load. Loads returning during warm-up can miss an assigned delay. Wrong-path attempts may be squashed.

### Verify delivery

The [audit](../../../analysis/hold_design.py) checks each plan against the corresponding load records and the simulator counters.

* The ordinals marked as planned must match the plan entries. PCs and addresses must match the original stream. Each delivered delay must equal its assigned dose. Writeback must occur at or after the scheduled release.
* Sum the requested cycles from the plan. Count positive-dose entries without a delivery flag and sum their requested cycles independently. These must match `hold_missed` and `hold_missed_cycles`. The sum of logged delays must match `hold_applied_cycles`. Applied and missed cycles must add to the planned total.
* Planned retired loads equal applied, missed and zero-dose entries combined. Scheduled attempts equal applied, squashed and pending attempts combined. Squashes and pending attempts are tracked separately from missed retired loads.

## Follow the effect

**Loads.** For planned targets, report zero-retirement cycles before issue, while awaiting data and after return. Measure changes in time to data and writeback for targets with valid timestamps in both executions. Report the delivered subset separately. Writeback arbitration may extend the observed delay.

**Dependents.** The [ROB observer](../../../sim/np_ext/brain_rob.hh) follows the nearest retired load along a chain of uniquely latest register writers. Keep the original links and exclude children on the delay plan. Compare each child's issue time relative to its parent's return. Also report the subset that retains the same latest parent. These intervals can overlap.

**Feedback during a rerun.** A delay can change which instructions execute together. Track the change in later packet counts, first uses, merges, full-queue events and DRAM bytes. In a neural run, reconcile the change in supplemental issues with the sum of changes in local, root and child issues. At the ROB, split changes in cycles with no retirement into stalls on target loads and all other stalls. A decrease elsewhere can outweigh a stall increase on the targets. The one-cycle diagnostic measures this sensitivity with a small intervention. It cannot assign the elapsed-cycle change uniquely to the delayed loads.

**Execution.** Subtract the undelayed cycle count from the rerun for each window. Positive values mean slower execution. Reconcile the change with zero-retirement, active-retirement and remaining cycles. Sum across windows within each fit, then report the mean and sample standard deviation across fits. The pooled IPC change uses those summed cycles. The main performance comparison uses geometric means of window IPC ratios. The five fits measure training variation on the same inputs.

## Reproduce on Sacramento

Run from `gem5_neural_prefetch` with the original checkpoints, archived descriptors, runs and Fast ROB streams available. Use the saved intervention executable to preserve the Fast observation manifests. The [ordinary build](../../../sim/np_ext/brain_hold_off.cc) rejects a delay plan.

```bash
source sim/env.sh
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/hold.opt"
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps:$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"

python -Bu analysis/retirement_accounting.py
python -Bu sim/hold_trials.py observe --jobs 4
python -Bu analysis/hold_design.py observe --jobs 2
python -Bu analysis/retirement_cohorts.py
python -Bu sim/hold_trials.py pair --jobs 4
python -Bu analysis/hold_results.py pair --jobs 2

python -Bu sim/hold_trials.py repeat --jobs 4
python -Bu analysis/hold_design.py repeat --jobs 2
python -Bu sim/hold_trials.py confirm --jobs 4
python -Bu analysis/hold_results.py confirm --jobs 2
python -B analysis/hold_charts.py
```

The first block observes eight Fast and eight neural executions, then runs six interventions on each window. The second block observes the other four neural fits and runs both primary interventions for each. Finish the pair analysis before the confirmation analysis, which combines both phases. The [figure generator](../../../analysis/hold_charts.py) plots elapsed and zero-retirement cycle changes alongside the two matched comparisons.

## Repeating the experiment on Tacoma

The [model exporter](../../../sim/restore_models.py) rebuilds the five neural fits from the recorded code, calibration and weights. It checks the three model descriptors and their constituent images against the [original hashes](../transfer/descriptors.csv). The procedure involves no training or parameter selection. Sacramento and Tacoma have separate storage.

We first rebuilt the simulator and the GAP programs on Tacoma. The system linker initially placed the BC index load at `0x403581` instead of `0x4043e1`. Address checks rejected all eight windows. The [GAP build](../../../workloads/gap/setup.sh) now uses the BFD 2.40 linker when its local package is available. We discarded the mismatched inputs and took fresh checkpoints. No addresses were remapped.

**Match instructions across hosts and measure timing within one host.** After relinking, all eight dynamic load address hashes matched. Three of the eight original NoPF L2 miss masks still differed. Some observed cycle counts also differed. We therefore repeat all five fits on Tacoma with new NoPF references, Fast executions and intervention plans on that machine. We retain the comparison of the two hosts' hashes in the output. An original miss, its service time, its assigned delay, the paired execution and its untreated baseline always come from the same experiment.

The [input audit](replica/inputs.csv) compares 49,991,121 retired loads. The NoPF miss count changed from 7,895,041 to 7,894,869. The changes were +1 in BFS Kron, +19 in BFS Urand and −192 in SSSP Kron. These are differences in totals. The miss identities can also change. `same_values` compares load values in Tacoma NoPF with those in the archived Sacramento Fast run. The two BFS windows differ on this check, as they did [between NoPF and Fast on Sacramento](../../warnings/failure_windows.csv). We align on the load PC, virtual address, size and order. Each execution uses its own live values.

* [Input checks](../../../sim/restore_inputs.py) require the original PC and virtual-address sequence hash, retired load count and window boundaries. They record the local NoPF mask, its digest and the original digest. During analysis every load must match the local reference by ordinal, PC and virtual address.
* [Observation checks](../../../analysis/hold_design.py) bind each job to its actual executable, checkpoints and model images, record changes relative to Sacramento and verify the per-load totals. For both the undelayed run and its interventions, the current manifest must match the entire request. The labelling procedure and timing thresholds are unchanged.
* The [delay analysis](../../../analysis/hold_results.py) checks each treated load against its local plan. The same dynamic load must receive its intended delay or be recorded as missed. It compares elapsed time, stalled retirement, consumer issue and traffic against the matching local baseline.

Run from `gem5_neural_prefetch` with the [build dependencies](../../../sim/README.md#rebuilding-on-tacoma) and the pinned gem5 source checked out. The replica writes under `measurement/brain/critical/replica`. The original study retains its own directory. The job counts below control host parallelism. They have no effect on simulated timing.

```bash
set -e
source sim/env.sh
export PYTHONPATH="$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
mkdir -p "$CACHE_ROOT/.runtime/brain"
bash workloads/gap/setup.sh 20
export NP_HOLD_BUILD=1
bash sim/build_gem5.sh 32
image="$CACHE_ROOT/.runtime/brain/hold.opt"
if [ ! -e "$image" ]; then cp "$GEM5_BIN" "$image"; fi
export GEM5_BIN="$image" NP_HOLD_REPLICA=1
python -Bu sim/restore_models.py
python -Bu sim/restore_inputs.py checkpoint --jobs 8
python -Bu sim/restore_inputs.py nopf --jobs 8
python -Bu sim/hold_trials.py observe --jobs 12
python -Bu sim/hold_trials.py repeat --jobs 18
python -Bu analysis/hold_design.py observe --jobs 5
python -Bu analysis/hold_design.py repeat --jobs 5
python -Bu analysis/retirement_accounting.py
python -Bu analysis/retirement_cohorts.py
python -Bu sim/hold_trials.py pair --jobs 13
python -Bu sim/hold_trials.py confirm --jobs 16
python -Bu analysis/hold_results.py pair --jobs 4
python -Bu analysis/hold_results.py confirm --jobs 5
python -Bu analysis/hold_charts.py
```

Use fresh checkpoints and NoPF captures after changing the benchmark, graph or simulator. A completion file can cause the runner to reuse an earlier capture even when a file has changed at the same path. With existing NoPF captures, `python -Bu sim/restore_inputs.py verify --jobs 6` recreates the address references without simulating the workloads again. A changed binary needs a new snapshot path to keep previous manifests valid.
