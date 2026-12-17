# Grouped traces and ROB observations

[Results](README.md) · [Earlier policies](../routing/README.md) · [Simulator and original counters](../routing/methods.md)

## The questions

A component can change which lines arrive, which misses overlap and which instruction blocks retirement. We use three experiments to distinguish these effects.

1. **Address replay.** Divide later loads using early evidence. Replay the actual address and prefetch arrival streams separately and with all groups together. Check which path supplies a line first.
2. **Intact execution.** Start again from the original checkpoints and intervene on the prefetcher. Keep all instructions, producer values, memory accesses and dependencies. Measure the IPC effect here.
3. **Retirement.** Observe the actual instruction at the head of the ROB and follow register dependencies between retired loads. Align those measurements with the earlier proxy.

The same ML settings run across programs within each training seed. Class labels are only read during offline analysis. Every later trial measures 20M instructions after 5M warm-up instructions on the pinned single-thread x86 O3 configuration. Stride and SPP stay on. Both completion designs issue toward L2 with the original eight output slots. Fast and the supplemental paths share a budget of two packet handoffs per 16 cycles. The [32-slot comparison](../routing/README.md#does-output-capacity-explain-the-losses) remains a separate sensitivity experiment.

The wait model was selected on the combined early screen. It is the system behind the earlier wait totals. The fixed 32-step completion policy won the earlier completion screen and did better in the previous later runs. It provides a clean separation of spatial A from relation B because it never needs A's optional producer-position network. We use that policy as the parent for the component experiments. This follow-up has seen the earlier IPC results. It offers diagnostics on known programs.

## How to define a group without using the answer

The [profile](../../../analysis/group_profile.py) uses the earlier checkpoint for the same program and graph. The evaluation window is later. Fast outcomes and the no-prefetch L2 miss cohort come from the earlier [trace study](../../triggers/README.md). The two single-path controls run again in gem5 with the first training seed. A PC in one binary cannot supply a label to an unrelated binary.

For each original miss, assign the first matching vote below.

| Earlier observation | Vote |
|---|---|
| Fast timely | Fast |
| Fast late or missed, only the spatial run timely | A |
| Fast late or missed, only the relation run timely | B |
| Fast late or missed, both individual runs timely | Shared |
| All other events | No vote |

We count which **system** was timely. Changing a policy can also change timing for Fast, so a vote cannot establish packet ownership. The grouped fill replay provides a separate source measurement.

Group loads with similar observable address context. The candidates are PC, PC with byte offset in the line, PC with signed line step, and PC with signed line step plus either byte offset or line offset in the page. Within a PC the step comes from the preceding committed load. Magnitudes use integer bit lengths. Zero, backward steps and a missing predecessor have distinct codes. Each context takes the most frequent vote. Ties go to Shared. A context without a vote goes to Unseen.

Fit on the first three quarters of each earlier execution by reference retirement time. Select one feature set by mean recall over the Fast, A-only and B-only votes on the last quarter, breaking ties by fewer keys, then name. Refit that partition on the complete earlier window. Store a byte per later load ordinal and hash it. No later hit, service, prefetch outcome, wait or policy score enters this assignment. The profiling table is an analysis tool and is never installed in hardware. Contexts assigned to a group may fail to benefit from their designated path.

[Validation counts](profile_validation.csv) · [Feature ranking](profile_ranking.csv) · [Assignment digests](membership.csv)

### A second, retrospective partition

The early profile selected a context that found very few A-only opportunities on calibration. The later BFS Urand stream had no matching keys with votes. We added a separate retrospective test before inspecting later component outcomes. Its purpose is to distinguish scarce A opportunities from poor prediction of their location.

Take the first seed's two single-path executions of each **later** window. Assign votes to individual dynamic loads using the same conditions, without fitting a table. Keep the unclassified remainder as a fifth group. Freeze those exact ordinals and replay the physical slices of the **other four** fits. The combined system supplies no discovery labels. The comparison measures retention under different weights on the same program inputs. It cannot demonstrate generalization to new inputs. Fast runs once per window. Fast coverage of its own discovery row follows from its definition.

[Discovery masks](discovery.csv) · [Early context transfer](profile_transfer.csv) · [Four-seed repetition](repeat_groups.csv)

## What is actually rerun?

**Time-preserving address replay.** For each parent and single-path execution, collect the first issue tick and starting physical cache line of every measured retired load. Collect tracked prefetch fills observed during the measurement, including warm-up survivors. Tag the source as Stride, SPP, spatial A, B root or B child. Each source uses the actual execution's fill clock. The isolated runs and the intact replay share the same recorded inputs. We do not combine arrivals from separate executions.

The [driver](../../../analysis/group_traces.py) joins addresses to the frozen membership by ordinal. The [C++ replay](../../../analysis/group_replay.cc) builds one physical address stream per group, stable sorts by first issue and ordinal, and replays each independently. Keep only fills to a physical line present somewhere in that stream. This deliberately removes outside interference. It uses whole-stream membership and therefore cannot serve as an online filter. Reinitialize the arrival buffer between groups and windows. Never concatenate the end of one program to the beginning of another.

The arrival buffer uses the simulated L2's set count and associativity. Each measured prefetch fill enters at MRU. The first eligible demand consumes its line. A later fill of a waiting line replaces the earlier entry, changing the owner. Ties at one tick favor the demand, so the fill has to be strictly earlier. Zero, invalid or pre-ROI issue times supply no demand event. The replay tracks only the starting physical line of a split access. Keep all measured demand rows, including hits, so intervening consumers can use a prediction first. The `single` sensitivity includes only known valid widths contained in one line when scoring the original misses. It preserves the full replay history. This matters for the [split PageRank loads](../../triggers/split.csv).

Repeat with all load and fill events in the same buffer and project the resulting first uses back to the same groups. A line can occur in several isolated streams. Their counts must not be added as total system coverage. Each replay balances arrivals against first uses, replacements, duplicate refreshes and outstanding entries. The intact replay still has a simplified memory model. It pools levels, inserts only prefetched data and omits demand fills, stores, coherence and a fresh run of the predictors. A fill already late for a prior demand can still match another use in this buffer. It measures **availability under recorded arrivals**. All packet accuracy, committed-load coverage, stalls and IPC in the main comparisons come from intact gem5 execution.

**Intact execution.** The [trial driver](../../../sim/group_trials.py) reuses the original checkpoints and weights. The controls keep the upstream models available to isolate decisions. A change in feedback, streaming history or subsequent queue pressure is part of its closed-loop effect.

| CSV arm | Intervention |
|---|---|
| `fast` | Stride plus SPP |
| `fixed` | Neural Indicator, spatial A, relation B with fixed 32-step scaled lead, earlier completion trigger |
| `adaptive` | Same architecture with the wait-trained position head |
| `spatial` | Deny all root grants. Retain relation discovery and scoring as context for the local path |
| `b_only` | Turn off A, including its bank access, local gate, computation and reservations. Keep the same root scorer and early B |
| `linked` | Compute A's plan and withhold its packets. B retains the ordinary authorization and early launch path |
| `open_local` | Admit all local queries that can obtain their gate reservation |
| `open_root` | Permit all eligible linked roots when scored. The completion path still needs a published matching grant |
| `open` | Open both cutoffs, charge both networks and retain all eligibility and scheduling checks |
| `attention1`, `attention2` | Replace spatial scoring with the [earlier one- and two-head temporal models](../routing/evidence.md#can-temporal-attention-improve-a) and charge each its own delay |

The forced cutoffs fall outside the attainable integer score range. The open-gate experiments still charge the corresponding MLP reservations. A change in admission can alter future opportunities and total work. These experiments measure the effects of the thresholds. Removing gate computation would answer a different question.

The B-only and two local attention comparisons were added after the first head runs began, before the component runs. They use [previously selected weights and thresholds](../routing/attention/selected.csv). Treat this as a follow-up test on a newer B. Compare `fixed` with `b_only` for the cost and benefit of adding the local path, `linked` with `b_only` for reserving it, and `fixed` with `linked` for enabling its packets. Each run evolves its own cache and schedule.

For the overlap accounting the two single-path runs are `spatial` and `linked`. The latter still pays for A. We also report `b_only` against the same address groups. To compute overlap, start with the original no-prefetch L2 misses where Fast was late or missed. Cross the two individual executions by timely status. Measure whether the intact pair kept each rescue or supplied a new one. First-use order, cache contention and feedback can make the combined result smaller or larger than the union. [Crossings](crossing.csv) · [Paired effects](effects.csv)

## From a wait proxy to a cycle budget

The simulator's [O3 observer](../../../sim/np_ext/brain_rob.hh) connects to Commit, CommitStall, DataAccessComplete and ToCommit. The single-thread core emits CommitStall when the head is still unready after the cycle's commit attempt and completion marking. We count a head observation after useful retirement separately. The zero-progress sample requires that no micro-op retired that cycle. A head that became ready by the end of the cycle may produce no sample. The original wait proxy begins at the preceding micro-op's retirement, and can include cycles before the load enters the ROB.

For a load that subsequently retires, partition the zero-progress samples into three states.

* **Before issue** means the first issue timestamp is still absent or later than the sample.
* **Pending** means the load issued and we have seen neither data completion nor executed writeback. These cycles can include scheduling, translation and replay delays. The extra data-pending column restricts them to loads that eventually generated a data callback.
* **Returned** means data or executed writeback has already been observed.

The elapsed-cycle ledger uses disjoint counts for ticks with retirement, the three head-load states, nonload heads, sampled heads that never retire in the interval and all other ticks. Retire ticks count distinct retirement times minus one for the half-open interval. The last residual includes idle, ready-head and unobserved cycles. No second sample is charged to retirement when a subsequent head is also blocked. [Budget](rob_budget.csv) · [Joint outcomes](rob_transitions.csv) · [Prior-run checks](head_audit.csv)

For each original Fast gap, cross two Fast outcomes (late or miss) with four outcomes under the neural policy (timely, late, miss or other). Timely first uses form the recovered group. The other six outcome pairs form the unresolved group, including unmarked hits. Keep every load outside the original gaps in a separate group so the cycle totals still reconcile. Differences in these tables use neural minus Fast. The figures reverse the sign to show cycles saved.

The [strict sensitivity](unresolved.csv) excludes unmarked hits and leaves four outcome pairs. The downstream sensitivity uses every unresolved gap with a later linked load in Fast. These subsets can overlap. The [summary checks](../../../analysis/group_digest.py) match the paired pending and total cycle changes to the complete execution counters for every window and fit.

### Dependency chains

At retirement, resolve physical source registers before replacing destination writers. Select the unique latest observed executed writeback among tracked input producers. Follow that producer through intervening nonload operations to the nearest retired measured load. A tie between distinct writers, missing observed writeback or backward issue interval breaks a link. Ignore fixed and always-ready registers. Initial register state may be unavailable. A nearer load ends the previous path. We retain register distance and summed nonnegative issue gaps in ticks, with an explicit clipping counter.

Fast supplies two independent observations for pairing. The first says whether the instruction woke any dependent in the IQ, which can include speculative work. The second says whether a later retired load resolves back to this load through the observed register chain. Each producer counts once regardless of fanout. A link is not necessarily an address operand. Memory dependencies, path ties, future slack and squashed work prevent a proof that every observed stall determined total execution time. [Chains](rob_chain.csv) · [PC pairs](rob_pairs.csv)

### Can the two consumers use the same element?

The [field test](../../../analysis/group_fanout.py) chooses a producer PC in each Fast run by the total pending cycles on its two highest-cost consumer PCs in the original Fast gaps. It ranks edges on the whole window for diagnosis. It then checks every available link at those sites, including hits. Fit one address transform and its most frequent base for each consumer using producer ordinals in the first half of that run. Try the seven forms in [the online relation model](../../../analysis/typed_b.hh), breaking ties by form order then unsigned base. Check **exact byte addresses** for distinct producer ordinals in the second half. Exclude unknown field widths. With repeated matches to the same consumer PC keep its first matching load in program order.

We intersect the two sets of matching producer ordinals and count Fast gaps in either or both consumers. For pairs where both have gaps, measure the separation between their first issues in Fast. Count the timely outcomes for those same two consumer ordinals under each of the two neural policies. The grouping tests address compatibility and timing. The predictor could have used a different source. [Projection accuracy](field_projection.csv) · [Joint outcomes](fanout.csv)

The [index check](../../../analysis/group_element.py) answers a different question. It takes previously observed scaled edges from [the fanout study](../fanout/site.csv) and tests the nearest preceding load of the source PC. Mask its value to the recorded width, apply the recorded transform and require the exact consumer byte address. Keep the first matching consumer load per source ordinal at each destination. Intersect by source ordinal. [Per-edge timing](elements.csv) uses the archived Fast issue and service clocks and the new Fast ROB log. The timing margin subtracts consumer service from the interval between index return and consumer issue. It omits extra prediction, translation and queue delay. [Shared elements](shared.csv) counts which consumer issued first and reports percentiles of absolute separation among valid dual gaps. A matching index and the latest observed register producer may be different operands of one address.

All reported elapsed-cycle changes use **whole executions**. A reduction on one cohort can reappear as delay on another. We do not add a wait proxy to ROB stalls. Ratios use geometric means over windows within each seed. Counts sum over windows before the seed mean. Standard deviations represent variation across five training seeds on these particular programs. They do not represent five independent benchmark suites.

## Run on Sacramento

Run from `/home/qianruw/cache/gem5_neural_prefetch` with the previous [simulation manifests and traces](../routing/methods.md) available. These commands show the dependency order. Independent stages can overlap. The recorded early profile used the previous packet-capacity build. All later arms used the instrumented build.

```bash
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps:$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
bash sim/build_gem5.sh 10
mkdir -p ../.runtime/brain/robtest
g++ -std=c++17 -O2 -Wall -Wextra -Werror sim/tests/test_rob.cc -o ../.runtime/brain/robtest/test_rob
(cd ../.runtime/brain/robtest && ./test_rob)
g++ -std=c++17 -O3 -Wall -Wextra -Werror analysis/group_replay.cc -o ../.runtime/brain/group_replay
python sim/group_trials.py profile --jobs 8
python analysis/group_audit.py profile --jobs 3
python -m unittest test_group
python analysis/group_profile.py --jobs 2
for phase in head isolated gates selectors
do
    if [ "$phase" = gates ]
    then
        python sim/check_group_logs.py
    fi
    python sim/group_trials.py "$phase" --jobs 8
    python analysis/group_audit.py "$phase" --jobs 3
    python analysis/group_traces.py "$phase" --jobs 2
done
python analysis/group_results.py --jobs 2
python analysis/group_repeat.py --jobs 2
python analysis/group_transfer.py
python analysis/group_rob.py --jobs 2
python analysis/group_fanout.py
python analysis/group_element.py
python analysis/group_digest.py
python analysis/group_charts.py
```

The [compression check](../../../sim/check_group_logs.py) repeats one intact fixed-policy trial using six zstd streams. It checks uncompressed SHA-256 digests and the main counters. The subsequent gate, temporal attention and decoder runs can use this sequential format. The reference and replay phases keep ordinary binary logs. Neither the group observer nor the compression test participates in prediction.

The new gem5 image has SHA-256 `dc089b612ef19d9e3b643b3a16215f922abe001eccb5fc0c3722522b97ea419f`. The observer adds no predictor inputs or modeled hardware. Per-run raw head, arrival and demand logs remain on Sacramento. The public results include hashes, grouped measurements, validation and rendering code.
