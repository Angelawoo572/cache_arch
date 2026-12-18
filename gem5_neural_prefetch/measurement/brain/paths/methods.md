# Design, training and measurement

[Findings](README.md) · [Architecture](architecture.png) · [History](../../../analysis/path_memory.hh) · [Online path](../../../sim/np_ext/brain_path.hh) · [Scoring and selection](../../../analysis/path_fit.py) · [Results script](../../../analysis/path_results.py)

## What can the hardware know?

Consider a shuffled linked list with the node sequence P, Q, R, S, T, U. On a previous traversal an instruction read a value on P equal to the address used to access Q. The same pattern linked Q to R and so on. At the next L1 miss on P the processor knows the address of P, even though the load containing Q may still be waiting. An old row for P can supply R through U in parallel. The table remembers the long interval between traversals. The neural scorer only compares a few possible destinations.

![Independent gates, address generation and shared hardware](architecture.png)

* **History updates.** Consecutive retired accesses on the same 64-byte line form one visit. Save the first three returned words. When a new line appears, compare those values to its first byte address. A match supports one link. This is evidence of a pointer relationship and can include accidental equalities. A path ends at the first unsupported transition or out-of-range stored offset. Keep the first visit's PC tag and byte address. Record service, spacing and four-bit agreement counters. A match to the same offset at the same position increments the counter up to 15. A change resets it to zero. The table trains at retirement even if A sent nothing.
* **Replacement.** Index a direct-mapped table with a mixed hash of the source address and 16-bit PC tag. The priority is another permutation of those bits. A matching key refreshes its entry. On a collision, a smaller priority can displace the old key. Conflicting lower-priority arrivals are discarded while the entry is protected. This implements a reproducible sample without keeping an entire traversal. No per-workload table or PC list is installed. In particular, a higher priority does not imply greater importance to retirement. Very long protection may keep stale paths when the list changes.
* **Lookup.** Query on the L1 miss. Require the full source byte address and PC tag. Reconstruct signed line displacements and snapshot only the published state. The first gate sees source service, age, peak destination service, best and worst agreement and the number of hops. A second MLP scores each hop using those six inputs plus position, remaining length, destination service, destination agreement, minimum agreement so far, source spacing, same-page status and displacement magnitude. All 14 inputs have four-bit representations. Cutoffs and the output limit select the ranked list. The live path suppresses the current line and repeated lines, then competes for translation, filtering and issuer slots.
* **Fast and B.** Fast continues to use Stride and SPP. The B permission network uses its own output from the existing 12 → 8 → 6 model or a previously published permission. B discovers producer associations with cross-attention, validates address transforms and can read a future producer before a dependent demand. The returned index can supply two consumers. This limit concerns simultaneous addresses, independent of attention head count. See the [fanout audit](../producer/README.md#how-often-does-one-field-have-a-third-useful-destination) and [B timing study](../dual/README.md). A and B have different triggers. They share compute and send resources.

## What was selected before testing?

We used the [existing value captures](../temporal/inputs.csv) and [two new permutations](fresh_inputs.csv) of the list program. Each run warms for 500,000 instructions and measures the next 2,000,000. Five training seeds vary the weights and associated B control. They are repeated fits on fixed inputs. We added two independent shuffle seeds for the 65,536- and 131,072-node walks. Only the 49,152-node list and 65,536-entry hash table with 4,096 buckets supplied training examples. The 98,304-node list and deeper hash configuration were already studied before this redesign. The new permutations offer a more independent check. No previously measured graph IPC number uses this A.

The first three quarters of each early load stream supply 2,497 fitting examples. The remaining quarters supply 912 calibration examples. A query must have the full 4,096-cycle label horizon on its side of the split. Join NoPF, Fast and Fast+B by retired ordinal, PC and byte address. The [probe](../../../analysis/temporal_probe.cc) labels the first subsequent demand to a predicted line within the horizon. An eligible target must miss in NoPF, remain unserved or late under both Fast and Fast+B (fit 811) and leave enough lead for the modeled handoff and measured Fast service. A later miss cannot take credit if another demand gets there first. The gate learns whether any eligible destination exists. A learns a binary target per hop. Multiple predictions of one load earn a single credit in the reach metric.

1. The [memory sweep](geometry.csv) varies rows (64, 128, 256), signed offset bits (16, 18, 22), length (2, 4, 6, 8), first hop (1, 2, 4), sampling interval (1, 8, 64) and collision protection (none, 2²⁰, 2²⁴, 2²⁸ cycles). We tested all 1,092 combinations that fit the previous 9,540-byte allowance with maximum-width models. Each early input contributes equally after normalizing reachable targets to that input's maximum. We used a common 28-cycle opportunity test inherited from the previous design. Actual first handoff and queue delays vary. The selected table takes every eligible path and stores up to four offsets at hops 2–5. It reached 2,567 of the best 2,575 targets on the walk and all 499 on the hash calibration stream.
2. The [integer policy sweep](fits.csv) trained 360 combinations of two losses, five initializations, independent widths 2, 4 or 8, 48 or 128 Adam steps and learning rates 0.01 or 0.04. Timing uses binary cross entropy. ROB weighting multiplies positive losses by 1 + log₂(1 + Fast pending cycles) and uses the maximum weight for the gate. Pending counts cycles with no retirement while an issued load at the ROB head awaits data. This value enters supervision only. No delay intervention supplies training labels.
3. For each fit, we tested six quantiles of each score (0, 10, 25, 50, 75 and 90 percent) and one through four outputs. Maximize the harmonic mean of distinct useful targets per proposal and recall relative to reachable targets under the fastest tested width. ROB recall uses the exposure weights. Position adds at least four cycles per previous launch. The [two selected policies](selected.csv) maximize mean calibration score over fits, with timing and compute tie breaks. Both use 48 steps, learning rate 0.01, two hidden units for the scorer and a four-output limit. The gate has two units for timing or eight for ROB weighting. These are full policy comparisons. Multiple settings change together.
4. [Eight encoder families](encoder_sweep.csv) received the same path features. The independent MLP, three-position CNN, residual block, RNN, GRU, LSTM and one- or two-head self-attention each decode one score per position. Recurrent state resets on every query. All attention keys come from a previously committed path. We swept widths 2, 4 and 8 and two learning rates over two objectives and five seeds, holding gate and training steps fixed. The [selected widths](encoder_selected.csv) use early calibration only. The [transfer replay](encoder_test.csv) evaluates both a two-slot diagnostic and the calibrated list. Equal delay uses the short scorer's latency for the actual number of hops. Modeled costs charge the full configured length even for short paths. See [operation counts](../../../analysis/path_encoders.py) for the serialized normalization assumptions. These are quantization estimates with floating-point rescaling. Only the two exported integer policies run in gem5. A separate sequence decoder or persistent neural state across unrelated queries was outside this sweep.

## How much hardware?

| Packed payload | Bytes |
|---|---:|
| 256 rows × 212 bits | 6,784 |
| Eight delayed writes × 253 bits | 253 |
| Six visit records and three returned values | 124 |
| Eight snapshots × 621 bits | 621 |
| Gate, shared scorer and cutoffs | 60 or 114 |
| **Incremental temporal A** | **7,842 or 7,896** |
| **Total above Fast with [33,000 B for B and shared state](../producer/footprint_dual.csv)** | **40,842 or 40,896** |

A row has a 48-bit virtual address, 16-bit PC tag, 32-bit timestamp, 4-bit count, 4-bit source service and 4-bit spacing. Each of four destinations adds 18 signed displacement bits and 4 bits each for service and stability. The representable range is −8 MiB through +8 MiB minus one line. Visit records assume a 16-bit PC tag and a 64-bit cycle stamp. This estimate charges eight snapshots in addition to the existing shared allocation. It excludes configuration registers, wiring, sort and priority logic, SRAM port area, circuit timing and energy. It assumes the single-address-space setup used by these runs.

One demand lookup is available each cycle. Up to eight writes wait for publication after three cycles at one write per cycle. The old-row read for each retirement update is assumed available, including when multiple loads retire together. Four offsets decode per cycle and the simulator charges latency without a separate decode arbitration model. There are eight shared decision slots, 32 byte MAC lanes and eight output slots. The timing gate uses 14 MACs per hit and the ROB gate uses 56. The scorer uses 30 MACs per decoded hop after a grant. For a four-hop path the estimated first handoff takes 2 lookup + 1 decode + 5 or 6 gate + 8 scorer + 5 address, translation and filter cycles. A live request can wait longer or be dropped. No score computation runs on a table miss.

[Score parity](replay.csv) checks the C++ and Python implementations for 1,007,240 non-padding score evaluations across both early and test inputs. The simulation keeps warmed state and sees speculative accesses. The bounded replay starts empty at the measured boundary and uses the first recorded L1 callback for each retired demand. Unseen callbacks, duplicate requests and timing changes can shift live reach.

## What do the runtime measurements mean?

[Live comparisons](live.csv) pair each policy with the Fast+B run for that seed. A control from the capture build must reproduce the first fit's cycles and complete ordered outcomes. The validator checks each committed PC and address and reconciles the per-load ROB phases to the run totals. IPC change uses each run's IPC divided by the matched baseline's IPC. The Fast and NoPF columns use their own baseline times at equal instruction count. [Effects](effects.csv) gives arithmetic means of the paired changes and sample standard deviations across training fits. These SDs describe training variability on a fixed program. They cannot estimate uncertainty on a new program.

* **Packet quality** pools Fast, A and B. Accuracy counts useful first uses per issued request. Timeliness counts useful first uses among useful and late first uses. Coverage counts timely loads among the same original NoPF misses. Gains and losses use that cohort relative to Fast+B. A packet can change the timing of several accesses, including those served by other paths. Local packet counters and timely load counts measure different events.
* **Pressure and cost** include DRAM bytes per thousand instructions, average controller read queue, blocked MSHR cycles at L2 and L3, issuer and job saturation, translation hits, misses and rejections, shared MAC waits and drops, actual MACs per retired load, history read conflicts and deferred write drops. An undefined percentage for a zero traffic baseline stays blank.
* **Intervention.** For the 98,304-node walk, match service records on the NoPF miss cohort. Require a late use or miss with Fast+B, a timely outcome after enabling A, valid issue, response and writeback on both sides, and a strictly shorter issue-to-response interval with A. Delay each of these results in the A execution by that load's measured service advantage. The [hook](../critical/methods.md#the-intervention-point-in-gem5) leaves the original cache response intact and delays availability to the core. The [rerun audit](delay.csv) verifies the plan, dynamic identities, dose, squashes and the ROB ledger. Since the perturbation happens after the response, a target can now stall the head in the returned phase. Both the target group and the other loads can change their timing. The experiment measures sensitivity of an execution to the selected group's readiness. It cannot assign a causal time saving to each member or test an independent prediction of criticality.

### Dependency test on the repeated list

The first delay test can assign a line's first-use credit to a load that does not produce the next address. We therefore added a **post-hoc**, equal-dose experiment on the same visits. The list loop contains two loads.

```asm
0x4007b0    add    (%rax),%rsi       # consume the key
0x4007b3    mov    0x10(%rax),%rax   # use next as the address of the following node
```

In the [paired test](delay_link.csv), select the next retired load after each original target. Require distinct field addresses on the same line, the following visit to a different line and a returned value equal to that visit's address. Verify the measured service advantage is identical for both fields on each visit. The code derives the two PCs from the records. Every original target must match, including cases whose delay is inconvenient for the hypothesis. Check the SHA-256 of the reconstructed original plan against the key experiment. Delay only the pointer in this second execution. See the [paired execution summary](delay_summary.csv). These checks depend on the list loop and are an evaluation procedure only.

## Relation to earlier work

[Jump-pointer prefetching](https://www.cs.cmu.edu/afs/cs/academic/class/15740-f02/public/doc/discussions/uniprocessors/cache_perf/roth_isca99.pdf) already explored overlapping several steps of a linked traversal. This experiment studies which paths survive long reuse intervals under a small table budget. [A2P](https://link.springer.com/article/10.1007/s42979-024-02989-w) learns a spatial bitmap of future deltas from traces with multi-head self-attention. Here the offset candidates in A come from visited links. [ICP](https://arxiv.org/abs/2605.15645) uses recurring instruction relationships to predict irregular accesses even when addresses change. That motivation is especially close to B. The shared early producer read, dynamic consumer list and matched load-readiness measurements are the useful comparisons to investigate further. We have no head-to-head runs against these papers.

## Reproduction on the prepared host

Use the [previous capture setup](../temporal/methods.md#commands) through trace extraction, the installed Fast+B models, the observer image and the same x86 inputs. All commands start in the study directory. Parallel counts only control host scheduling.

```bash
source sim/env.sh
export PYTHONPATH="$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NP_LOG_ROB=1 NP_LOG_OUTCOMES=1 MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/successor.opt"
mkdir -p raw/brain/paths
/usr/bin/gcc -DNP_SHUFFLE_SEED -O2 -march=x86-64 -mtune=generic -fno-tree-vectorize \
    -Wall -Wextra -o raw/workloads/micro/shuffle workloads/micro/list.c
python -B sim/path_inputs.py
g++ -O3 -Wall -std=c++17 analysis/temporal_probe.cc -o raw/brain/paths/probe
g++ -O2 -std=c++17 analysis/test_path_memory.cc -o raw/brain/paths/unit
raw/brain/paths/unit
python -B analysis/test_path_models.py
python -B analysis/path_data.py --jobs 10
python -B analysis/path_fit.py --jobs 6
python -B analysis/path_data.py --heldout
python -B analysis/path_checks.py
python -B analysis/path_distance.py
python -B analysis/path_family.py --jobs 6
NP_HOLD_BUILD=1 bash sim/build_gem5.sh 12
cp "$GEM5_ROOT/build/X86/gem5.opt" "$CACHE_ROOT/.runtime/brain/path.opt"
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/path.opt"
python -B sim/path_live.py --jobs 8
python -B sim/path_live.py --summary --jobs 4
python -B sim/path_delay.py --seeds 811 1627 3203 6419 12829 --jobs 4
python -B sim/path_delay.py --cohort link --seeds 811 1627 3203 6419 12829 --jobs 4
python -B analysis/path_results.py
```
