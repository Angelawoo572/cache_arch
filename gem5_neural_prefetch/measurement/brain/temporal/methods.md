# Reproducing the temporal A study

[Results](README.md) · [Trace extraction](../../../analysis/temporal_inputs.py) · [Replay](../../../analysis/temporal_probe.cc) · [Gate training](../../../analysis/temporal_fit.py) · [Ranker study](../../../analysis/temporal_rank.py) · [Online runs](../../../sim/temporal_live.py)

## Inputs and labels

The [capture driver](../../../sim/temporal_trials.py) executes x86 programs in gem5. Every window has 500,000 warm-up and 2,000,000 measured instructions. We joined NoPF, Fast and Fast+B by retired load ordinal and verified the PC and virtual address at every position. Fast and NoPF returned the same ordered load-value hash on all ten inputs. The external SPEC address streams do not provide the values needed to rerun B.

Two early inputs supplied the training records, a shuffled walk with 49,152 nodes and a 65,536-entry hash table with 4,096 buckets. The first three quarters of each load stream supply training examples. The last quarter calibrates the configuration and score cutoffs. Queries must have the full 4,096-cycle prediction horizon on their side of the time split. Later inputs include the original list, hash, tree, CSR and stride programs, a walk with twice the training nodes, and 98,304 hash entries in 8,192 buckets. The repeated walks use the same program and pseudorandom generator at different sizes. These are working-set tests. The additional half-size walk is a follow-up diagnostic.

The [offline record](inputs.csv) stores one row per retired load. At the first recorded L1 miss, the history lookup uses only earlier published transitions. For each distinct successor line, find the first subsequent issue to that line within 4,096 cycles. A positive must be a NoPF miss, late or missed under Fast, and without timely service under Fast+B (fit 811). The lead must cover estimated handoff delay plus this target's observed Fast service. This is a proxy for the time a new request needs. The gate target is the OR of three positive labels. The ranker target is per line. Repeated predictions of a single target ordinal receive credit once in the reported reach.

* **Timing** minimizes binary cross entropy.
* **Pending** multiplies positive losses by `1 + log2(1 + Fast pending cycles)`. The gate takes the maximum of the three weights. Pending counts cycles in which the issued head load awaits data while nothing retires. Neither the pending count nor the residual flag enters inference. The [group delay tests](../critical/replica/README.md) motivate this measurement. They do not supply individual labels.

## Choosing the networks

[Table search](geometry.csv) varies 64, 128 or 256 rows and eight power-of-two hash sampling intervals between 1 and 1,024. We maximize the sum of distinct reachable counts normalized to each early input's best configuration. The selected table has 256 rows and admits hashes with seven zero low bits. The next eight bits index the row. The search uses the fastest tested gate and scorer to estimate reach. The +1, +2 and +4 transition lags and the 4,096-cycle label horizon are design assumptions.

The [joint sweep](training.csv) contains 120 fits. Both networks use the same width from 2, 4 and 8. We compare 48 or 128 Adam steps at learning rates 0.01 and 0.04, with five initializations and two losses. The six cutoff percentiles per score are 0, 10, 25, 50, 75 and 90. The output degree varies from one to three. Quantized evaluation picks a pair of score cutoffs and a degree for each fit. The objective is the harmonic mean of unique useful targets per proposal and recall among reachable targets. The pending policy weights recall by the same exposure weight. We choose the hyperparameters with the highest mean early score over five seeds. These two policies differ in training, cutoffs and model selection. Their difference measures the full policies together.

[The ranker sweep](rank_sweep.csv) holds the selected gate and degree fixed. It tests 640 fits before the per-triple 360-MAC constraint. All candidates have the same six query fields and eight fields per successor. The MLP processes one candidate at a time. A width-three 1D convolution sees the current inputs and both adjacent eight-field keys with zero padding. Each attention head projects the query and takes scaled dot products with candidate embeddings. A softmax reads a distribution over the three lag identities. Learned coefficients add these masses to independent candidate logits. Two heads split the total embedding width. The integer path uses a 128-byte exponent table and rounds normalized weights to a scale of 30.

The [selected scorers](rank_selected.csv) use five seeds per architecture and loss. Calibration compares each scorer under its own latency, including its share of the lookup, original gate and handoff. [Transfer](rank_transfer.csv) repeats the scoring at a common 28-cycle delay and at modeled delay. The fixed comparison keeps up to two valid choices with the second no earlier than four cycles later. The calibrated comparison applies each rank cutoff. The first-choice metric conditions on a grant and the presence of a positive at the common delay. A shorter delay can reach targets outside the reference set. The recall denominator stays fixed in this sensitivity study.

## Online updates and hardware

The [C++ history](../../../analysis/successor.hh) uses a 16-bit PC tag and a byte-address match. Adjacent loads on the same line collapse into one visit. We remember up to five recent visits. Each selected update reads the old row for stability and queues a write. Publication is strictly later than the scheduled write cycle, with a three-cycle delay, one write per cycle and eight pending writes. There is one demand read per cycle. Stability assumes a separate old-row read. The same-cycle port conflicts, dropped updates, gate hits, grants, proposals and sent packets have separate counters.

The [integer images](models/) use 4-bit features, signed 8-bit weights, 16-bit hidden biases, clipped ReLU outputs and signed 32-bit cutoffs. The C++ and Python gate and scorer outputs must agree for every bounded replay example in [the audit](replay.csv). The live path keeps warm-up state and sees speculative and repeated requests. Replay starts cold at the measured boundary and sees the first recorded L1 callback for retired loads only. Service rounding and ties in a cycle can differ. The replay is a selection tool. The live simulations determine IPC.

| Component | Estimate |
|---|---:|
| 256 rows of 263 bits | 8,416 B |
| Eight queued writes of 304 bits | 304 B |
| Five path records of 132 bits | 83 B |
| Eight query snapshots of 521 bits, conservatively provisioned | 521 B |
| Eight-unit gate and eight-unit scorer, weights and cutoffs | 216 B |
| Temporal A subtotal | 9,540 B |

A row holds a valid bit, 48-bit virtual address, 16-bit PC tag, 4-bit source cost, 32-bit timestamp and three 54-bit successor records. Each successor has a 42-bit line and 4-bit service, stability and spacing bins. A snapshot budgets 32 bits each for issue and completion time, 64 for sequence, 48 each for PC and address, 126 for candidate lines, 168 for features, two for stage and one for validity. The [earlier Fast+B ledger](../producer/footprint_dual.csv) reserves 33,000 B beyond Fast. Adding the full subtotal gives a conservative 42,540 B estimate with no reuse credit. These are packed state estimates. Small configuration registers, wiring, SRAM port area, clocks, energy and circuit timing require separate evaluation.

The main gate costs 56 MACs on a table hit and the scorer uses 360 for three candidates after a grant. Both compete with B for the 32 existing byte MAC lanes and share eight outstanding decision slots. The isolated first handoff estimate includes two cycles for lookup, six for the gate, fifteen for scoring, one for the address and four for the shortest translation and filter path. The second learned launch waits at least four more cycles. The shared output queue has eight entries. The compact pending scorer costs 90 MACs with a 20-cycle first-handoff estimate. Each actual gem5 request faces contention, translation and cache admission.

## Commands

Run from the study root on the prepared research host. The [transfer model installation](../transfer/methods.md) and [observer build](../critical/methods.md) must already exist. The commands use an existing observer executable for capture and a separate build with the new path for the controlled live comparison. The live driver checks fit 811 against the capture build for exact control cycles and ordered outcomes.

```bash
source sim/env.sh
export PYTHONPATH="$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NP_LOG_ROB=1 NP_LOG_OUTCOMES=1
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/hold.opt"
bash workloads/micro/build.sh
python -B sim/temporal_trials.py --jobs 6
python -B analysis/temporal_inputs.py --jobs 4
python -B analysis/temporal_reference.py
g++ -O3 -std=c++17 analysis/temporal_probe.cc -o raw/brain/temporal/probe
python -B analysis/temporal_fit.py --jobs 6
python -B analysis/temporal_audit.py --jobs 2
python -B analysis/temporal_audit.py --walk-rates
python -B analysis/temporal_rank.py --jobs 5
python -B analysis/temporal_rank.py --transfer
python -B analysis/temporal_rank.py --compact
NP_HOLD_BUILD=1 bash sim/build_gem5.sh 12
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/successor.opt"
cp "$GEM5_ROOT/build/X86/gem5.opt" "$GEM5_BIN"
python -B sim/temporal_live.py --jobs 8
python -B sim/temporal_live.py --names tree bucket_test walk_small --arms compact --jobs 5
python -B sim/temporal_live.py --names tree bucket_test walk_small --arms compact --summary --output measurement/brain/temporal/compact.csv
python -B analysis/temporal_report.py
```

Rerun the figures from the published CSV files with the final command alone. The raw simulator runs, compiled binaries and checkpoints stay in the host's ignored runtime directories.
