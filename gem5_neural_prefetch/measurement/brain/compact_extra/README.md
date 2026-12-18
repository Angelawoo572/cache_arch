# Full-length graph and transfer windows

[Controls](controls.csv) · [Every fit](live.csv) · [Per-window and group summaries](summary.csv)

These 14 evaluation windows extend the 21-input traversal suite. They use the **same complete predictor image per seed**, including the two existing B decisions and the selected A. None of these 14 windows selects the new subtree design. Earlier work on B used the graphs. Results on those graphs are a return to the original benchmarks.

| Inputs | Warm-up instructions | Measured instructions |
|---|---:|---:|
| Eight GAP graph windows at the original late offsets | 5,000,000 | 20,000,000 |
| CSR SpMV and Jacobi stencil | 5,000,000 | 20,000,000 |
| Four regular streams with 1, 4, 16 or 64 checksum rounds per load | 500,000 | 2,000,000 |

A checkpoint starts each program at the same marker and offset for all configurations. Fast runs Stride and SPP. NoPF has no prefetching. The complete system retains Fast and shares translation, inference resources and the L2 issue path. Each run keeps its own execution order and live values. No address stream is regrouped or supplied to the predictor.

## Controls and checks

The [control launcher](../../../sim/compact_extra_inputs.py) reuses the [Tacoma graph measurements](../critical/replica/README.md) with the original NoPF miss mask for this host. It checks the Fast manifests, checkpoint files, workload and simulator arguments against the current study. The graph captures contain 49,991,121 committed loads. The other six windows restore or build checkpoints from the measured program binaries and run both NoPF and Fast on Tacoma. The [build recipe](../../../workloads/micro/build_transfer.sh) preserves existing binaries. The installed SpMV binary also matched a fresh compilation byte-for-byte.

The [results audit](../../../analysis/compact_extra_results.py) checks warm-up and measurement counts, clock period, checkpoint, executable and arguments. Each new execution must match the NoPF load PC and virtual byte address at every committed ordinal. We also sum each load's ROB-head waits and match the simulator's counters. The two BFS value hashes differ between Tacoma NoPF and the archived Fast value capture, as [previously documented](../critical/methods.md). Their ordered PC and address streams agree. The input manifest identifies which value reference is available. No common return value is assumed. The predictor always uses real live responses.

## Metrics

IPC changes use matched cycle ratios at fixed instruction counts. Each row combines the five seeds with a geometric mean. Suite ratios give every input equal weight. Reported variation is the sample standard deviation of the five per-fit ratios in percentage points. Group counts sum the windows and average the fits. Rates pool event counts. Accuracy counts timely useful packets per issued packet. Timeliness divides those uses by useful plus late first uses. Coverage counts timely loads among demand misses in the NoPF L2. Gains and losses refer to that same cohort relative to Fast. DRAM percentages compare sums of bytes per thousand instructions with the same drainage convention as the [prior study](../transfer/methods.md).

## Reproduce on Tacoma

From `gem5_neural_prefetch`, prepare the original [graph inputs and controls](../critical/methods.md) and the selected compact model images under `raw/brain/compact/plans/{seed}/winner.txt`. Existing simulation manifests pin the binary, inputs, checkpoint and model images. The numerical and regular controls used the preceding Tacoma build with the same O3 and cache parameters. Host concurrency can be reduced without changing a simulation.

```bash
source sim/env.sh
export PYTHONPATH="$PWD/analysis:$PWD/sim" NP_LOG_ROB=1 NP_LOG_OUTCOMES=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/compare.opt"
bash workloads/micro/build_transfer.sh
python -B sim/compact_extra_inputs.py --jobs 8
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/compact.opt"
python -B sim/compact_extra_live.py --jobs 12
python -B analysis/compact_extra_results.py --jobs 2
```
