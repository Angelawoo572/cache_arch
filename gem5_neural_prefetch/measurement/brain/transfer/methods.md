# Whole-window comparisons with a fixed neural prefetcher

[Study overview](README.md) · [Run plan](../../../sim/transfer_trials.py) · [Audit and scoring](../../../analysis/transfer_results.py) · [Figures](../../../analysis/transfer_charts.py)

## Execution matrix

Each gem5 run restores a checkpoint, warms up and measures a fixed number of committed instructions. We retain every instruction in the region of interest (ROI), including the loads that produce later addresses. Timing, memory-level parallelism and cache contention can change with the prefetcher. The measurements cover these windows only.

| Inputs | Windows | Warm-up instructions | Measured instructions | Transfer runs | Archived runs |
|---|---:|---:|---:|---:|---:|
| GAP graph applications | 8 | 5M | 20M | 80 | 56 |
| Shuffled list, search tree, chained hash, CSR gather, fixed stride | 5 | 500K | 2M | 85 | 0 |
| [SpMV](../../../workloads/micro/spmv.c) and [Jacobi stencil](../../../workloads/micro/stencil.c) | 2 | 5M | 20M | 34 | 0 |
| **Total** | **15** | | | **199** | **56** |

Each window contributes 17 executions. Fast and D32 run once each. Three learned configurations each use five training seeds (811, 1627, 3203, 6419 and 12829). The 56 archived graph runs comprise 16 [Fast and D32 controls](../groups/head.csv) and 40 [full-system executions](../dual/later.csv) selected by the `root_broad` arm. The 80 graph interventions disable one path at a time. The seven non-graph windows contribute all 119 executions directly. Each window also has a separate NoPF reference outside these counts.

| Arm | Active hardware |
|---|---|
| `fast` | Stride and SPP |
| `conventional` | D32, the conventional traversal baseline with Fast active |
| `a_only` | Fast, local Indicator and spatial CNN. B discovery, computation and producer reads are disabled. |
| `b_only` | Fast, root Indicator and B. A's bank, local queries and neural work are disabled. |
| `root_broad` | Fast, both neural permissions and both address generators |

The learned paths share 32 lanes for 8-bit multiply-accumulate (MAC) operations, eight output slots and a budget of two packets per 16 cycles. Supplemental requests target L2. D32 retains its own 32 output slots. The D32 comparison includes this capacity difference. See the [hardware accounting](../producer/methods.md#cross-study-ledger).

## Calibration and scope

The [early sweep](../dual/root_screen.csv) varied the cost assigned to granting a producer read. For each price and fit it chose a cutoff by balancing the fraction of distinct targets reached against the fraction of eligible roots admitted. The [broad setting](../dual/root_prices.json) uses the lowest price on that grid, 0.015625. Preparation checks that its cutoff reaches the maximum target count on the grid for that fit. This criterion measures reach on early samples. IPC is evaluated separately in gem5.

The Indicator uses two MLPs. One controls A's spatial CNN. The other scores a producer read for B. B uses single-head cross-attention to identify a producer. For scaled relations it looks ahead by 32 producer strides. The value returned by that read supplies the index for each consumer address. A completion can reuse a previously published permission. The [online implementation](../../../sim/np_ext/brain_path.hh) updates histories and relations while keeping network weights fixed.

Preparation checks the graph descriptors and their referenced images across all eight windows, allowing different filenames for identical content. It then checks each full descriptor against the archived graph executions. The [hash table](descriptors.csv) records the three configurations for each seed. The A-only descriptor retains an unused root image. Its audit requires zero B evaluations, MACs, root and child sends. The B-only audit checks that local compute and sends are absent.

The earlier graph windows supplied training data. Results for the later graph windows were already available when this comparison was designed. The five validation kernels were previously studied but excluded from the neural fit. The numerical kernels were added after training. No test input chooses a threshold, changes the model or selects a special online path.

## Regular stream

The [stream kernel](../../../workloads/micro/stream_mix.c) reads one word per new 64-byte line. It performs 1, 4, 16 or 64 integer mixing rounds per word. The checksum never selects the next address. Each rate has 500K warm-up and 2M measured instructions, so the number of lines consumed can differ across rates.

Use each rate's own NoPF reference. First compare Fast with NoPF, then compare the full model with Fast for every fit. A very small positive difference can reflect only a few execution cycles. Check the change in cycles, timely uses, traffic and MACs alongside IPC. The four rates each contribute Fast, D32 and five full model fits, for **28 runs** separate from the execution matrix. The [regular comparison](../../../sim/regular_check.py) writes `regular_runs.csv`, `regular_audit.csv` and `regular_results.csv`.

## Metrics and classification

The [audit](../../../analysis/group_audit.py) checks instruction boundaries, retired-load identity by ordinal, PC and virtual address, simulation manifests, per-load wait records and ROB counters. Graph NoPF IPC comes from the [conventional baseline table](../../traversal/results/windows.csv). For other inputs the NoPF capture provides the ROI boundaries and the dynamic owners of demand L2 misses.

| Measure | Denominator or reference |
|---|---|
| IPC change | 100 × (test IPC / reference IPC − 1) for the same instructions |
| Accuracy | Useful first uses divided by issued packets |
| Timeliness | Useful first uses divided by useful first uses plus late merges |
| Coverage | Timely loads among all loads that owned a demand L2 miss in NoPF |
| Gained, lost, net | On that same cohort, count transitions into and out of timely service relative to Fast. Net equals gained minus lost. |
| Recovery | Fraction of Fast's late or missed cohort made timely. Unmarked events stay separate. |
| Local and root admission | Permissions divided by scored decisions. Actual sends are counted separately. |

Packet rates pool Fast and supplemental packets. The `supplemental_` rates restrict the calculation to the extra path. A missing denominator gives a blank rate. The tables also include DRAM bytes per thousand instructions, controller queue occupancy, MSHR blocking, issue and translation counters, and MACs per committed load. DRAM statistics include gem5's post-ROI drain and use the corresponding instruction count. A change in pending ROB-head cycles alone cannot establish how many execution cycles a prefetch saved.

The first fit (811) assigns a descriptive label to each window by minimum elapsed cycles among Fast, A, B and A+B. Exact ties favor that order. D32 is scored separately. The label is stable only if all four other fits agree, otherwise the window is **Mixed**. The analysis records ties, whether Fast improved on NoPF, and whether the full model avoided a slowdown against Fast in every fit. Training seeds measure fit variability on the same input.

`windows_by_seed.csv` and `windows.csv` give individual and mean outcomes. `routing_by_seed.csv` and `routing.csv` include the marginal IPC effects of adding A to B and B to A. For `grouped.csv`, freeze group membership from fit 811. Within each suite and each remaining fit, take the geometric mean IPC ratio to Fast across those windows and sum their cycle changes. Report the mean and sample standard deviation over those four fits. No group label enters the predictor.

## Producer key comparison

The [offline replay](../../../analysis/transfer_keys.py) uses the seven non-graph NoPF captures. It reads retired values, widths, timing and demand miss ownership in commit order. For each consumer, all five fits of B receive the [same legal keys](../../../analysis/typed_b.hh). A key describes a prior producer observation, its lag and an address transform. Attention can abstain through its null score. The current NoPF L2 miss bit substitutes for live Fast feedback.

The [verification step](../../../analysis/transfer_keys.cc) runs after ranking. It searches up to 64 subsequent retired loads and 1,024 cycles, excluding decisions without a full time horizon. A trial requires a new address and a changed value at the producer PC with the same width. The predicted address must match a later consumer at the recorded lag, PC and operand width. Each key earns at most one match per offer. Future observations supply labels only.

| Output | How to read it |
|---|---|
| `key_counts.csv` | Offers per consumer. `multi` requires at least two keys. `distinct_pc` further requires at least two producer PCs. |
| `key_choices.csv` | Neural decisions and match rates by consumer and fit. `exact` tests a byte address and `exact_miss` also requires the later consumer to own a NoPF L2 miss. |
| `key_summary.csv` | Window totals and five-fit means and sample standard deviations. Rates stay blank when any fit lacks a denominator. |

For each label, `attention_pct` divides the number of matching choices by the number of offers B answered. An answer without a later match contributes zero to the numerator, including cases where a new producer value never arrived. The separate `abstain_pct` uses all offers in that scope. `abstain_with_match` counts declined offers with at least one key that would have matched.

The `separable_attention_pct` denominator includes only answered offers where every key had a future trial, at least one matched and at least one failed. This subset uses future evidence and is available only for analysis. These tests measure whether a relation repeats. They cannot establish causal dataflow, online admission, arrival time or IPC. The [value and timing analysis](links.md) separately examines the lead available at demand return.

## Reproduce on Sacramento

Start in `/home/qianruw/cache/gem5_neural_prefetch` with the archived graph runs, model images, checkpoint files and five validation NoPF captures available. The [input builder](../../../sim/transfer_inputs.py) adds the two numerical NoPF references. The [native checksums](checksums.txt) cover those kernels.

```bash
source sim/env.sh
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/producer.opt"
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps:$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
bash workloads/micro/build_transfer.sh
env -u NP_GEM5 raw/workloads/micro/spmv
env -u NP_GEM5 raw/workloads/micro/stencil
python sim/transfer_inputs.py
python sim/transfer_trials.py --prepare-only
```

Run the [regular references](../../../sim/stream_trials.py) and comparison independently after preparation. The regular figure needs only the resulting regular table.

```bash
python sim/stream_trials.py --jobs 2
python sim/regular_check.py --jobs 2
python analysis/transfer_charts.py --only regular
```

Run and audit the 199 transfer executions. The audit writes `runs_audit.csv` and joins the checked transfer runs to the archived controls and full model runs.

```bash
python sim/transfer_trials.py --jobs 4
python analysis/transfer_results.py --jobs 2
```

The two offline diagnostics can run once the seven NoPF captures exist. The key replay compiles its C++17 reader under `raw/brain/transfer`. The chart command reads the available tables in this directory and writes PNGs and `Whole-Windows.pdf`. Run it after both live comparisons to include all performance panels.

```bash
python analysis/transfer_links.py
python -Bu analysis/transfer_keys.py
python analysis/transfer_charts.py
```
