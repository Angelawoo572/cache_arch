# Reproducing the online comparison

Run the simulations on Sacramento from `/home/qianruw/cache/gem5_neural_prefetch`. The repository contains the source, integer models, calibrated settings, plotted results and checksums. The private checkpoint memory, GAP inputs, simulator binaries, complete per-load streams and per-run logs stay in the study workspace on Sacramento. Generate the workloads and checkpoints using the [simulator instructions](../../sim/README.md) if starting over. The offline programs also require the intermediate records listed in the [A](a/README.md), [B](b/README.md) and [Indicator](c/README.md) methods.

## Simulator and checks

```bash
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps:$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
bash sim/build_gem5.sh 8
python -m unittest discover -s sim/tests
python -m unittest test_bitmap_a test_typed_b test_brain_c test_brain_coverage
```

The simulation uses the same single-core x86 O3 SE hierarchy and Stride plus SPP as the [pilot](../online/methods.md). The shared hardware cap is two prefetch handoffs per 16-cycle epoch. The original conventional arms ran from an immutable copy of the previous simulator while the learned extension was compiling. The logged Fast repeat used the new binary. No control carries an active neural configuration. A clean reproduction can run all arms with the new build. The [result checker](../../analysis/brain_results.py) compares the exact ticks, DRAM traffic and prefetch issues.

| Binary used for this release | SHA-256 |
|---|---|
| Conventional controls | `451d994b022f5ae0f25acdf0300760ab861d6fcd5253a6f0a5b848a06840b95d` |
| Joint model and instrumented Fast | `7c277b2556e8efd68dbd8e217751f24bd1e4cc89bdf2991ba469605c1cfc3a9e` |

## From early selection to later tests

The release includes 1,173 distinct gem5 runs. There are 136 initial prefixes, 48 warmed prefixes, 48 full early selection runs, 744 short later runs and 197 full later runs. The latter comprise 24 deterministic controls, 8 instrumented Fast checks, 160 runs of the four learned configurations and 5 BC follow-ups. Each design-level result is computed on the matched eight-window panel. BC follow-ups are separate.

The [trial driver](../../sim/brain_runs.py) builds plain-text descriptors from the three weight files. It copies the Indicator image with only the decision lifetime field replaced. A separate transfer diagnostic restores the three pooled leads. All other held-out parameters stay fixed. Descriptor generation is deterministic. The descriptor directory is ignored by Git.

```bash
python sim/brain_runs.py control --jobs 8
python sim/brain_runs.py screen --jobs 8
python sim/brain_runs.py steady --jobs 8
python sim/brain_runs.py tune --jobs 8
python sim/brain_runs.py full --arms fast --output audit --jobs 8
python sim/brain_trials.py --jobs 8
python sim/brain_runs.py full --arms open_b --windows gap_bc_kron20 --jobs 2 --output bc_authorize
```

The job count controls simultaneous host processes. The experiments use CPU-only training and integer inference. There is no training in the gem5 loop. Each case restores an independent checkpoint with its own predictor state. The [selection protocol](protocol.md) fixes the decision rule, seed policy and separation of early and later intervals. The initial screen overlaps application startup. The warmed 5M slice still saw zero published eligible edges for BFS, BC and PageRank in the fresh-decision arm. Use the 20M early runs to choose the final setting.

To run just one full-length neural case after selection, use the following command. A separate output name keeps the complete result tables intact.

```bash
python sim/brain_runs.py full --arms joint --seeds 811 --windows gap_bfs_kron20 --output one_window --jobs 1
```

The [shared runner](../../sim/online_runs.py) hashes all descriptor and model bytes and records simulator and checkpoint file identities. Completed matching manifests are reusable. The manifest binds timing and model parameters to a particular job. The run path and statistics digests in the release refer to the original server workspace. A different build or a copied checkpoint creates a new run identity.

## What the controls isolate

| Name in the CSV files | Change from the main joint arm |
|---|---|
| `fast` | Only Stride and SPP. The instrumented repeat also writes the ordinal outcome stream |
| `step`, `conventional` | Add the established D32 stepped engine or full table traversal to Fast |
| `a_only`, `b_only` | Remove the other path and its demand on shared compute. B-only queries the gate only when an edge exists. A-only removes link context |
| `closest`, `matched` | Pick the smallest absolute base among valid hypotheses. Charge rank compute only in the matched case. Neither rule uses the learned null cutoff. The cost per rank is matched, while subsequent state and total compute can differ |
| `narrow`, `pointers` | Use width-two projections or restrict the transform set to near pointers |
| `counts` | Replace the CNN with the largest nonzero bin, one line and a two-cycle readout. The offline study also includes multi-line counts |
| `counts4`, `gate_only` | Substitute the four-line count rule at the best feasible early threshold. The latter also substitutes geometric B, keeping only the Indicator neural |
| `degree`, `depth` | Switch between one and the learned maximum of four A lines, or between one and two B links |
| `reuse` | Disable reuse when enabled. For a fresh winner use adaptive 256 |
| `open_b` | Allow valid B links after a completed gate lookup. Queue losses still apply |
| `charged`, `open` | Admit both available paths. The first retains normal scoring and reuse. The second skips scoring. Both keep state updates, the two-cycle lookup, queue and B discovery |
| `transfer` | Refit and calibrate without the test algorithm, retaining the common model families and machine settings |
| `shared_leads` | Restore pooled B distances to omitted fits. This diagnostic uses the held algorithm in lead selection |

BC received one post-selection diagnostic. High eligibility with few B requests raised a question about lost coverage. On the same long window, replay all five seeds with the decision cost intact and pass every valid B link reaching the completed gate. Compare it with the paired locked design. This follow-up cannot select a new configuration or stand in for the eight-window comparison.

Short-window controls compare mechanisms at the same offsets and duration. They cannot replace the longer end-to-end experiment. The first two extra long diagnostic arms began with seed 811. The first pair raised questions about both model transfer and the cost of learned ranking. We completed both arms for all five original seeds with the design unchanged. We also repeated the B-only ablation across all five seeds at full length after its short result. Each arm is paired with the joint network at the same seed. With A disabled, a missing B edge can skip the gate. This measures the cost of keeping a local path in the machine, including the extra gate queries. Inference, service, translation, duplicate suppression and issue timing are active in all learned cases. Each charge models a design assumption. A hardware implementation would need a pipeline, SRAM ports, arbitration and a physical timing study.

## Scoring and figures

```bash
python analysis/brain_opportunities.py
python analysis/brain_storage.py
python analysis/brain_coverage.py
python analysis/brain_overlap.py
python analysis/brain_results.py
python analysis/brain_fanout.py
python analysis/brain_fanout_plot.py
python analysis/brain_diagram.py
python analysis/brain_selection.py
python analysis/brain_charts.py
python analysis/brain_flow.py
python analysis/brain_case.py
python analysis/brain_book.py
```

IPC is measured from the exact committed instruction count divided by elapsed cycles between ROI callbacks. DRAM bytes per thousand instructions use the separate instruction count from the complete gem5 statistics interval. The small drain is counted there. Queue and MSHR occupancy are sampled on L2 demand events. These observations are weighted by event count when pooled. The array utilization estimate divides scheduled MACs by 32 times elapsed cycles. Work charged in the final cycles may complete outside the interval. Tagged first uses, queue occupancy and issued counts can include effects from warmup.

For each seed, each workload contributes equally to the geometric mean of IPC ratios or DRAM intensity ratios. Summaries use the arithmetic mean and sample standard deviation across training seeds. A single-run control has no measured seed variance. Workload rows average training seeds within one workload. These are repeated fits on the same executions. The spread cannot estimate uncertainty over arbitrary new programs.

The coverage join uses one observation per committed load, including split loads. Check every PC and virtual address and use the same no-prefetch L2 miss cohort in all arms. First-use gains and losses are counts summed across windows. The residual-site table requires all five seeds to agree on the highest residual count PC in each window. It joins this PC to the earlier expression with the highest residual stall weight at that instruction. Expression labels are used only in analysis. [Coverage definitions](coverage.md) and [overlap with D32](overlap.md) distinguish timely first uses, late merges, repeat misses and other outcomes.
