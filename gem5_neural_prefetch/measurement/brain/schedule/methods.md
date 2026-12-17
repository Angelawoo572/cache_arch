# B launch and pressure diagnostics

[Research questions](README.md) · [Trial driver](../../../sim/schedule_trials.py) · [Runtime](../../../sim/np_ext/brain_path.hh) · [Shared issuer](../../../sim/np_ext/m9_engine.hh) · [Audit](../../../analysis/schedule_results.py)

## Common configuration

Each run uses five million warm-up instructions followed by 20 million measured instructions. All three diagnostics use the same eight early graph windows, checkpoints and model seed 811. The parent uses the `fixed` root cutoff from the [original completion experiment](../routing/README.md). The [generalization study](../../../sim/transfer_trials.py) uses `root_broad` and keeps its results separate.

Stride and SPP stay active. The local Indicator controls A's spatial CNN. B learns relations from committed loads, and its root Indicator considers the consumers that can share a producer read. A completing load can reuse an earlier published decision after the usual tag, age, width, need and relation checks. The parent looks ahead 32 producer strides on scaled-index relations. Supplemental launches are spaced four cycles apart. They share 96 pending-work slots and an eight-entry output FIFO. The learned path targets L2. The combined packet allowance is two handoffs per 16 cycles.

## Root permission and pressure

The `pairs` phase runs `parent` and `grant` on every window. In `grant`, every successfully scored eligible root passes. Both networks keep their original latency and compute reservations. A read still needs an eligible relation, translation, cache admission and issue capacity. The audit checks that the parent reproduces the archived execution ticks, load wait, DRAM bytes, supplemental issue, useful and late counts, and per-load wait hash.

The [pressure recorder](../../../analysis/route_pressure.hh) groups 256 committed loads into a chunk, starting in warm-up. The recorder rounds scaled measurements down to integers and saturates each field at 127. Occupancy is sampled at load retirement.

| Input | Measurement per chunk |
|---|---|
| `link` | Loads retiring while the packet allowance is exhausted, divided by two |
| `jobs` | Mean occupied work slots |
| `fifo` | Mean output FIFO occupancy times 16 |
| `ml` | Supplemental packet handoffs |
| `miss` | Loads with an observed gap or late indication, divided by two |
| `exposed` | Sum of observed exposed delays, each clipped to 63 cycles, divided by 128 |
| `pace` | Elapsed cycles divided by 32 |
| `edges` | Loads with a candidate producer relation, divided by two |

### Choosing the context model

[Offline fitting](../../../analysis/pressure_fit.py) aligns the two runs by committed-load ordinal. The input is the rounded-down mean of each channel over the previous 1, 4 or 16 chunks. Both histories receive the same target for the next interval. A positive label means `grant` took fewer cycles than `parent`. The absolute cycle difference weights the logistic loss. The offline gain estimate averages the two histories to count each interval once. Since each run uses one policy throughout, this estimate cannot tell us exactly how many cycles a policy switch would save.

Each window contributes its first half to training, the next quarter to cutoff calibration and the last quarter to selection. Boundaries align to groups of 16 chunks. The first 16 chunks of each partition supply history so labels never cross boundaries. The sweep compares three sampling periods, 2, 4 or 8 hidden units, two learning rates, two stopping epochs and three input masks. The cutoff maximizes saved calibration cycles while keeping tied integer scores together. An always-open or always-closed decision is possible.

We select the full model with the greatest validation gain over the better constant policy. Ties favor fewer MACs per load, then fewer model bytes and fewer epochs. Five offline fits of the selected shape and its matched control use the same trajectory pair per window. The [integer checker](../../../analysis/route_check.cc) compares C++ and Python scores on all three partitions.

### Live context decisions

The `context` phase runs fit 811 with all channels (`full`) and with the first four channels masked (`blind`). Both pay the same inference cost. The pressure-only mask is an offline comparison. These signals measure recent activity and progress. The network has no direct view of the DRAM controller.

The context bit can relax a negative B decision at commit or on completion. It leaves the stored root score, A's permission and B's address calculation unchanged. The eight-input MLP takes `9 × hidden width` MACs per evaluation on the shared 32 lanes. The new result becomes visible after the network delay, two reduction and register cycles, and strict next-cycle publication. A busy queue leaves the previous decision in effect. Weights remain fixed in gem5.

## Launch timing and order

The `timing` phase makes four separate changes to the parent.

| Arm | Change |
|---|---|
| `earlier` | Use 64 strides after a scaled-index grant. The gate still sees the original distance. |
| `spacing` | Allow A, root and child launch attempts one cycle apart. Keep the final packet budget. |
| `urgency` | Give the child with the shorter observed producer-to-consumer load separation first priority. |
| `exposure` | Give the child with the larger published moving average of exposed delay first priority. |

For a four-byte increasing stream at address `p`, the parent requests `p + 128` and `earlier` requests `p + 256`. Once the index `v` returns, two relations could yield `base₁ + 4v` and `base₂ + 8v`. Both priority controls overlap the comparison with root lookup. Translation, merging and cache admission can change the order again.

Exposed delay runs from the later of first issue and the preceding micro-op's retirement to observed completion. The estimator clips the interval to 0–4,095 cycles and retains zero observations. Each consumer's history follows the existing publication delay. This signal estimates when a load may have blocked progress. It cannot establish a causal critical-path contribution.

## Reading the records

For each phase, `*_runs.csv` contains IPC and hardware counters, `*_audit.csv` checks the matched loads and counters, and `*_rank.csv` reports percent changes in IPC and DRAM bytes per thousand instructions relative to the early parent. Each window gets equal weight in the geometric mean. The ranks include wins and the worst IPC change. Compare `full` with `blind` using paired IPC ratios from the same windows.

Coverage uses the original NoPF demand L2 misses. Gained and lost timely loads use Fast as the reference. Net equals gained minus lost. The launch meter counts first attempts and retry visits separately. It records wait time once at successful launch. A launch can still fail before a packet handoff. Warm-up jobs can finish during measurement, and some jobs remain outstanding at its end.

`pressure_screen.csv`, `pressure_selected.csv` and `pressure_windows.csv` contain offline estimates. Check the selected cutoff and grant rate alongside live `learned_pressure_ready`, `learned_pressure_open`, `learned_sched_relax_commit` and `learned_sched_relax_return` to see whether the model actually changed a decision.

## Reproduce on Sacramento

Run from the study root with the original graph checkpoints, archived parent executions, reference load streams and schedule-enabled gem5 executable available. Use the same executable for every phase. The worker counts control host parallelism.

```bash
set -e
source sim/env.sh
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/schedule.opt"
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps:$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

python sim/schedule_trials.py pairs --jobs 8
python analysis/schedule_results.py pairs --jobs 2
python analysis/pressure_fit.py
python sim/schedule_trials.py context --jobs 8
python analysis/schedule_results.py context --jobs 2
python sim/schedule_trials.py timing --jobs 8
python analysis/schedule_results.py timing --jobs 2
python analysis/schedule_plot.py
```
