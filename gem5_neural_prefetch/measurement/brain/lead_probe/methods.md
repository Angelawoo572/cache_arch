# Distance selection experiment

[Findings](README.md) · [Prior query study](../query/methods.md) · [Gate implementation](../../../analysis/qgate.hh) · [Walk implementation](../../../sim/np_ext/query_path.hh)

## What is held constant?

Every run uses Fast (Stride and SPP), the original B and its gate, the prior temporal A, and the field MLP from the [joint experiment](../compare/README.md). The query branch reads from a 256-entry prefix table at depth four and allows 16 concurrent walks, up to 24 levels each. Key reads and node reads use actual values. A and B share inference resources, translation, the L2 port and issuer. The original query lead gate here is the **revised** six-distance gate with unique-target calibration. The comparison-based BST walker stays off in this study.

All measurements use the same prepared x86 O3 checkpoint per input and 500,000 warm-up instructions. Parameter selection uses the two earlier training inputs and the first million measured instructions. The four branching test inputs use two million measured instructions each. These are the inputs on which the earlier query branch issued key reads. Neither their scores nor the behavior of the other 17 inputs enters selection. Every policy uses the five model seeds from the prior study.

## Check what the old network learned

The [label audit](../../../analysis/lead_probe_labels.py) reconstructs the original training and validation data. It identifies a destination by the training stream and the sum of source ordinal and lead. A single source has six possible destinations. Comparing the actions on a common destination requires comparing *different sources*. Restrict to the intersection of destinations reachable at all six leads. For each lead, sum the original timely-hop credits there. Compare with the sum of the per-destination maxima. This is conditional replay under the original label assumptions. We also retain the unaligned and unique-calibrated results in [labels.csv](labels.csv).

The [logit audit](margins.csv) reloads each deployed integer network. The eleven context fields encode the latest and smoothed intervals between keys, service time, previous peak latency, prior depth, root fanout, discriminating bit count, support, stability, absolute stride and second-level fanout. The last input is the candidate distance clamped to a four-bit value, so a distance of 16 uses code 15. For each observed context it checks whether the six scores increase, identifies the winning margin over the other options, and applies the actual cutoff. A second diagnostic replaces all context vectors with the most common vector in that split and counts action changes. This happens after the detector has marked a stream eligible. It says nothing about removing the detector, and an empirical ordering over these observations does not establish monotonicity on every possible input.

## Sweep actual lookahead

[The original gate sweep](../../../analysis/lead_probe.py) always runs the entire lead MLP and waits for its result. A fixed control replaces the final decision, including any skip, with a specified distance. Lead zero starts from the current key. A positive lead projects the observed stride that many key positions forward. An intended launch can still fail through finite resources. The fixed comparisons isolate scheduling and do not measure the compute savings of removing a network.

The [90 early runs](screen_live.csv) test the trained six-distance gate and eight constants (0, 1, 2, 4, 8, 16, 32 and 64) on two inputs by five fits. We select the best fixed lead by geometric mean IPC relative to the trained gate across all ten pairs. The full controls include the trained gate, forcing its modal choice of 16, and forcing the best early distance.

## Can the gate use a wider range?

We extended the search to the same eight actions. Log-spaced codes 0, 2, 4, 6, 8, 10, 12 and 14 fit within a four-bit field. The MLP reads the same eleven history and structure features plus a candidate code, and a calibrated threshold permits skipping. All variants are integer at inference. At hidden width *h*, one shared 11-input projection and eight separate lead and output terms cost 27*h* MACs. The [model cost](chosen.csv) uses 32 MAC lanes, eight activation lanes and a three-cycle maximum tree. The state estimate includes the packed input, eight scores, activations and shared partial sums. The hot path pays for the full projection even for masked inputs.

The [event collector](../../../analysis/lead_probe_data.cc) reuses committed Fast loads from the earlier query study and calls the same stream detector. As in the previous offline study, we treat the recorded loads as eight-byte operands. Online gem5 uses actual widths. It records candidate features, key service, issue time, residual status and subsequent linked hops. The fitting code uses the first three quarters of each training trace. It reserves the final quarter for calibration and drops examples where the farthest target or its following query crosses the split. A valid target must have the projected address at the original key PC. This leaves fewer samples than in the six-distance study.

A [training experiment](../../../analysis/lead_probe_fit.py) checks whether the deadline estimates need to change after the CPU speeds up. It retains the original label's modeled costs, including 12 initial cycles, five plus measured service for a future key, 23 plus service per hop and an average over zero or 30 additional cycles. We compare four timely-gain-per-read targets. The first uses the original issue times. The second scales every source-to-demand interval by the measured geometric mean IPC ratio of lead zero to the incumbent on the training prefixes. This is a global stress test. It assumes all intervals contract by the same amount. The third weights those compressed gains by each distance's mean early IPC divided by the best early IPC. The fourth uses the normalized positive IPC margin above the incumbent. These priors are shared by all inputs. They convey no workload ID to the runtime model.

The [330 fits](fits.csv) include three widths, two learning rates and 48 or 128 optimization steps for the four targets. Longer 384-step runs use 0.04 and the two throughput-weighted targets. After observing midstream changes of distance, we also tested masking the inputs. The layout variant keeps both fanouts and the number of discriminating bits. The history variant also keeps smoothed inter-key interval and prior depth. Both retain the candidate code. These follow-ups use 128 and 384 steps, learning rate 0.04 and throughput-weighted credit. For each mask the fitter zeros the excluded model weights. Features, weights, hardware costs and logits are checked against the [integer C++ implementation](../../../analysis/lead_probe_check.cc) for every selected width and seed on validation data and 1,026 extra contexts. The [checks](parity.csv) include all eight logits and final actions.

Each calibration cutoff maximizes twice the unique credited gain divided by the sum of available gain and attempted reads. Validation uses compressed-time, throughput-weighted gains with equal contribution from each training input. Duplicate launches pay full cost and receive at most one gain per destination. At each width the best mean validation score wins, breaking ties by smaller fit SD. The [32 early simulator runs](wide_screen_live.csv) include all three width winners on both training inputs across five seeds and two repeat checks on the new binary. The two repeats must reproduce the original first-seed cycle totals. The [best width](wide_screen.csv) is chosen by mean paired IPC on the training prefixes, with smaller width preferred on ties.

## Verify the full test

The [outcome audit](../../../analysis/lead_probe_results.py) checks the manifest of each run, joins every committed load by ordinal, PC and byte address, and verifies the ROB counters against the per-load log. It checks that the incumbent and the prior joint query study agree in cycles, timely outcomes and per-load ROB pending counts. IPC and DRAM comparisons use geometric means of paired ratios. The sample standard deviation in percentage points describes variation across the five per-fit geometric means. Accuracy divides timely useful packets by issues. Timeliness divides timely uses by timely plus late first uses. Coverage counts timely loads among original NoPF misses. Rates pool counters over all measured inputs. Aggregate counts sum across the indicated inputs and average over fits.

## Commands on Tacoma

Run from the study directory with the prior checkpoints, temporal traces and model images available. The archived binaries identify which simulator versions produced the two sets of measurements.

```bash
source sim/env.sh
export PYTHONPATH="$PWD/analysis:$PWD/sim" NP_LOG_ROB=1 NP_LOG_OUTCOMES=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl" MPLBACKEND=Agg
export QUERY_CONTROL_BIN="$CACHE_ROOT/.runtime/brain/wide.opt"
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/compare.opt"
python -B analysis/lead_probe_labels.py
python -B analysis/lead_probe.py screen --jobs 12
python -B analysis/lead_probe_fit.py --jobs 4
python -B analysis/lead_probe_verify.py
python -B analysis/lead_probe.py transfer --jobs 7
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/compact.opt"
python -B analysis/lead_probe_wide.py screen --jobs 7
python -B analysis/lead_probe_wide.py transfer --jobs 7
python -B analysis/lead_probe_results.py
python -B analysis/lead_probe_plots.py
```
