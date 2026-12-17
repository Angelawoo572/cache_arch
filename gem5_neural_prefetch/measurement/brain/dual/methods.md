# Predicting a future producer element

[Results](README.md) · [New observer](../groups/methods.md) · [Earlier field labels](../routing/positions.md) · [Figures](Consumer-Forecasts.pdf)

## Three decisions at different times

Fast (Stride and SPP) remains active. At commit, the Indicator can allow local A, a B root, both or neither. This experiment changes the local permission and the index forecast independently. It keeps B's [typed relation learner](../../../analysis/typed_b.hh), the pooled root score and the early launch path. Each fit runs across programs without workload IDs or PC-specific thresholds. PCs still tag the history and relation tables.

1. **Which dependency exists?** B scores producer candidates from committed observations using cross-attention and a null alternative. Repeated address evidence establishes a usable transform. A shared read can have two destinations. Direct pointers and bitmaps retain the existing lead.
2. **How far ahead should we read?** For a scaled relation the [decoder](../../../analysis/dual_plan.hh) scores twelve future positions from one or two consumer records. At producer address `v` and signed byte stride `s`, the hardware reads `v + s × d`. Two leads may point into one cache line but yield distinct indices.
3. **What addresses should we issue?** Only the actual returned bytes supply the field value. Apply the learned base and shift for each consumer. The issuer handles translation, duplicates, queue capacity and issue spacing. The candidates can arrive late or expire.

The neural models learn offline. At run time a load can change published history, gap counts, the spatial histogram, use feedback, the discovered edges and a cached launch decision. A local decline on an empty bank can leave an observation anchor. No declined query can create a positive prefetch hit. The live predictor never reads our ROB logs, future service times or group labels.

## Data and decoder

We reuse [shadow field records](../../../analysis/route_field_data.py) collected before grant and queue checks. The shadow executes the earlier B and charges A computation while suppressing A packets. [Pairing](../../../analysis/dual_data.py) requires the same trigger ordinal and compatible producer fields. A secondary offer cannot become a primary example. Only scaled edges are logged. Each row contains sixteen signed bytes.

| Source | Inputs |
|---|---|
| Producer | Need, service, interval, stride magnitude and previous distance |
| Relation | Support, scale and recent B uses by this consumer |
| Consumer | Interval, service, need, late, Stride and SPP counts, age of last access and age of last gap |

The value of a later matching producer, the consumer base and its shift define the candidate line for offline labeling. A positive requires a matching future producer address, PC and width, followed by a consumer load at that PC and line with time for service. The [labeler](../../../analysis/route_field_labels.cc) excludes split fields and keeps the largest slack per lane and lead. The prediction horizon is 1,024 cycles and cannot cross a split. The first 75% of each early window supplies training. Its suffix supplies calibration. [Later samples](samples_2.csv) test transfer in time on previously studied programs. Each split samples up to 16,384 triggers uniformly per window. Only [training](samples_0.csv) adds positive examples. A row without a feasible target counts in the evaluation.

Slack equals shadow demand issue time minus shadow trigger time, Fast root service and Fast child service. Training requires at least 32 reference cycles of slack. The three objectives give one credit to a Fast gap, its observed Fast pending cycles, or those same cycles restricted to gaps that also remain in the shadow. Divide by the number of qualifying sampled offers for that same dynamic load within its window. The [loss](../../../analysis/dual_model.py) applies weighted cross entropy over the joint set of valid lane and lead choices. All-zero queries supply no rank target. The existing root gate controls abstention.

For consumer row `x` the shared encoder produces `e = clip(Wx + b)`. A linear projection of `e` gives twelve logits. Each attention head projects a two-dimensional query and key per consumer and twelve values. For each query, apply softmax to the scaled query-key dots across the valid rows. Add its weighted value vector to the direct logits. With one valid row the value projection is unconditional. Two rows allow self-attention between consumers. This is a single feed-forward decoder, with no autoregressive loop. B's earlier cross-attention over candidate producers solves a separate task.

The **sum** rule maximizes the sum of the two lane logits for a common distance. The **max** rule takes the largest individual logit. Neither quantity is calibrated in cycles. In **split** mode each lane chooses independently. When the two leads differ the second lookup is scheduled one cycle later and competes for the same resources. If either plan is accepted at completion, commit skips that trigger, even if the sibling failed.

[Screening](screen.csv) compares 288 combinations using the first seed. It varies heads (0, 1, 2), hidden width (4, 8), the three labels, Adam learning rate (0.005, 0.01), epochs (6, 12), sum or max, and pairs only or all eligible events. Batch size is 1,024. The twelve leads come from the [previous grid](../routing/positions.md). Calibration adds the model's fresh delay and counts distinct Fast pending cycles reached. Ties prefer more timely targets, lower total delay and narrower layers. We keep the best [policy in each family](policy.json) and fit five seeds. [Integer C++ scores](../../../analysis/dual_head.hh) must match Python for every exported calibration row. The [later check](later_images.csv) reloads the same images.

### What exactly is controlled?

* [Matched models](../../../analysis/dual_matched.py) retrain with the simple scorer's label, width, optimizer, merge and query set. Only the number of attention heads changes. Compare only true two-consumer queries. Native timing adds the respective 13, 24 or 35 cycles. Equal timing adds 35 to each. The first-row readout can still attend to the other row. The independent control reruns each lane alone and combines the outputs at the same cost. Zero heads must give identical logits. Split reports separately scored leads.
* The [constant control](constant_screen.csv) was added **after** observing the later lead distribution. Its value maximizes early pending exposure with the shared MLP's cost. The live control executes the same network but maps every winning index to the chosen distance. It cannot enter the early IPC ranking.
* [Live trials](../../../sim/dual_trials.py) run the unchanged fixed completion policy, each separately calibrated family, the newly trained local gate, split and joint. Split and joint use the highest-ranked attention family on the early screen. Joint also switches the local gate. The [early IPC ranking](early_rank.csv) uses seed 811 across all eight early checkpoints. IPC ties use worst-window IPC and then traffic. The later parent replay checks one seed. The six changes and seven diagnostic variants each run five seeds. A family comparison includes changes in training objective, aggregation, latency and eligibility. The matched ablation above isolates head count offline.

### Are the learned attention weights responsible?

After the first early BFS Urand comparison, we added two controls for the two-head model. They run separately on all eight early inputs and appear in the later matrix. Neither can affect the early choice. Both still run the decoder, reserve the same compute per invocation and observe publication times. Feedback can change subsequent requests and work counts.

* `charged` maps every logit to the original lead in the fixed policy. Comparing it to the ordinary parent estimates the cost of invoking the extra mechanism at the original lead. Comparing the two-head policy with `charged` tests the effect of changing the lead.
* `uniform` uses exactly the same exported projections and replaces every two-key attention lookup by a 50/50 mix. The [check](../../../analysis/dual_uniform.py) verifies unchanged single-consumer logits for every exported fit in calibration and the later sample. The [audit](uniform.csv) counts changed pair rankings. The comparison isolates content-dependent weighting within the frozen decoder. It does not retrain a model for a uniform mean.

The later `short` diagnostic tests the other constant highlighted by the BFS Urand result. It takes only the position from the [prior geometric early winner](../routing/advance.json), 16 steps. It holds spacing and the two-head compute and reuse mechanism fixed, just like `charged`. The historical 16-step configuration used different spacing. We included this additional comparison before launching later trials.

### Can changing the cutoff explain the gain?

The [price sweep](../../../analysis/dual_cutoff.py) reuses the archived root MLP. On the early sample each unique reachable target counts only once. Select the highest threshold maximizing the fraction of distinct targets reached minus a price times the fraction of eligible roots admitted. The six prices halve from 0.5 to 0.015625. The two shared settings reproduce the previous thresholds. At 0.25 the model admits 90,889 roots and reaches 6,000 of 6,220 targets on average. The elbow at 0.125 maximizes the normalized gain in targets minus the normalized increase in admissions above the existing point. The broadest setting uses the lowest price on this grid. Both later comparisons change only the root cutoff. [Counts](root_screen.csv) · [Selection](root_prices.json)

The charged rules arm opens both cutoffs, ranks A's bins by observed mass and uses the geometric producer rule. It retains the parent's nominal reservations. A separate [gate and scorer experiment](../producer/README.md) removes these computations as well.

## Local permission

The [local Indicator study](../../../analysis/dual_gate.py) uses the earlier spatial plan and shadow labels. A timely positive names a residual gap with service plus 25 cycles to spare. The pending-weighted variant also requires the corresponding Fast load to have blocked retirement after issue. Credit shares that load's pending cycles among matched queries. Positive and negative classes are balanced for training. These scores rank candidates and need their own calibration.

The [sweep](gate/ranking.csv) varies five input sets, two labels, widths 2, 4 and 8, both learning rates and both checkpoints over five seeds. It optimizes the fraction of distinct pending cycles reached minus the original price of 0.25 times the fraction admitted. Ties use pending average precision, MACs and epochs. [Original and matched-shape models](gate/manifest.csv) separate the effects of training label and inputs. The selected eight inputs are current service, access interval, recent B uses, spatial witnesses, peak bin mass, occupied bins, byte step and presence of a relation. [Equal admissions](gate/summary.csv) rank later queries retrospectively. The live threshold is always from the early window.

## Timing and cost

The [live path](../../../sim/np_ext/brain_path.hh) reserves compute on 32 shared byte MAC lanes. A new decoder call occurs at commit on a granted scaled root. A pending cached lead or busy compute path falls back to the prior distance at commit. Early completion may only consume an older, already published matching decision. Late forecasts still face the issue queue. Reused and fresh forecasts can both split. Disagreement counts only fresh pairs. Second counts admission of a second plan, which may never send a packet. Reported mean lead covers the primary lane including fallbacks. Fresh delay includes waiting for compute.

[Storage](cost.csv) includes integer weights, biases, shift counts, a 128-byte softmax table when needed, lead bytes for 32 entries and eight in-flight work areas. The parent keeps the maximum need after pooling. The decoder also keeps both 16-byte edge inputs for each of eight pending decisions, adding 256 bytes. Normalization and reduction are pipelined. We use signed bytes, integer accumulators and rounded shifts. The paired softmax uses a lookup on the logit difference. The MAC estimate charges a three-byte difference for the value mixture. Eight reservations bound initiation, and their service intervals can end before the associated result is ready. Packed state is an estimate, without SRAM port, energy or physical timing validation.

[Result checks](../../../analysis/dual_results.py) compare committed PCs and virtual addresses, stream hashes, run manifests, counters and disjoint fresh/reused/pending/busy states. Fixed control replays must also reproduce the previous execution. [Group methods](../groups/methods.md) describe the ROB measurements. All IPC ratios are geometric across windows within a seed, followed by the mean and sample standard deviation across seeds. Counts sum over windows first. Raw simulation logs stay on Sacramento.

## Reproduce on Sacramento

Start in `/home/qianruw/cache/gem5_neural_prefetch` with the [routing artifacts](../routing/methods.md), [field captures](../routing/positions.md) and [group runs](../groups/methods.md) in place. The recorded reference and decoder runs used saved simulator images. To repeat on a new build, select its executable before each simulation phase and retain all new manifests together.

```bash
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps:$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/group_rob.opt"
python sim/dual_reference.py --jobs 4
mkdir -p raw/brain/dual
g++ -std=c++17 -O3 analysis/dual_check.cc -o raw/brain/dual/check
python -m unittest test_dual_data test_dual_model
python analysis/dual_data.py
python analysis/dual_fit.py --jobs 3
python analysis/dual_gate.py --jobs 2
python analysis/dual_data.py --later
python analysis/dual_fit.py --later
python analysis/dual_gate.py --later
python analysis/dual_matched.py --jobs 2
python analysis/dual_constant.py
python analysis/dual_uniform.py
python analysis/dual_cutoff.py
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/dual.opt"
for phase in early probe later
do
    python sim/dual_trials.py "$phase" --jobs 8
    python analysis/dual_results.py "$phase" --jobs 2
done
python analysis/dual_charts.py
```

The saved decoder build has SHA-256 `b299c739540fba64be48f1653b9a53d9889793ebead98ac108a96e0322e0edbe`. The figure script reads published tables and needs no gem5 build.
