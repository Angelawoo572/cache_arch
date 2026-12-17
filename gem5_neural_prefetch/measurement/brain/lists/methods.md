# How we tested routing, address lists and cache placement

We changed three decisions in sequence. When should the system pay to consider A? If a producer serves several consumers, which addresses can B generate from the same value? Once ML has an address, where should it go?

## What stayed fixed

The [original neural study](../README.md) chose the models and the [joint execution settings](../finalists.csv). This experiment uses the same three integer networks for each training seed. The 12-input Indicator has eight hidden units, three action scores and three timing logits. Decisions live for 1,024 cycles in this configuration. A uses a five-tap spatial CNN over eight distance bins. B compares up to eight candidate positions against a four-dimensional query and a learned null. It requires two confirmations. The direct, scaled and bitmap leads are 8, 32 and 2 producer occurrences.

[Input and label definitions](../design.md) · [Weights for A](../a/models/) · [Weights for B](../b/models/) · [Indicator weights](../c/models/)

A commit updates causal state. Weights stay fixed. The same 32 MAC lanes serve the three networks. A fresh Indicator lookup takes two cycles before any extra descriptor reads, followed by eight cycles for the MLP when it needs to run. Reuse skips the MLP. The local head adds nine cycles if admitted. Claims on the shared compute port may delay either path. The ready queue for learned requests has eight entries. All prefetchers together have two packet handoffs per 16 cycles. A four-cycle interval also limits learned requests. Each proposal expires after 1,024 cycles.

## What can trigger the Indicator?

The original joint system could pay to query A even when the local head would abstain. We now record one bit per published observation of a PC. A bit is set when the access shows a gap, a late prefetch or a tagged ML use, and moves forward by at most the CNN's address span since the previous published access. We keep the last eight bits. An eligible B relation can always trigger a query. A can trigger one when the count meets the chosen minimum. If neither qualifies, both models still update their histories. The eligibility check also applies on a decision cache hit.

The [calibration](../../../analysis/list_gate.py) reads archived samples from the earlier Fast-only run. For each head, choose the score cutoff that maximizes the fraction of distinct reachable targets covered minus a price times the fraction of opportunities admitted. A target counts once even if several queries would reach it. Use all decision positions as A's denominator and linked positions as B's denominator, including positions filtered out before scoring. Break ties with the higher cutoff. Keep the joint cutoff fixed. Prices 0.25, 0.5, 1, 2 and 4 and witness minima 0, 1, 2 and 4 are diagnostics alongside the original cutoffs. The five seeds use independent images. Later records only evaluate the resulting choices. This replay estimates opportunity on a fixed stream. It lacks live interference and queue contention.

The [trial matrix](../../../sim/list_trials.py) tests twelve configurations in full gem5 on eight early windows with seed 811. Each row below leaves all other settings at the two-consumer, support-ranked B configuration.

| Run name | What changed |
|---|---|
| `single`, `pair`, `four` | Keep and output up to one, two or four consumers. A is disabled |
| `one_out` | Remember two consumers but generate only the first address. A is disabled |
| `need` | Prefer the consumer with more recent gap evidence, with support order breaking ties. A is disabled |
| `all_a`, `local1`, `local2` | Enable A with zero, one or two witnesses. Keep original cutoffs |
| `broad`, `relaxed`, `balanced`, `strict` | Require one witness and recalibrate both head cutoffs at prices 0.25, 0.5, 1 or 2 |

Choose by the geometric mean of IPC, then lower geometric DRAM bytes per thousand instructions, fewer total MACs and name. [Policy](policy.json) records both the unrestricted winner and the best choice capable of producing a list. The latter answers the address-list question. Use the same ranking for [destination](destination.json) on three more sets of eight early windows, with the list policy fixed. The earlier [eight-arm screen](selection.json) precedes threshold calibration in the live trial sequence. Only the twelve-arm ranking chooses the list policy.

## How does B produce a list?

1. At consumer commit, [attention](../../../analysis/typed_b.hh) scores earlier producer values and plausible address transforms against a null option. The selected relation enters a delayed verification queue. A new supporting example must change both the root and the value. A conflicting transform for the same consumer reduces its support. A distinct consumer can occupy a separate slot. Replacement uses the oldest confirmation when all slots are occupied. The 16 producer tags are shared.
2. At producer commit, filter out missing, unconfirmed and incompatible relations. Order the rest by support or recent need. The first entry supplies the consumer context to the Indicator. Only consumers sharing the same predicted root and lead can use that permission. Count other leads separately. The implementation does not queue a second root for them.
3. One [Indicator decision](../../../sim/np_ext/brain_path.hh) authorizes the ordered list. It charges one cycle per extra admitted descriptor at lookup, and one more for a multiple-choice need comparison. The cache key includes the ordered first-hop descriptors. Consumers do not receive separate neural usefulness scores.
4. Predict the future root as the current producer address plus its signed byte step times the selected lead. Read a real cache field after translation and data return. [Traversal](../../../sim/np_ext/m9_engine.hh) applies one transform per cycle with a two-cycle result delay. Equal virtual lines merge, preserving distinct downstream fields. Every branch consumes an existing job slot from the 96-slot pool. A second hop can follow a saved continuation. Each child must still pass translation, duplicate checks, issue contention and expiration.

For example, in the earlier [BC trace](../fanout/site.csv), producer `0x4043e1` supplies a value that can select two different arrays. The two observed formulas are `0x82ac70 + 8*v` and `0x17e9050 + 4*v`. These observations describe one window. No PC or array base from the study appears in the predictor.

## Which cache receives each request?

| Parameter | A | B root and intermediate fields | B final lines | Charged field access |
|---|---|---|---|---:|
| `L2` | L2 | L2 | L2 | 10 cycles |
| `LLC` | L3 | L3 | L3 | 20 cycles |
| `LEAF` | L3 | L2 | L3 | 10 cycles |

[gem5](../../../sim/np_ext/np_m9.cc) attaches a passive request port at L3 when required. It uses the shared queue and budget. The private 512 KiB L2 has 32 MSHRs. The 2 MiB L3 has 64. A request aimed at L3 already resident in any cache can be redundant even when an L2 request could still promote the line. The read path prefers a newer upper-level copy and charges the configured field access delay. Stride and SPP retain their existing locations. Different arrival times change state, so the three configurations need not issue equal numbers of requests.

The experiment models cache, translation, lookup, arbitration and issue timing. It assumes a dedicated field read path and access to private residency information. It does not model a physical wire to a distant LLC slice, an RTL implementation, power or multicore interference. The [field ledger](storage_detail.csv) keeps A provisioned even on bypass. The [totals](storage.csv) give a design sized to the chosen maximum and a common fully provisioned four-output design. The extra L3 feedback directory costs 176 bytes. Cache arrays, native prefetchers, simulator bookkeeping and debug logs are outside these totals.

## How to read the later results

Each run restores a separate GAP checkpoint, executes 5M warm-up instructions and measures 20M instructions. The held windows are later intervals of the same workloads. They were used in previous studies, so this is a follow-up on familiar workloads. There is no claim of transfer to a new application. Each of the three destinations, the A toggle and the one-output control runs on all eight windows for each of five training seeds. The two controls use L2. The A toggle changes only eligibility and the resulting resource use. If A was off, the alternate threshold is the highest-ranked positive witness count among the original choices. The one-output arm keeps the chosen table, ordering and thresholds.

Two additional L2 controls separate the effect of lowering B's cutoff from remembering another consumer. `recut` has one relation and the new cutoff. `retained` applies the new cutoff and keeps two relations with a one-output limit. Both disable A. Neither can affect early selection. Combined with `toggle_a`, `one_line` and `l2`, they form two paths from the original B-only model to the selected design. The [effect checker](../../../analysis/list_ablation.py) verifies that both paths reproduce the measured end-to-end change for every seed and window using the product of ratios.

The eight `legacy` reruns use seed 811 with one slot and A off. They must match the earlier B-only run in ticks, DRAM bytes, ML issues, both native issue counts and MACs. They are included in [later.csv](later.csv) and [check.csv](check.csv) once each. Count them once for the experiment. The eight-window Fast, D32, original joint and B-only baselines are the same [controls](../control.csv) and [five-seed trials](../full.csv) as before.

* [IPC and traffic](summary.csv) are paired geometric changes per seed, then the arithmetic mean and sample standard deviation over seeds. DRAM includes controller reads and writes over the statistics interval including drain. The denominator is that interval's instruction count. Queue and in-service means use the recorded pressure samples. Cache misses and replacements are per thousand instructions. A replacement need not evict useful data.
* [Actions](seeds.csv) separate eligible loads, completed decisions including reuse, permissions, root plans, distinct extra first-hop addresses admitted for processing, and actual packet issues. The denominator of each grant rate is completed decisions eligible for that path. Both grants can count on the same decision. A zero denominator gives a displayed rate of zero. Count `list_children` before physical translation and final queue filtering.
* [Coverage](coverage.csv) matches every committed load to the verified Fast stream by ordinal, PC and VA. The cohort is the same original no-prefetch L2 misses. Gained and lost refer to private L1D/L2 first uses relative to Fast. `marked_l3` counts committed loads with an ML first use at L3. Those loads often still missed in L2. `any_mark` takes a union and handles overlap, including split loads. It measures reach across levels and says nothing about equal service time. A late fragment wins over a hit at its own level.
* [Per-PC data](sites.csv) include the leading ten sites for gains, losses, remaining misses or late accesses, and L3 uses, plus the sites from the earlier fan-out study. A row can be present for only some seeds. Use the intersection or require five observations before taking a five-seed mean.

## Accuracy, coverage and timeliness

[Quality](quality.csv) includes both all prefetchers and the supplemental engine alone. For each seed, sum the counters across the selected windows before dividing. The reported variation comes from the five independent training seeds. The deterministic controls use one run per window.

| Metric | Numerator | Denominator |
|---|---|---|
| Useful accuracy | First marked demand uses after fill | Issued packets |
| Demand match | First uses plus first late merges | Issued packets |
| Timeliness | First uses after fill | First uses plus first late merges |
| Private timely coverage | Committed loads with timely private first use | Original NoPF L2 misses |
| Private gap coverage | Fast late or missed loads now timely in L1D or L2 | Fast late or missed loads among the original misses |

Packet counts are ROI events. Some packets cross measurement boundaries, or serve speculative demand, stores or a dependent prefetch. A root used internally by B may have no marked demand first use. The packet rates describe observed demand interactions at the target level. The two coverage measures instead use completed loads and always include interactions with both Fast engines, even in the supplemental rows. A direct L3 use does not qualify as a private timely use.

## Which loads did each change reach?

[The overlap analysis](../../../analysis/list_overlap.py) matches four live L2 runs at the same seed on the same original misses where Fast was late or missed. Begin with the new B threshold, two stored consumers, one output and A off. Consider the subset that lacked a timely private use in that configuration. For each load, check whether adding A alone, allowing a second output alone, or enabling both made the load timely. Each row in [overlap.csv](overlap.csv) partitions this subset into five groups.

| Field | Observed result |
|---|---|
| `a_only` | Adding A worked, expanding B alone did not |
| `extra_b_only` | Expanding B worked, adding A alone did not |
| `either` | Each change worked separately |
| `joint_only` | Only the combined configuration worked |
| `no_timely` | None of the three variants had a timely first use |

The first three groups can lose coverage when the two changes run together. The separate `not_retained_together` counter measures that interaction. These are system-level comparisons. They do not identify which prefetcher supplied a particular hit, or how early the other path could have arrived. The D32 comparison uses the full Fast residual set before conditioning on one-output B. It verifies each [D32 stream hash](../overlap_audit.csv).

The suffix `_cycles` weights each load by the original Fast interval from reaching the ROB head to data return, clipped at zero. This quantifies exposure on a fixed execution. Direct cycle savings cannot be inferred from it. The coverage detector and the per-request training feedback use distinct late-merge accounting. We keep the audited coverage detector for all contrasts and count disagreements with the feedback bits separately. No future outcome or stall weight reaches the online datapath.

## What would change if A learned the remaining misses?

The [paired analysis](../../../analysis/list_residual.py) starts with the original NoPF misses. A strict target must still be late or missed with Fast alone and with Fast plus the two-output B. Class 3 includes ordinary or unmarked hits and is outside this target. Measure what became timely when adding A, what was lost among previously timely outcomes and changes involving class 3 separately. This design isolates the effect of enabling a path on the whole system. Issuing a local packet is only one of the ways that change can occur.

### Supervised data

We also ran the same two-output B with A disabled in **40 early gem5 trials**, one per seed and workload. [Local data preparation](../../../analysis/local_data.py) checks the dynamic load ordinal, PC and VA against Fast in every trial. Only the target uses the B outcome. The network has no input for whether B will eventually be timely.

* Use the [original sample positions](../../../analysis/distance_data.py), an earlier gate and one fixed history of prior actions. Each of eight windows contributes 8,192 positions per split. Training stops a full horizon before calibration begins. No positive demand ID crosses that boundary. The test split uses later windows. The logged distance counts and past returns are common across variants. They do not evolve in response to a newly fitted model.
* Test the first available line in each four-line bin, after excluding the previous four logged proposals. A blocked bin consumes its rank without generating a proposal. Only an exact address that can complete the sole missing fragment of a load is eligible. For a matched timing comparison, charge a fresh lookup (2 cycles), Indicator (8), CNN (9), one extra readout cycle and the same 1 + 3 + 1 cycles for result delivery, translation and handoff. Use the later of this time and the archived slot. The resulting time must meet the recorded deadline. The probe omits new queue contention and does not simulate further issuances.
* Training includes sampled gap opportunities whether or not they belonged to the original NoPF cohort. Reports include a separate count for the original misses. Even this second count only considers sampled executable opportunities. Comparing this count to full-window coverage as though they shared a denominator would be misleading.
* The three labels use the same addresses and times. `prior` excludes needs already covered by the earlier producer or fill replay. `fast` requires a recorded late or missed outcome under Fast. `residual` additionally requires the same failure with the new B active. Split one unit per demand among its eligible sampled opportunities. Reweight onset and recurring opportunities to have equal total weight as in the prior CNN. The `prior` control is a refit with this shared-credit procedure. The deployed CNN had a different training schedule and credit assignment.

### A small change to the distance scores

[The refit](../../../analysis/local_design.py) preserves the five-tap convolution over eight normalized counts. In the shared model, the useful fraction, signed byte step and current service add the same scalar to every score. They affect the cutoff decision but cannot change the order. In the other models a second scalar can move the peak toward nearer or farther lines. For a zero-based distance bin b, the integer comparison is

```text
score[b] = 8 × (convolution[b] + common) + (2b + 1 − 8) × slope
```

| Readout | Slope inputs | Signed weight bytes | MACs per query |
|---|---|---:|---:|
| Shared | None | 8 | 43 |
| Position | Learned constant | 9 | 43 |
| Service | Constant and current service | 10 | 44 |
| Pace | Constant, service, signed byte step and smoothed interval | 12 | 46 |

Count a learned constant as an add and implement the eight positions with shifts and adds. The common scale factor preserves the ranking of the shared control. Byte counts exclude the cutoff, accumulators and datapath. The additional cycle is an estimate for a matched comparison. The live implementation still uses the original nine-cycle A.

Use the prior learning rate of 0.015, batch size 512 and the same five seeds. After quantization, test 3, 6 and 10 epochs and output limits of 1, 2 and 4. Fit each cutoff to the [earlier proposal budget](../../../analysis/bitmap_a_fit.py) on calibration positions only. Ties stay together. [Rank](local_ranking.csv) each setting by distinct residual demands reached across seeds, breaking ties by fewer proposals, MACs, epochs and outputs. Freeze the [early winner](local_choice.json) before evaluating the later data. For each family also compare the original ten epochs and four outputs as a [matched control](local_by_seed.csv).

`targets` counts distinct eligible demands reached by a selected distance. `useful` counts distinct proposals reaching one or more such demands. `top_one` counts distinct demands reached if only the first rank is offered, ignoring the cutoff. A proposal that matches a Fast gap outside the strict target and no strict target contributes to `match_only_outside_target`. It is not proof of an A/B packet collision. Proposals can drift above or below the calibration rate on the later workloads.

[Leave-one-algorithm-out refits](../../../analysis/local_transfer.py) remove every early window of that algorithm from A training and cutoff calibration. Each fold keeps the matched ten epochs and four outputs. Both sets of weights are applied to the same later positions. The shared gate, B reference, input histories and prior architecture choices remain fixed. This tests transfer of A within this dataset. A full-system transfer test would have to exclude the algorithm from the other stages too.

The calibrated cutoffs can admit very different numbers of proposals across workloads. The [matched-count diagnostic](local_windows.csv) therefore applies a separate offline comparison. Take the best four ranks per event and discard blocked bins. Rank all remaining proposals in each window by integer score and take the same count for every model, including a control that scores each bin by its raw normalized history alone. Use the earlier proposal cap times the number of sampled positions, rounded down. Equal scores use event order then nearer bins first. The reverse-order check breaks across-event ties in the opposite time order, still preferring nearer bins within an event. A second matched-count check uses exactly the number of proposals assigned to each test window by the early winner for that seed. Both the full and omitted fits reuse this allocation only in that diagnostic. Sorting sees a complete window, so it can compare rankings but cannot set the hardware threshold or select a model.

## Reproduction on Sacramento

Use the [existing environment, model images and checkpoints](../methods.md). The code and summary tables are in Git. Raw inputs, builds, per-load files and logs stay on Sacramento. Choose the process count for available memory. The original run used at most 32 long simulations concurrently.

```bash
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps:$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
bash sim/build_gem5.sh 8
python -m unittest discover -s sim/tests
python -m unittest test_bitmap_a test_typed_b test_brain_c test_brain_coverage test_list_results test_local_design
for name in test_online_feedback test_traversal_engine test_traversal_detector test_multi_edges test_list_issuer
do
    g++ -std=c++17 -O2 -Wall -Wextra -Werror "sim/tests/$name.cc" -o "$TMPDIR/$name"
    "$TMPDIR/$name"
done
python analysis/list_gate.py
for phase in early price placement check later ablation labels
do
    python sim/list_trials.py "$phase" --jobs 8
done
python analysis/list_coverage.py --jobs 4
python analysis/list_coverage.py --manifest measurement/brain/lists/ablation.csv --jobs 4
python analysis/list_storage.py
python analysis/list_results.py --audit
python analysis/list_results.py --phase check --audit
python analysis/list_results.py --phase labels --audit
python analysis/list_ablation.py --audit
python analysis/list_overlap.py --jobs 4
python analysis/list_residual.py --jobs 3
python analysis/local_data.py features --jobs 2
python analysis/local_data.py early --jobs 4
python analysis/local_data.py later --jobs 3
python analysis/local_design.py --jobs 4
python analysis/local_transfer.py --jobs 4
python analysis/list_quality.py
python analysis/list_charts.py
```

These phases include 448 distinct gem5 simulations. Count 96 early policy trials, 24 early placement trials, 208 later main and regression trials, 80 later attribution controls and 40 early B-only label runs. The eight regression trials appear in two manifests. The original early and price runs used an immutable L2 build while the L3 extension was being linked. Placement and later trials used the final build.

| Original executable | SHA-256 |
|---|---|
| L2 screen | `d8858d3fa9f2a15cd885e115703444e53ba82052ad8723a66a7dac9041e627f9` |
| Final simulator | `2e5a5aee02f5628c7b8a7680fdeafbba796ab0d57229fdee5256e3a31ae57df8` |

For a clean rebuild, run all phases with the final binary. Regenerating the summary and figures from the published tables only requires `python analysis/list_results.py`, `python analysis/list_ablation.py`, `python analysis/list_quality.py` and `python analysis/list_charts.py`. Auditing raw files requires the original workspace.
