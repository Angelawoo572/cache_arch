# Learning a line offset under a fixed gate

[Results](README.md) · [Frozen gate](../neural/frozen/README.md) · [Source](../../analysis/) · [Study overview](../../README.md)

## The question and the denominator

Given an admitted consumer commit, which virtual line should A propose? We compare new address choices with the original stable-step rule at C. The arithmetic value projection at P and field order at F stay fixed. This isolates C from future changes to the relation selector. We use the same 16 recorded Fast executions, with L1D Stride and L2 SPP. The primary numbers pool all eight later windows per seed and then average five seeds. We also remove PageRank and compare all individual windows. Deterministic rules have one result.

1. Verify the manifest and cached schedules. Read all 124,550,810 anchors in chronological order. Only the 7,834,142 admitted C events get output rows, of which 4,055,672 occur in later phases. A frozen reservation with no proposal stays charged. The original [event protocol](../triggers/methods.md) tracks intervening accesses, horizon, load identity and split fragments.
2. [Replay the state](../../analysis/address_history.cc) from the original signals with 32 tags, a three-cycle delay, an eight-entry update FIFO and smoothing shift two. The earliest earlier linked producer response becomes available on the following cycle. The feature bank retains the latest visible response, with the first write winning simultaneous updates. Full PCs select rows. The fitting code receives no workload ID or PC number. State updates also run on commits for which A has no slot. The [state log](history.csv) includes 9,207,450 FIFO drops. The optional producer path lost 4,679,655 same-cycle writes. The selected network needs no producer-value state.
3. Construct [offline labels](../../analysis/address_targets.cc) separately. Use the original Direct candidates for the same consumer PC and a virtual line offset from −64 to +64 excluding zero. A possible target must issue within 1,024 cycles, with no intervening demand consuming the line. A reserved slot is timely if the observed demand service fits before issue. Repeat the calculation at a fixed 128 cycles. A demand's future service is confined to labels and evaluation. A current commit's completed service is a legal input. The [target audit](targets.csv) reproduces the earlier fixed and ideal full-system counts and stall ticks for all 32 later window, service and choice combinations.
4. [Score a whole load](../../analysis/address_replay.py) only if every missing line is timely. OR the fixed P/F fragment mask with the C result for each gap ordinal. Gained and lost use the two directions of set difference. Net stall ticks count the original ROB-head wait of gained loads minus that of lost loads. Neither quantity implies a particular IPC change. The 241,894 earlier C-attributed non-PageRank opportunities came from a different calculation with ideal choices at every tap.

## Training and selection

Use the original early-window 75% sample tick as the boundary. Each training target must end its horizon strictly before that boundary. Each validation sample starts at or after it and has a complete horizon. The dense later replay includes the full windows so it can reproduce the historical baseline. The sampled temporal diagnostics require complete horizons on later traces as well.

The [sample builder](../../analysis/address_data.py) draws up to 4,096 positive triggers per window per label. There are 32,768 training, 27,710 validation and 28,727 later sampled positives for shared timely credit. This balances training examples across windows and is separate from the dense whole-load denominator. Shared credit gives a missing line one unit divided across all timely C opportunities **inside the same split**, before sampling. The sampled offset mass determines the dictionary. Empty and incorrect proposals incur their normal cost in dense replay.

| Target | Definition |
|---|---|
| access / gap | First subsequent issue at the same PC, or first such Fast gap. Ignore zero or out-of-range starting-line offsets. |
| nearest | Earliest timely eligible issue, breaking ties by fragment ID |
| set | Give each timely line one unit |
| credit | Share a fragment's credit equally across timely admitted C events |
| stall | Multiply shared credit by log₂(2 + recorded stall ticks) |
| dual | Average the two service-specific shared credits |
| first | Assign each fragment to the earliest admitted timely C opportunity |

The [compact search](../../analysis/address_search.py) has 257 training configurations, three epoch checkpoints and two weight precisions. This yields [1,542 settings](screen.csv) and [7,710 seed results](screen_seeds.csv). It is a staged search. Target and input probes first hold the trunk fixed. A second grid varies the number of outputs (4, 8, 16, 32), hidden units (2, 4, 8), feature sets and learning rates (0.002, 0.006, 0.015). Checkpoints are epochs 3, 6 and 10. We reuse batch size 512, Adam and the five earlier seeds. Output alternatives include a dense signed distribution, a sigmoid bitmap, a factorization into 16 coarse groups and eight positions, frequent classes, and representatives of equal-credit bins. Offset lists come only from training. The dense probes compare 42 scalar inputs in six groups. [Feature definitions and scales](../../analysis/address_history.py) · [Distance distributions](distance.csv)

Rank each integer model by the credit of its top prediction divided by the best single-address credit on the same validation examples. The [shortlist](../../analysis/address_select.py) includes winners per family, input, target, width, precision and several fixed-size comparisons, both with and without the frozen gate throughput screen. The [56 finalists](finalists.csv) compete on the **net stall ticks of whole loads** in the complete early suffixes under their own timing. Both service assumptions and all seeds have equal weight. Break ties by net loads and then lower storage. The validation code may skip computing a score for rows without any possible match in this pointwise stage. Every queried event still consumes port time. The list experiment with inter-event state scores every row.

The [independent controls](selection.csv) sweep all 128 constant offsets and three online displacement tables (4, 16 or 32 distinct line changes). Each table learns from earlier published Fast gaps with a two-bit confidence counter. The prefix-trained frequency control uses the same vocabulary as the chosen neural model. [Online table source](../../analysis/address_table.cc)

The chosen ranker uses eight inputs, four hidden units, eight line scores, learning rate 0.006, ten epochs and four-bit weights. [List calibration](list_selection.csv) varies how many ranked offsets can be considered and how many recent C proposals are checked. Both the neural and frequency policies favor considering all eight with four recent lines. The history records proposals in event order without waiting for a cache fill. [Saved fits](models/) · [First seed and execution settings](predictor.json)

The [confidence follow-up](../../analysis/address_confidence.py) used up to 16,000 uniformly sampled commits per early prefix including negatives. Train depths 2, 4 and 6 to recognize any timely line in the selected dictionary. On early suffixes sweep every attainable cutoff plus the original unfiltered point. Select the largest difference between retained net stall weight and fraction of proposals sent, with fewer nodes as the tie-breaker. This favors an efficient operating point and assigns no target activation rate. The side calculation runs in parallel with the gate. Its choice cannot change gate admission, release slots or modify the state of a different policy.

After selection, [refit with each input masked](ablation.csv) and each alternate label. Retain the exact hidden shape and seeds. The masked channel contributes zero at training and inference. These follow-ups probe sensitivity. No later scores feed back into the reference configuration. Algorithm holdouts remove all early graphs of the tested algorithm from A's fit and dictionary. They retain earlier design decisions and the original indicator. [Held-out vocabularies](transfer_fits.csv)

## Temporal and hardware assumptions

A separate [234-setting encoder screen](temporal_sweep.csv) uses all 42 scalars and the same 128 possible offsets. Compare a scalar MLP, flattened history, two-tap causal TCN, GRU and a single current-event query over past keys and values. Try 4, 8 and 16 published steps and widths 4 and 8, three learning rates and three checkpoints, each with five seeds. Use INT8 weights, bounded integer activations and lookup-based nonlinearities. [Order controls](temporal_order.csv) independently permute the valid steps and retrain. The attention implementation has no positional encoding. Its aggregate is invariant to order. [Timing diagnostics](temporal_timing.csv) recompute the relevant suffix at each query and ignore conflicts. This estimates a favorable MAC-only bound for that implementation. Stateful incremental variants would need a separate update budget.

The [selected network](../../analysis/address_model.py) uses signed inputs scaled by 64, hidden activations clipped to 0 through 4 at scale 32, power-of-two scales, INT4 weights and 32-bit biases. [Integer C++ inference](../../analysis/address_runtime.cc) matches the vectorized scoring implementation across 2,920,083,840 later logits in the compact, held-out and wide profiles. [Audit](audit.csv)

- Model storage is 720 bits. Additional state is 240 bits for byte offsets in the 32 rows and eight FIFO slots. Working storage is 688 bits. The recent-line check uses 227 bits assuming a packed shift FIFO with a count. Total estimated incremental storage is 1,875 bits. The shared detector, issuer and frozen indicator have separate costs. The optional tree and its pipeline registers are additional.
- The main timing model grants A its own MAC lanes. At 32 lanes, four groups of eight reduce four outputs per cycle. The first layer needs one cycle, the second two. One activation stage and one rank stage bring the decision to five cycles. We charge one more for parallel duplicate checks. This assumes enough read ports, forwarding and comparison logic. It is an optimistic scheduling model with no synthesis. The common virtual address addition costs one further cycle.
- Parallel readiness requires 2 lookup cycles + max(6 gate cycles, A latency) + 1 address cycle + 3 translation cycles + 1 handoff cycle. Serial readiness adds the gate and A latencies. Account for the parallel port on every queried C event, including rejected queries. In serial mode only admitted events contend. A proposal missing its original slot cannot use another. Delayed translations are a sensitivity test on every page crossing. Page crossings are distinct from measured TLB misses.
- The [rank union](rank_union.csv) credits every matching candidate before output limits. It has no physical issue budget. The original single-slot replay is the primary measurement. Holdout, timing and ablation results are all separate from closed-loop gem5.

## Reproduction

From the study directory, read existing tables anywhere with Python 3.

~~~sh
python3 analysis/address_report.py
python3 analysis/address_report.py --no-pr
python3 analysis/address_report.py --service 128
~~~

On Sacramento, use the saved traces and the verified address state. This checks the output line IDs without any demand labels or retraining. The optional `--save-lines` exports virtual line IDs as little-endian uint64 per admitted C event with zero for an empty choice. [Reference hashes](inference.csv)

~~~sh
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python analysis/frozen_indicator.py --check-streams
python analysis/address_infer.py
~~~

For a full rebuild, use that same environment after [trace preparation](../neural/methods.md). The following sequence regenerates the study outputs. Raw features, event graphs and checkpoints remain on Sacramento.

~~~sh
python analysis/address_history.py --jobs 6
python analysis/address_targets.py --jobs 4
python analysis/address_table.py --jobs 4
python analysis/address_next.py
python analysis/address_data.py
python analysis/address_search.py --jobs 14
python analysis/address_select.py --jobs 14
python analysis/address_experiment.py --jobs 8
python analysis/address_confidence.py --jobs 8
python analysis/address_ablation.py --jobs 12
python analysis/address_budget.py --jobs 8
python analysis/address_temporal.py --jobs 12
python analysis/address_temporal.py --jobs 8 --test raw/address/temporal_test.npz
python analysis/address_temporal_order.py --jobs 10
python analysis/address_temporal_timing.py
python analysis/address_report.py --write
python analysis/address_infer.py
~~~

The figure generator uses NumPy and Matplotlib. Run `python3 analysis/address_charts.py` on the local copy of the tables.
