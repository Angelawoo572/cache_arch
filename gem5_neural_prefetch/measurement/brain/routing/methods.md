# What does each decision cost?

[Findings](README.md) · [Figures](Routing-and-Wait.pdf) · [Previous L2 study](../lists/README.md)

## How the experiment works

Each trial restores an x86 SE checkpoint on Sacramento, warms for 5 million committed instructions and measures 20 million. The IPC denominator stops at the same retirement boundary in every arm. Cache and memory-controller statistics include the short simulation drain and use their own recorded instruction count. Each measured load gets an ordinal, PC, virtual address, private-cache outcome and wait in ticks. [The matching pass](../../../analysis/route_coverage.py) requires both addresses to agree at every ordinal across executions, including the Fast reference. It verifies the archived D32 digest, requires the current D32 outcomes to agree within the no-prefetch miss cohort and checks all timely bits across the complete stream.

Two boundary differences remain in the comparison to historical logs. In PageRank Urand, D32 load ordinal 33 at PC `0x40443f`, VA `0xbd6e80`, changed from a miss to an unmarked outcome outside the original miss cohort. Fast matched the archived outcome on every load. Its first CC Urand load at `0x4047fe` had a 500-tick (two-cycle) raw wait difference across the warm-up boundary. Its clipped wait is zero. All other Fast waits matched. The analysis uses live observations throughout.

Fast is Stride plus SPP. D32 adds the conventional relation and traversal engine. Neural arms add learned paths to Fast. D32 is an independent comparison. All learned requests go to L2, the destination selected in the [placement sweep](../lists/README.md#where-should-ml-prefetch). The depth, lead, table sizes and issue limits come from the [joint run](../finalists.csv) and [list calibration](../lists/policy.json). The shared issuer allows two packet handoffs per aligned 16 cycles. Learned addresses can launch toward translation once every four cycles and have a 1,024-cycle lifetime. The decision queue, MAC reservation queue and learned packet queue each have eight entries. Inference and state updates run inside gem5. Weights stay frozen.

### What changes at commit

1. **Feedback.** Tag first demand uses by local, root or child source. The delayed Indicator state keeps the last eight B-use bits per PC in addition to ordinary need, late, Stride, SPP and spatial witnesses. Real late and missed fragments still update A. In split mode, a timely B fragment no longer reinforces A's distance counters. A's own timely fragments use their actual handoff times. The mixed control uses the old shared timestamp. Eligibility still counts general spatial evidence, including B rescues. A source tag is evidence of a use and does not prove a counterfactual miss.
2. **A.** Each of 32 entries holds up to 16 anchors and eight saturating distance counts. The four-line bins span 1–32 lines ahead. A later observation reinforces reachable distances for earlier anchors of that PC, within 1,024 cycles. Counters halve every fourth update to a live entry. The first issued line of a plan can update the anchor's accuracy estimate. All eligible fragments can reinforce distances. The address CNN applies a five-tap shared filter, adds context from recent success, byte step and service, and can return zero to four lines. It skips the last four recorded lines. The refits use [previously trained weights](../lists/local_by_seed.csv) for Fast gaps, Fast plus B residuals, and distance slopes with and without service. The extra slope stage costs one cycle even in the zero-slope refit controls.
3. **B.** A four-dimensional attention score compares up to eight prior producers with a null option. Confirmed relations specify a consumer and an address transform. The root is the projected producer address. Direct, scaled and bitmap leads are 8, 32 and 2 producer occurrences. Two relations can share a root. The returned field supplies the dynamic index. Child masks can suppress individual first-hop transforms. Same-line siblings share a request and preserve their continuations. Depth is limited to two. A missing field cannot produce an address.
4. **Visibility.** The PC history serializes writes and publishes after three cycles. The distance bank also delays feedback for three cycles. Both readers require publication strictly before the query. The 128-entry source directory can lose attribution. Counters retain collisions, dropped updates and queue pressure. Prediction never reads an evaluation outcome file.

[Online path](../../../sim/np_ext/brain_path.hh) · [History](../../../analysis/brain_c.hh) · [Spatial filter](../../../analysis/bitmap_a.hh) · [Relation learner](../../../analysis/typed_b.hh) · [Field read and issue](../../../sim/np_ext/m9_engine.hh)

### What the Indicator predicts

The original 12 → 8 → 6 MLP supplies the root score. Its cached result can be reused for 1,024 cycles under a matching key, including the sibling descriptor. We compare the first consumer's recent need count with the maximum count among the same-root consumers. A second descriptor costs a cycle, and a maximum costs another. This is a change to the context of the trained root scorer. There is no newly trained root network.

Two new scalar MLPs have separate weights. Their input sets, labels, hidden widths, optimizer settings and integer thresholds were screened before the later trials. When only A is eligible, its score replaces the original MLP. On a shared trigger, the root decision comes first. A's fresh score can enable it regardless of the root decision. No target fraction is assigned to either path. The local bank read costs one extra cycle. In the first screen a decline consumed MAC time but no downstream decision slot. In the corrected experiment all accepted compute jobs hold a context until the local score is available, including declines. The decision FIFO can still fill.

For a granted multi-consumer root, score each edge independently while fetching the field. The gate sees commit-time history only. The engine waits for the root and the last mask, then transforms one permitted edge per cycle. A full MAC queue keeps the original grant for that edge and increments `learned_child_busy`. Single-consumer roots take the original path. The simple rule gates on the published consumer need count. A charged control performs both neural passes but keeps every child. These policies can change the subsequent memory stream and table state.

| Gate | Features in the selected scorer | Offline positive label | Result |
|---|---|---|---|
| Local, 12 → 8 → 1 | Current need and late flag, recent need, late, Stride and SPP counts, B uses, spatial witnesses, peak distance mass, occupied bins, byte step and relation presence | A frozen local plan names a line with enough lead on a future Fast and shadow gap | Invoke A if the score clears its calibrated cutoff |
| Consumer, 15 → 8 → 1 | Producer need, service, interval, stride magnitude and lead, support and transform, consumer interval, service, need, late, Stride and SPP counts, access and gap ages | A later matching root supplies the value for this exact consumer line in time on a Fast gap | Preserve or mask that edge before address generation |

### From observations to supervised examples

The [probe](probe.csv) keeps the old gate and B running, executes A using weights fitted without the current algorithm, and suppresses its packets. It samples every eligible query, including gate declines. The observational scorer makes no new anchor on its own. This shadow is an approximation to Fast plus B because the execution still pays for A. The offline [label pass](../../../analysis/route_labels.cc) uses future values and service times only to grade predictions.

* Align Fast and shadow by retired load. Look forward 1,024 shadow cycles. Require a whole future load and its issue after the trigger. Respect the old 75% training cut based on sample time and discard targets whose search horizon crosses the cut or end.
* A needs a Fast and shadow late or missed line in the forward span, with room for a 25-cycle reference path plus the target's measured Fast service. The broader label accepts any such line. The exact label requires the logged CNN plan to include it. The target may be consumed by another PC.
* B's exact label requires a later producer at the projected root address with matching PC and width. Use its observed value and the stored transform, then require a matching consumer PC and line. Charge 32 reference cycles, root and target service measured in Fast, and one extra cycle for the second lane. The broad label asks only whether this consumer has a future Fast gap. The live simulator charges actual scheduling, reuse, translation and contention. The two label delays are engineering estimates for a fresh lookup.
* The labels include all qualifying Fast gaps. The narrower no-prefetch miss cohort is used for reporting. One target ID per query carries shared credit among matching examples. We balance the two classes for training. This makes the logits scores for ranking rather than calibrated probabilities.
* [Sampling](sample.csv) draws up to 16,384 uniform queries per window and split. Training also samples up to 4,096 positives per label and 8,192 multi-edge examples, taking the union. Child training includes single consumers. Calibration uses only multi-consumer cases. The shadow has no observed local packet success, so the local gate cannot train on that fraction.

[Training](../../../analysis/route_fit.py) crosses five input groups, two labels, widths 2, 4 and 8, learning rates 0.005 and 0.01, and 6 or 12 epochs for each gate. Five seeds give 1,200 scored settings including the two epoch checkpoints. The training objective is weighted binary cross entropy. Integer inference uses byte inputs and weights, rounded shifts, clipped hidden activations and integer accumulators. C++ and Python must agree on every exported model's calibration logit. Each gate chooses the largest mean distinct-target recall minus 0.5 times the admitted fraction. Ties use average precision, lower MAC count and shorter training. The threshold sweep uses prices 0.25, 0.5 and 1 per seed. All cuts use the exact label. No workload identifier, future value or raw PC enters either scorer.

[Examples](examples.csv) · [All fits](sweep.csv) · [Ranking](ranking.csv) · [Gate selection](architecture.json) · [Thresholds](cuts.json) · [Integer models](models/)

## Selection and controls

The [trial definitions](../../../sim/route_trials.py) use eight early windows at offset zero and seed 811 for live selection. Rank by geometric mean IPC, then lower geometric mean DRAM bytes per thousand instructions, then MACs. First compare the old and alternate A versions with the lead-consumer root. Cross the selected A with both root policies and the old gate or three new local cuts. Take the best learned local configuration into the child comparison. Test all children, a history rule, a charged pass-through and three learned cutoffs. The [initial screen](deployment.json) revealed a closed-loop failure. With the new gate, an empty bank could block the very CNN evaluations that would have created anchors. We kept that screen, froze the root policy and reopened only the early experiments. The cutoffs tied in that first screen, so the selected name is an alphabetical tie-break. Later results never pick a cutoff.

The [sensitivity check](state_sensitivity.csv) sets only the peak and occupancy to zero and reuses the exact exported models. For the live correction, the [observation sweep](watch_ranking.csv) repeats the three local prices. One policy records an anchor after every resolved decline. The other records one only if the query saw an empty histogram. An inactive anchor uses the ideal post-decision CNN delay plus the standard issue allowance. There is no CNN execution, proposal or imaginary hit. Only a later observed gap or eligible real tagged use can give distance credit. Observing a decline also updates the previous address for the byte step. The matched no-observation control pays for its full FIFO residence. An unchanged model checks the new executable against the old build on all eight early windows.

We selected an observing policy that actually ran A, repeated the [consumer sweep](edges_ranking.csv) and recorded the [final early policy](policy.json). The [ranking](final_ranking.csv) includes the earlier CNNs and old local gates. It excludes the failed first local gate and the FIFO-only diagnostic. This sequential search covers only part of the joint parameter space. The same benchmarks and offsets have appeared in previous studies. This is a temporal comparison on known programs.

| Later run | Question |
|---|---|
| `fast`, `conventional` | How do Stride plus SPP and conventional D32 behave under the new instrumentation? |
| `original`, `b_only`, `shadow` | Does earlier A help with B's list active? What changes if A executes but cannot issue? |
| `source` | What happens when only the old A feedback changes? |
| `local_gate`, `pooled_root` | Does the fresh local gate pay off? Does taking the highest consumer need help? |
| `history`, `charged`, `neural_child` | How much do child selection and its computation change the result? |
| `new_b`, `new_shadow`, `other_credit` | Repeat the local ablations with the new B, including toggling the source update. |
| `transfer` | What if neither new gate was fitted or calibrated on this algorithm? |
| `cold` | At the selected cutoffs and full decision latency, what if declined queries produce no observation? |

The later offsets, graphs and binaries are the same across all arms. Neural seeds are 811, 1627, 3203, 6419 and 12829. The [omission test](../../../analysis/route_transfer.py) excludes both graphs of an algorithm when available. It fixes the architecture, price, address models and root scorer. Only the two new gate fits and score thresholds omit the algorithm. This tests gate transfer conditional on the rest of the design. Running the shadow cannot preserve the exact later schedule once packets disappear.

## Does temporal attention improve A?

The [alternative address head](../../../analysis/route_attention.py) keeps the direct spatial filter. A query is the current eight-bin vector, recent first-line success, byte step and service. Earlier rows from the same tagged entry are the keys. Each head projects query and keys to two signed bytes, scores the dot product plus a learned relative bias and normalizes it over valid history. Values are the eight earlier masses. A learned scalar per head adds each weighted histogram to the CNN scores. Zero history leaves the direct path intact. Updates happen after the query reads its input. A PC replacement clears its rows. An all-zero row is indistinguishable from padding.

Compare the CNN, a uniform historical mean, a learned age kernel and one or two content-dependent heads. Histories cover 2, 4 or 8 earlier snapshots. Both CNN and temporal candidates can return several addresses. [The sweep](../../../analysis/route_attend.py) crosses Fast or Fast-plus-list residual labels, the previous learning rate or half that rate, 3, 6 or 10 epochs, and degrees 1, 2 or 4. Five seeds use the same logged samples, candidate lines and training objective. Recompute the deadline with each model's latency before building the target. A proposal cannot precede its assigned slot or its computed ready time. Each family maximizes the sum of distinct targets across early calibration samples. Ties prefer fewer proposals and then lower compute and state. The fixed-count diagnostic instead ranks over an entire later window at the CNN's proposal count, with both time orders on ties. It cannot be used online. The common-delay diagnostic gives all fitted heads the slowest selected latency while retaining their own parameters.

The original logged state follows a fixed earlier behavior policy. The residual label comes from B-only list executions. The local Indicator remains trained for the earlier spatial plan. A second gate uses the best model in the smallest screened input group. Both use the locked price. The live follow-up tests each behind the full B with separate scores. A CNN charged for the selected attention schedule separates address quality from additional contention. The first live pass repeats the previous policy on the new binary. Fit and cutoff choices use early data only. The smaller local gate swaps the input set and has its own weights and timing. The matched-cost comparison preserves each independently trained head and cutoff, so it includes differences in calibration and the training deadlines. After seeing the routing results we added two diagnostic runs. `pool_legacy` changes the input to the original root scorer while retaining the old local gate. `attention_pool` substitutes the chosen attention head into the locked routing policy. Neither diagnostic participated in model selection.

Hardware accounting includes 11 bytes per historical row in each of 32 entries, snapshots for the eight queue contexts, projection weights, shared scratch, a 128-byte exponential table and an eight-lane iterative normalizer. Each query pays one snapshot cycle per history step. Heads serialize. Only the first eight features enter the values. Query and key scaling uses training rows only. C++ and Python integer outputs are compared for every exported model on calibration and later opportunities. The storage ledger retains the legacy CNN in addition to the tested head. The `provisioned` row combines the pre-attention options only. An observed decline appends a snapshot and uses a hypothetical handoff five cycles after the ideal address result. It consumes no address MACs. The functional model takes an immutable snapshot and publishes the row at observation, charging serialized snapshot reads to active predictions. There is no modeled SRAM port conflict or same-PC write hazard.

### Can a better ranker reach the missing addresses?

The [address-range diagnostic](../../../analysis/route_span.py) is retrospective. Pair the actual D32 and selected routing outcomes by ordinal, then ask what addresses were possible in the Fast execution. For each target, consider **every** load committed in the 1,024 cycles before its demand issue. Ignore the local gate, width of the trigger, tag replacement, bin order, recent-line filter, arbitration and packet budget. Test all virtual lines 1 through 32 ahead of each trigger. The [scan](../../../analysis/route_span.cc) finds the largest lead for each target. An independent vectorized check repeats the scan for 100 evenly spaced Fast gaps per window.

The denominator for reach is the set of single-line targets with a recorded usable width, issue and positive service. The first test asks only whether the line was reachable before issue. The next reserves the observed Fast service. The last adds 24 cycles for an idle local path, using its 20-cycle address-ready time including dispatch and four more cycles for translation and handoff. The two temporal variants pay the difference in address-head latency. Additional columns restrict the trigger to the same PC or allow 32 lines in either direction. This test uses an issue-relative history. It is optimistic about ranking, omits pre-window triggers and holds Fast timing fixed. It gives no live IPC ceiling or count of causal saves.

## How far ahead should the producer read start?

The [lead screen](lead_early_ranking.csv) compares 16, 32, 48, 64, 96 and 128 producer occurrences on scaled relations. The three original form-specific distances make 32 the reference. Each trial also sets a minimum of either one or four cycles between learned address launches. Packet handoff stays limited to two per 16 cycles. Changing the scaled distance here also recomputes the root network's lead feature. Its integer log buckets for these six leads are 11, 13, 13, 16, 16 and 19. Leads 32 and 48 thus give the same input code. The final audit pairs the fixed override with its matching lead control and checks the complete wait vectors. The [index-selection test](positions.md) holds that feature fixed and varies only which element is fetched.

For the follow-up screens, rank by the number of early windows faster than [D32](../../traversal/results/windows.csv), then the IPC ratio in the weakest window, geometric mean IPC and lower geometric mean DRAM bytes per thousand instructions. The test records the unrestricted winner and also evaluates the geometric mean winner. A runner-up when the reference wins is a follow-up only. A prespecified doubling of the original lead at four-cycle spacing tests longer reach. All screens use seed 811, the early checkpoints and identical warm-up and measurement lengths. The later runs keep one configuration across all windows. A five-seed mean win in every window is a separate, stricter question than a positive overall mean.

The [earlier launch](advance.json) version uses the producer's completion before commit. A cached positive neural root decision must already be visible and valid at that event. Producer PC, need, stride, transform, width, base, distance and sibling descriptors must match. A single additional read port can accept one completion per cycle. The normal path handles a collision or missing permission. A successful early launch sets a bit that prevents duplicate work at commit. Training and history updates still happen in order. A squash can leave a speculative request. A bit per 256 tracked loads plus eight pending decisions, one next-available timestamp and a mode bit cost 297 bits packed or 329 bits with a wide timestamp. This excludes the extra read ports. The matched controls use the same lead and spacing at commit. The [paired summary](lead_summary.csv) records both comparisons, and the unchanged arm must reproduce the old per-load wait hash.

## Can measured wait guide A?

The [interval labels](../../../analysis/route_block_data.py) use only the six early constant-lead executions at the original launch spacing. Join each to the same retired PC and VA sequence. Select the first primary scaled offer in each nonempty aligned 1,024-cycle bucket on the early shadow clock. Start after the trigger. Compare summed wait on the same following loads up to one or four horizons later. Drop queries that would cross the prefix boundary or the end of the suffix at the longer horizon. These query-relative intervals can overlap. They describe executions that used one setting throughout. They cannot tell us how many cycles one request saved.

The [fit](../../../analysis/route_block_fit.py) uses the same query and key construction as the element head, with six available leads. Train on either every positive difference below the mean wait across actions or only the minimum-wait actions. Normalize each training window's total credit to one. The three model families, two learning rates and two epoch counts follow the field tests. Compare five seeds on the same one-horizon suffix labels, using geometric mean wait ratio to lead 32 across windows with observations. Break ties by worst ratio, inference latency and epoch. The fixed control uses the same suffix. A zero-input perturbation for each feature group recomputes derived keys. It measures sensitivity of the frozen network. The [scores](blocks/ranking.csv) are offline comparisons. They do not account for switching, computing the new choice or delay in the live queues.

### Going from interval scores to hardware

The original scaled lead of 32 stays in the neural root's input. After authorization, [A's six-choice head](../../../sim/route_adaptive.py) sees the same 15 query features and eight candidate features as in [the element experiment](positions.md). This time the actions are the six actual leads in the constant-lead simulations. The earlier 12-choice experiment trained on individually timely dynamic addresses. Here the output learns from sequence-level changes in waiting time. These experiments differ in action grid, sampling, labels and cost. They cannot isolate the effect of a label change alone.

Test fresh positions, reuse under the published root key and reuse with an additional opportunity at completion, each at both launch spacings. A completion can use a scaled lead only if it is already visible and the matching grant is live. Otherwise the decision waits until commit. No value or feedback is trained on a speculative completion. Test all three modes plus the unchanged control in the early screen. Keep the strongest wait-based variant under the early ranking, the geometric mean alternative, and the completion and commit pair at the first variant's launch spacing. Reuse reduces the frequency of inference. The decision continues to project from today's actual producer VA.

For the [omission test](../../../analysis/route_block_transfer.py) we remove every graph for one algorithm from the interval fit, keeping the selected architecture, optimizer settings and action grid. A separate constant is calibrated on the remaining suffixes. We apply the resulting weights to that omitted algorithm's early suffix and later live execution. The local CNN, original neural permissions, relation learner and deployment choices remain unchanged. Only this diagnostic varies the weight file by held-out fold. It tests transfer of the wait head conditional on those choices. The primary results use one common model per seed. The paired comparison uses the fully trained wait head at exactly the same launch interval and trigger.

The [combined ranking](combined_early_ranking.csv) pools the four producer screens under the same priority order. The repeated baseline contributes just once. We added this experiment after observing that the local path had little reach on several prior comparisons and that the earlier interval labels varied with the producer lead. The engineering process has seen these benchmarks and earlier results. Only early simulations contribute to the numerical fit and selection for each follow-up. A separate, untouched benchmark suite remains necessary for an independent replication.

## Matched output capacity

We noticed a difference in queue depth while reviewing the main results. The engine defaults to 32 output packets for conventional traversal. The neural policy had configured eight, equal to its decision queue depth. The follow-up holds the early winner from the fixed-completion screen and the early winner from the overall screen. Both use four-cycle spacing. For each model the [driver](../../../sim/route_capacity.py) reads the recorded configuration, checks the model hashes and changes just the output capacity.

We test 8, 16 and 32 slots on all early windows with the first seed. The 8-slot control must reproduce elapsed ticks, DRAM bytes, the full counter digest and per-load waiting times. For later windows we test 32 slots on both policies across all five seeds irrespective of the early score. Each comparison pairs with the existing 8-slot execution of the same model. This is a sensitivity study motivated by observed queue losses. It does not participate in the original policy ranking. The separate launch interval, packet budget, number of scheduled jobs, inference queue, decision reuse and destination remain unchanged.

## What we counted

**Useful accuracy** counts timely first uses per supplemental issue. **Timeliness** counts timely first uses divided by timely uses plus late merges. Their product with demand-match rate follows `accuracy = timeliness × match` when using fractions. All-prefetcher rates include Stride and SPP. The packet counters can include speculation. The separate private-cache coverage counts committed loads.

**Coverage** starts with the same no-prefetch L2 misses. A timely first use can occur in L1 or L2. Late takes priority over miss, then timely, then other. An ordinary unmarked hit is other. Gain and loss compare all changes into and out of timely against Fast. Gap coverage divides timely rescues by the fixed Fast late or missed subset. A strict additional rescue also requires a late or missed outcome in the paired B-only execution. These are whole-system changes. Exact packet ownership cannot be inferred from two executions.

**Duplicates** count concrete proposals in ready-cycle order. A VA line predicted by the opposite path within the previous 1,024 cycles counts once, even if both root and child match. Same-trigger and same-cycle matches have separate counts. An outstanding or resident match does not identify who supplied the line. `learned_queue_cross` counts actual opposite-path physical matches in the issue queue. The observation log consumes no modeled hardware and influences no decision.

**Wait** is the positive interval from the preceding micro-op's retirement to the load's data return. This approximates when that load could block retirement. It can include instruction supply, dependencies or time before the first issue. DataAccessComplete is preferred and ToCommit is the fallback. Missing completions contribute zero and have a counter. Per-load files retain raw ticks for consistency with earlier traces. Whole-run totals clip the interval to the measured region and split pre-issue time from exposed service. A change in this interval on a matched load measures a difference between executions. It cannot assign saved CPU cycles to one request. A reduction on one group may expose delay elsewhere. The fixed-work cycle count measures the program-level effect directly.

**Memory-level parallelism** divides the sum of outstanding demand L2 miss intervals by the time with at least one such interval. The parallel fraction measures how much of that busy time has two or more overlapping intervals. Each retiring load contributes at most one interval from its first L2 demand miss to data return. Split loads can span several requests. L1 coalesced followers without their own L2 miss, squashed requests and prefetches are excluded. L2 merges may count. MSHR pressure and DRAM requests are distinct measurements.

**Queue and translation.** The output occupancy is sampled on L2 data demand accesses. A full-queue drop means a missing translated proposal failed the capacity check after duplicate suppression. A full job table is a separate event. Port busy cycles measure waiting for the translation port. Initial DTLB hits and misses precede physical duplicate checks. A subsequent validation can reject a translation, for instance after displacement or an uncacheable address. Rejections overlap initial lookups. With x86 SE the model schedules translation with hit and miss delays of 2 and 32 cycles and uses an atomic completion lookup. The timings approximate translation cost. They do not simulate an OS page walk. L2 MSHR blocked cycles per thousand instructions and controller queue length use arithmetic means over programs.

**Completion.** The load callback has one extra lookup port. A return can use the current producer address to request a future field before the current load retires. An accepted early plan sets a flag indexed by sequence number and is included in the root count. Later commit decisions suppress a second request. In the selected policy 5,372,911 flagged decisions also approved B and 62,932 declined B. The counters compare permission only. They cannot certify that the addresses match. A speculative load can be squashed and replacement in the 256-slot tracking table can remove an attribution.

**Aggregation.** We take geometric means of per-window IPC and traffic ratios within each seed, then report means and sample standard deviations across seeds. Packet rates and coverage use pooled counts within a seed. Absolute cycle and wait deltas sum across windows, so their workload weighting differs from IPC. Dispersions describe seed variation on these fixed programs. Deterministic controls run once. The [storage ledger](storage.csv) counts logical bits above Fast, including shared tables and in-flight state. The [timing ledger](timing.csv) assumes a resident root and an idle machine except for one trigger, with all gates passing. Ready times precede packet handoff. The isolated schedule excludes competing producer discovery work, including work on the same commit. The live simulations include shared MAC contention. Neither ledger is a physical area, power or frequency estimate.

## Reproduce on Sacramento

Use the project toolchain, prior checkpoints, [trace references](../methods.md) and [list study](../lists/methods.md). Run from the study directory. The commands below run the same stages serially. The original queue overlapped independent controls with screening.

```bash
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps:$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
bash sim/build_gem5.sh 10
python sim/route_trials.py probe --jobs 8
python sim/route_trials.py bank --jobs 8
python analysis/route_data.py --jobs 3
python analysis/route_fit.py --jobs 5
python analysis/route_transfer.py fit --jobs 5
python analysis/route_diagnostics.py
for phase in gate child control watch edges held
do
    python sim/route_trials.py "$phase" --jobs 8
done
python analysis/route_transfer.py run --jobs 8
python sim/route_trials.py paired --jobs 8
for phase in probe bank gate child control watch edges held transfer paired
do
    python analysis/route_audit.py "$phase" --jobs 3
done
for phase in control held transfer paired
do
    python analysis/route_coverage.py "$phase" --jobs 3
done
python analysis/route_lean.py
python analysis/route_attend.py --prepare --jobs 2
python analysis/route_attend.py --jobs 4
for phase in attention_early attention
do
    python sim/route_trials.py "$phase" --jobs 8
    python analysis/route_audit.py "$phase" --jobs 4
done
python analysis/route_coverage.py attention --jobs 4
python analysis/route_cost.py
python analysis/route_wait.py --jobs 3
python analysis/route_span.py
python analysis/route_results.py --through attention
python analysis/route_joint_data.py
python analysis/route_joint_fit.py fit --jobs 2
python analysis/route_field_data.py
python analysis/route_field_fit.py fit --jobs 2
python analysis/route_position_export.py
python analysis/route_position_cost.py
python sim/route_probe.py
python analysis/route_data.py --later --jobs 1
python analysis/route_joint_data.py --later
python analysis/route_joint_fit.py evaluate
python analysis/route_field_data.py --later
python analysis/route_field_fit.py evaluate
python analysis/route_field_fit.py transfer --jobs 2
for study in lead advance position
do
    driver=sim/route_lead.py
    if [ "$study" = position ]; then driver=sim/route_position.py; fi
    python "$driver" "${study}_early" --jobs 8
    python analysis/route_audit.py "${study}_early" --jobs 4
    python "$driver" "$study" --jobs 8
    python analysis/route_audit.py "$study" --jobs 4
    python analysis/route_coverage.py "$study" --jobs 4
done
python analysis/route_block_data.py
python analysis/route_block_fit.py --jobs 2
python analysis/route_block_transfer.py --jobs 2
python analysis/route_lead_results.py --advance
python analysis/route_position_results.py
python analysis/route_position_cost.py --adaptive
for phase in adaptive_early adaptive
do
    python sim/route_adaptive.py "$phase" --jobs 8
    python analysis/route_audit.py "$phase" --jobs 4
done
python analysis/route_coverage.py adaptive --jobs 4
python analysis/route_position_results.py --adaptive
for phase in capacity_early capacity
do
    python sim/route_capacity.py "$phase" --jobs 8
    python analysis/route_audit.py "$phase" --jobs 4
done
python analysis/route_coverage.py capacity --jobs 4
python analysis/route_capacity_results.py
python analysis/route_decision.py --jobs 3
python analysis/route_charts.py
```

The initial executable has SHA-256 `5b63926cb10fdd6db832c5d376fd2c059e32e89040173848a206583a694b7fd1`. The build with delayed observation has SHA-256 `59f54ead1ae6b77bef058870c42ba0f83a08f83096df6727b8ecc005c3b9cef2`. The attention executable has SHA-256 `001c81a5a50465890e59bbaea1eb13d4bf5b97f1f14c2d6c322a62854e402094`. The completion-trigger build has SHA-256 `635d747b4b682ee69882b7cfc4920d4fba0fff48693159cde0dc9d7927e89014`. The position build has SHA-256 `330d2ee2c9e1b5ccd6ddab29738f5ddd38644ba845243bd0b1857b81fc89eeee`. The combined completion and position build has SHA-256 `f0504050f6c6157897b64558a0a3d20e8efbda0591168871d89572af248e878c`. The queue capacity build has SHA-256 `123a8d2817fd5b56683e49666ffce08762121219320f64a2538c227931f5aec0`. A fresh build creates its own manifests. The raw simulations, binaries, checkpoints and traces stay on Sacramento. The final chart builder uses published files. Raw audit and paired wait checks require the original run paths and input stamps.
