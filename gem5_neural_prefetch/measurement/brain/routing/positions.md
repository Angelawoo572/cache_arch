# Can A choose which producer element B should read?

Suppose a load reads four-byte indices from a line-aligned stream. Starting at a line boundary, steps 32 and 33 land in the same cache line. Their values can point to entirely different consumer lines. The original spatial CNN can propose nearby lines. The alternative A head chooses **one element** of the producer stream. B reads that element and uses its value to generate the consumer addresses. Picking an element still matters on a root cache hit.

| Study | Decision being tested | Evidence |
|---|---|---|
| [joint](joint/summary.csv) | Should the local Indicator use earlier B offers to this consumer? | Offline classification on a fixed shadow execution |
| [fields](fields/summary.csv) | Given a scaled relation, which element would leave enough time for a useful child? | Offline ranking on sampled edges |
| [positions](position_summary.csv) | Can a position choice improve IPC after authorization, inference and issue? | Full gem5 executions with the original spatial CNN still active |

Only the third experiment changes live requests. It retains the [pooled root policy](policy.json), including its local MLP, empty-bank observation on declines, mixed feedback and all same-lead children. The joint Indicator variants are separate offline experiments. The position head adds a second task for A alongside spatial prediction.

## Where the examples come from

The [early probe](probe.csv) and [later probe](joint_probe.csv) run the original gate and B at L2 with seed 811. A uses a CNN trained with the current algorithm omitted. It consumes compute but suppresses its packets. The [logger](../../../sim/np_ext/brain_path.hh) records eligible local queries and up to two same-lead B edges before the grant and queue checks. A diagnostic CNN read gives a plan even for a declined query and creates no anchor. Both offline studies include these ungranted opportunities.

The [join](../../../analysis/route_data.py) aligns shadow retirement and issue clocks with Fast load records by retired ordinal, PC and virtual address. A gap means a late or missed demand. A residual gap occurs in both executions. The shadow includes the cost of A and follows its own schedule. A residual label therefore depends on this particular execution.

The early prefix ends at the existing 75% time cut. A 1,024-cycle lookahead must fit inside its split. Calibration uses the early suffix. Later windows measure transfer in time on known programs. Both fits use Adam, batches of 1,024, learning rates 0.005 and 0.01, checkpoints at 6 and 12 epochs and the [five routing seeds](methods.md). Inputs have five fractional bits. Projection scales come from training activations. Calibration and reporting use integer scores. Seeds vary the fit on a common probe stream.

## Can the local Indicator read B's recent plans?

The [history builder](../../../analysis/route_joint_stream.cc) processes all offers before sampling. A 32-entry direct-mapped table stores four tokens per consumer PC. An offer records producer need, service, interval, stride magnitude, lead, relation support and transform shift. Age supplies the eighth feature at lookup. An offer records intent. The root might never get a grant or supply a value.

One write starts per cycle. The eight-entry pending queue drops excess offers. A token becomes visible strictly after its scheduled write start plus three cycles and expires after 1,024 cycles from observation. Tag replacement clears history. The current query cannot see a same-cycle offer.

The [joint model](../../../analysis/route_joint.py) starts with the 12 local features in [the gate description](methods.md#what-the-indicator-predicts). It compares local input alone, latest token, mean token and one or two learned attention heads. For local query $x$ and valid tokens $t_j$, each head reads

$$
u_h=\sum_j \operatorname{softmax}_j\left((Q_h x)^\top K_h t_j/\sqrt{2}\right)t_j.
$$

Each projection has two components. The token itself supplies the value. Empty history returns zero. One token leaves no choice of weights. Concatenate the readouts with $x$ and apply an eight-unit clipped MLP with one logit. Local weights start identically across variants and all weights train together.

The [target](../../../analysis/route_labels.cc) is a logged CNN line reaching a residual gap with 25 reference cycles plus measured Fast service to spare. All variants use this same deadline. Shared credit divides one positive demand across matching samples. Weighted binary cross entropy balances positive and negative mass. Training reuses the original enriched local sample. Calibration and later sampling are uniform within windows.

The [fit](../../../analysis/route_joint_fit.py) selects each variant by mean distinct-target recall minus 0.5 times the admitted fraction, then average precision and shorter training. Later evaluation uses the locked local price of 0.25 and each model's own early cutoff. Empty history and uniform attention at that cutoff test dependence on the reader. Matching the local control's admission count requires sorting an entire later window. It is a retrospective diagnostic.

A history reader adds 1,808 bytes of tagged state, 198 bytes of pending writes and 260 bytes of queued snapshots before weights and scratch. Heads serialize on 32 MAC lanes with a shared 128-byte exponential table and eight iterative dividers. The isolated local, latest, mean, one-head and two-head latencies are 7, 13, 25, 33 and 55 cycles. The offline target gives no penalty for the slower reader. Its reach measures ranking quality only.

## Which producer element can help?

For current producer address $v$ and signed byte stride $s$, the [candidate generator](../../../analysis/route_field_data.py) projects $v_d=v+sd$. Candidate distances in producer steps are 8, 16, 24, 28, 32, 33, 34, 36, 40, 48, 64 and 96. This grid includes neighbors of the original 32-step choice. Direct and bitmap relations keep their original distances.

The 15-byte query drops the old lead from the [edge vector](../../../analysis/route_head.hh). It retains producer need, service, interval and stride magnitude, support and shift, consumer B uses, interval, service, gap, late, Stride and SPP counts, access age and gap age. Each eight-byte key encodes normalized distance, log distance, direction relative to 32, projected byte offset, same line as the default, line alignment, a timing margin and a default flag. The margin adds log distance to the producer interval bucket and subtracts the consumer service bucket, clipped to ±32. It is a timing estimate in feature units.

The [labeling pass](../../../analysis/route_field_labels.cc) finds the first later whole producer matching PC, projected address and width. Its observed field value and the stored transform determine a consumer line. A qualifying demand must retire after that producer, match consumer PC and line, and issue after the trigger. For each label and distance keep the demand with greatest slack, breaking ties by earlier ordinal.

$$
\text{slack}=\text{shadow demand issue}-\text{shadow trigger}
-\text{Fast root service}-\text{Fast demand service}.
$$

A choice earns credit when slack covers 32 reference cycles plus the head's extra latency. Future values and services enter only this grading pass. **Each shadow lane is an independent example.** Both lanes pay the same 32 cycles here. They can choose different positions offline. Live hardware makes one choice from the primary edge for the shared read and serializes the transforms. Offline counts cannot be added to live coverage.

Sampling takes up to 16,384 edges per window and split. Training draws from rows with at least one Fast candidate passing the base deadline. Calibration and later samples include rows without a match. The [ranker](../../../analysis/route_field_model.py) splits one demand's credit across all qualifying sampled row-distance pairs. With shares $r_{id}$ and predicted probabilities $p_{id}$ the loss is proportional to $-\sum_{i,d}r_{id}\log p_{id}$. Rows without credit have no ranking target. Abstention remains the Indicator's job.

* The MLP shares a four-unit clipped layer across positions and computes the query contribution once.
* Attention uses the same two-component dot product as above over candidate keys. One head ranks integer dots directly. Two heads average normalized probabilities. For exponential table weights $a_d,b_d$, ranking $a_d\sum_j b_j+b_d\sum_j a_j$ cancels the common denominator. Ties favor the smaller lead.
* Controls use 32, the best single calibration lead, or the smallest absolute timing margin. The timing rule pays two feature cycles and four reduction cycles. The `free` columns remove only the extra latency.

The [screen](../../../analysis/route_field_fit.py) tries Fast and residual training labels. Each family maximizes mean distinct residual targets, then Fast targets, then favors lower delay, MACs, epochs and learning rate. The [omission test](fields/omit.csv) refits the winning family and retunes the constant without that algorithm. The architecture, hyperparameters, probe and upstream models remain fixed.

## What the simulator charges

The [export check](positions/check.csv) compares Python and [C++](../../../analysis/route_position.hh) choices on every sampled calibration row, including raw offset and signed stride. It records model, input and output hashes. The [live screen](../../../sim/route_position.py) keeps the original lead in the root Indicator even for `pos_fixed`. Only a granted scaled primary edge invokes the new head. The root fetch still needs translation and an actual field return before B can transform its value.

| Head | MACs | Initiation interval | Extra cycles from idle start | Model bytes | Working bytes |
|---|---|---|---|---|---|
| Fixed override | 0 | 0 | 0 | 1 | 0 |
| Four-unit MLP | 492 | 16 | 23 | 113 | 223 |
| One head | 246 | 8 | 15 | 49 | 185 |
| Two heads | 540 | 54 | 61 | 226 | 213 |

The [storage ledger](positions/cost.csv) starts from `pooled_root`. It bills two mode bits and counts the fixed byte separately. Learned variants add 12 lead bytes, 48 constant key bytes and eight 16-byte queued edge snapshots. Working bytes include query, keys and scratch. Two heads share a 128-byte table. Reuse adds a lead byte and ready timestamp to each of 32 existing tagged cells, costing 160 packed or 288 wide bytes. These are logical storage estimates.

The [schedule](positions/timing.csv) charges two feature cycles in latency only. At a shared trigger the local gate reserves first. An idle position scorer starts four cycles after root authorization in that case. Its reservation can also delay the spatial CNN. A fresh root dispatch follows the position result by one cycle. Live execution includes competing MAC work, translation, memory service and issuer pressure.

Reuse requires an unexpired grant matching the PC, need, relation, stride and sibling descriptors. A zero timestamp means the cell has no prediction. A hit requires the lead to be ready strictly before the trigger. The lead applies to the new producer address. A pending prediction or failed position reservation sends the original 32-step plan without waiting. The [audit](../../../analysis/route_position_results.py) checks that queries equal fresh decisions plus hits plus fallbacks. Pending is a subset of fallback. Fixed choices count as fresh at zero cost. The step sum includes fallbacks. Delay includes MAC wait on fresh decisions. Position MACs are included in A's counter. A query can still fail to issue, and a shifted lead can stay on the original line.

The early screen repeats the unchanged policy against archived waits and counters. It compares the constant and fresh or reused variants of all three learned heads on eight early windows with seed 811. Rank by wins over D32, worst IPC ratio, geometric mean IPC and lower traffic. The [frozen set](position.json) keeps the constant, leading learned variant, leading attention variant and highest geometric mean learned variant, merging duplicates. Later trials pair identical windows and seeds with the constant, previous lead policy and [routing controls](methods.md#what-we-counted). Only full executions measure the change in elapsed CPU cycles.
