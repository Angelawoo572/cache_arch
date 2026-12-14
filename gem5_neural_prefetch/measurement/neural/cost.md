# What would happen if we recomputed history on every query?

This is the initial single-seed engineering screen. It includes high-cost controls and full-precision weight references. See the [dual-head update pipeline](stream_cost.md) for the five-seed comparison and final schedules.

[Search costs](hardware.csv) · [Streaming refits](stream_cost.md) · [Estimator](../../analysis/neural_cost.py) · [Model](../../analysis/neural_model.py) · [Issuer replay](issuer.md)

## A small model can still miss most query opportunities

Take the `credit` models from the [structure search](search.csv) with 21 current inputs, 32 tags and one score. The tree allows ten comparisons. Each neural model has 16 hidden units and 8-bit weights. Both history models use the last eight published commits with eight fields each. The causal TCN uses three two-tap layers with four channels. The [selected models](selected.csv) can have different inputs, widths and tag counts.

| Architecture | Parameters or nodes | Model bytes | MACs per query | Decision cycles with 64 lanes | Query spacing in cycles | Total bytes | Lanes for one query per cycle | Total bytes at one per cycle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Decision tree | 409 nodes | 2,045 | 0 | 12 | 1 | 11,177 | 10 comparators | 11,177 |
| MLP | 369 | 679 | 352 | 10 | 8 | 8,550 | 400 | 9,281 |
| Flat history MLP | 1,393 | 1,703 | 1,376 | 26 | 24 | 10,374 | 1,424 | 13,020 |
| Causal TCN | 573 | 922 | 768 | 18 | 16 | 9,593 | 880 | 11,145 |

For example, the TCN shares 128 temporal weights across four, two and one positions in successive layers. They still consume 352 MACs per query. The hidden layer combines 21 scalar inputs with the final four temporal outputs and takes another 400 MACs. The score takes 16. A new trigger arriving five cycles after a query loses access to the 64-lane engine for all three networks. The pipelined tree can accept it even though the original query is still in flight. Compare `queries / eligible` before interpreting the final coverage.

## What does extra capacity buy on the early windows?

These are changes in the best validation score available within each family as we relax the II budget on the 64-lane array. The score averages fixed-service and recorded-service average precision across early validation windows. For each family, sort the integer candidates by increasing II and then decreasing score. Keep a row if it improves on every previous score. Each row includes model, state, engine and staging storage at the specified schedule. The [streaming study](stream_cost.md) uses a different schedule and charges the temporal work on each published update.

| Search ID | Family and width | Tag profile | Inputs | Steps | Validation AP | Decision cycles | II | Total bytes | Lanes for II = 1 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 189e0q8 | Tree, depth 14 | slow | core | 0 | 0.41271 | 16 | 1 | 12,739 | 14 comparators |
| 198e20q8 | MLP, 8 | 32 | core | 0 | 0.42564 | 6 | 4 | 8,310 | 200 |
| 139e10q8 | MLP, 16 | 64 | core | 0 | 0.45170 | 10 | 8 | 9,858 | 400 |
| 196e20q8 | MLP, 16 | 32 | full | 0 | 0.46453 | 14 | 12 | 8,784 | 656 |
| 193e20q8 | MLP, 32 | 32 | full | 0 | 0.47011 | 26 | 24 | 9,472 | 1,312 |
| 214e20q8 | Flat, 8 | 32 | core | 8 | 0.44871 | 14 | 12 | 9,622 | 712 |
| 205e20q8 | Flat, 8 | 32 | full | 8 | 0.44996 | 16 | 14 | 9,752 | 840 |
| 211e20q8 | Flat, 16 | 32 | full | 4 | 0.46580 | 22 | 20 | 9,696 | 1,168 |
| 206e20q8 | Flat, 16 | 32 | full | 8 | 0.47338 | 30 | 28 | 10,608 | 1,680 |
| 216e20q8 | Flat, 32 | 32 | core | 8 | 0.47432 | 50 | 48 | 11,878 | 2,848 |
| 207e20q8 | Flat, 32 | 32 | full | 8 | 0.48891 | 58 | 56 | 12,320 | 3,360 |
| 247e20q8 | TCN, 16 | 32 | core | 4 | 0.45154 | 13 | 11 | 9,010 | 480 |
| 255e20q8 | TCN, 16 | 32 | core | 9 | 0.45843 | 14 | 12 | 9,520 | 560 |
| 237e20q8 | TCN, 16 | 32 | pc | 9 | 0.46190 | 16 | 14 | 9,556 | 688 |
| 174e10q8 | TCN, 16 | 32 | pc | 8 | 0.47192 | 18 | 16 | 9,629 | 880 |
| 226e10q8 | TCN, 64 | 32 | pc | 8 | 0.47226 | 48 | 46 | 11,297 | 2,464 |

The two eight-step TCNs use the same inputs, four-channel temporal filters, objective, learning rate and training length. Widening the fusion layer from 16 to 64 buys just 0.00035 AP in this run while nearly tripling query spacing. The gap is small enough to check across seeds. The eight-step flat model with full inputs gains 0.01553 AP going from 16 to 32 units, but now accepts at most one query every 56 cycles. Whether that ranking improvement pays off depends on the actual trigger stream. The two 16-unit MLPs differ in inputs and tag count, so their score difference mixes both effects.

## Counting cycles

Each neural layer computes `D = positions × output channels` dot products, each with fan-in `F`. A temporal layer at zero-based index `i` has `history / kernel^(i+1)` positions. Each dense layer has one. We recompute the ancestors of the last output on demand. This avoids caching intermediate activations across tag replacements.

- A group of eight lanes multiplies up to eight pairs and reduces them into one 32-bit accumulator per cycle. A partially filled group still takes a cycle. Both 4-bit and 8-bit weights use this schedule.
- A shared array of `P` lanes spends `ceil(F / 8) × ceil(D / (P / 8))` cycles on a layer. Add the layers to get the initiation interval, or II. The controller completes one query before reusing the array. Larger arrays can leave the last few groups idle.
- An unrolled pipeline allocates `8 × D × ceil(F / 8)` lanes per layer and spends `ceil(F / 8)` cycles there. Every stage handles a different query. The II is one.
- The tree uses a comparison stage per level, independent of the neural lane count. It assumes depth-banked node reads, padding shorter paths to the depth budget and one leaf read in the final stage. Its II is one.
- All models add a preparation cycle and a score or threshold cycle. The [replay](../../analysis/indicator_replay.cc) adds the two lookup cycles separately, then applies address generation, scheduling, handoff and service. Pass `cycles_64` and `ii_64` directly to the hardware replay for the 64-lane case. FP32 rows are training controls with timing left blank.

For each layer the integer evaluator bounds the preactivation magnitude by `F × 128 × max(abs(weight)) + max(abs(bias))`. It checks that this stays below 2²⁴ before using FP32 to evaluate exact integer products and sums. The hardware budget keeps 32-bit accumulators.

This is an optimistic schedule. It assumes single-cycle group reduction and accumulation, bias, rounding and saturation at the final group, and enough read bandwidth. The input cycle assumes bounded transforms are ready, including the service-to-interval ratio when selected. Division, wide reductions, clock frequency and memory ports need RTL timing checks. Increasing the decision latency while retaining II = 1 tests delay alone. It cannot capture the lost admissions under a shared array.

## Counting bits and data movement

- **Model.** `parameters` counts weights and biases. Integer networks use packed signed weights, 32-bit biases, one byte per layer for its shift and one shared 257-byte sigmoid lookup. A fixed threshold could compare the logit directly. The table retains the lookup because replay exports byte scores. Input codes are signed Q0.7. The TCN scales its scalar bypass by 32 at fusion. Hidden codes use unsigned Q3.5 clipped to [0, 4]. Tree nodes use one type bit and the larger of two child pointers plus a feature index and 16-bit threshold, or one byte per score. The tree also reserves 16 bits per forwarded feature. `nodes` gives the actual fitted tree size.
- **State.** `state_bytes` includes a [327-bit scalar entry](../../analysis/indicator_cost.py) per direct-mapped tag, the [ordered history](history.md), a FIFO of 203-bit updates with pointers and occupancy, two 32-bit clocks, four pressure bytes and 96 load trackers of 49 bits each. We reserve all fields across ablations. Each history step adds 21 bits, including five flags, two four-bit time codes and an eight-bit line step. Reusing scalar masks and validity could save five bits per step. With 32 tags and eight steps, dedicated history adds 672 bytes, or 512 bytes after reuse.
- **Common hardware.** `engine_bits` includes the [compact detector and issuer](../triggers/hardware.csv) at 39,887 bits, 32 fixed-step entries of 129 bits and six width bits. `static_bytes` combines this with the model and state. `bytes_64` and the other scheduled totals add scratch storage and `ceil((2 + decision cycles) / II)` held triggers of 595 bits each. A held trigger reserves a full line, a 64-bit identifier, 16 metadata bits, two trigger bits and a valid bit.
- **Scratch.** A neural layer keeps its inputs, the scalar bypass when needed and a 32-bit partial sum for each dot product. A shared array reserves the maximum across layers. A pipeline reserves the sum across stages. Both include input staging and nine bits per output logit. Tree stages retain the feature vector, node index and valid bit, plus input and score staging.
- **Bandwidth.** `tag_read_bits` covers a query's full entry. Allow a simultaneous update read and write if publishing a commit every cycle. `coeff_read_bits / II` estimates average local model bandwidth in bits per cycle at saturation. It counts one operand per multiply without multicast, a bias per dot product, and layer shifts and lookup results. Trees read up to one node per level plus the leaf. Peak weight delivery alone can reach 64 bytes per cycle on a shared 64-lane INT8 array. These transfers are on chip.

All totals are logical storage rounded to bytes at export. They exclude SRAM rounding, port replication, physical multiplier area, routing, power and any future learned address generator. Neural lanes and tree comparators are reported separately.

## Reproduce on Sacramento

```sh
source sim/env.sh
python analysis/neural_cost.py
```

The initial search recomputes temporal features at query time. See [streaming costs](stream_cost.md) for the two-head experiment with incremental updates.
