# What does the incremental indicator cost?

[Per-fit accounting](stream_cost.csv) · [Selected designs](winners.json) · [State replay](update.csv) · [Integer inference](../../analysis/neural_infer.cc) · [Estimator](../../analysis/neural_stream_cost.py) · [Tests](../../analysis/test_neural_stream_cost.py)

## Two different workloads for the hardware

The selected TCN updates two channels over four committed observations. Each accepted commit advances the filter once. A trigger reads the most recent published vector and combines it with 21 scalar inputs. The 8-unit hidden layer feeds two scores, action utility and future gap risk. A query can read the same vector more than once. A commit can also update a vector that no query ever uses.

The estimates below use a 32-lane **query** array and a separate update path. Every row has a three-cycle publication delay with one update accepted per cycle when FIFO space permits. The fitted sizes are identical across all five seeds. Decision cycles exclude the two common lookup cycles. II is the minimum spacing between accepted queries in cycles.

| Selected implementation | MACs per update | MACs per query | Decision cycles | Query II | Indicator bits | Indicator bytes | Total bits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tree, depth 10, 613 nodes | 0 | 0 | 12 | 1 | 54,796 | 6,850 | 98,817 |
| MLP, 194 parameters | 0 | 184 | 9 | 7 | 22,562 | 2,821 | 66,583 |
| TCN, 254 parameters, direct products | 40 | 200 | 9 | 7 | 26,580 | 3,323 | 70,601 |
| TCN, first-layer lookup | 12 | 200 | 9 | 7 | 30,408 | 3,801 | 74,429 |
| Shuffled, direct recomputation | 0 | 272 | 12 | 10 | 25,586 | 3,199 | 69,607 |
| Shuffled, first-layer lookup | 0 | 216 | 12 | 10 | 29,602 | 3,701 | 73,623 |

The MLP and TCN happen to take the same number of query cycles. Both 21 and 23 inputs take three groups of up to eight multiplications per hidden unit. Four groups operate in parallel, so the hidden layer takes six cycles. The two scores take one more, followed by separate accounting for one preparation cycle and one output cycle. The tree uses ten pipelined comparators and one leaf table. A zero MAC count still requires node reads and comparisons.

With the first-layer lookup, the TCN spends **12U + 200Q** MACs for U accepted updates and Q admitted queries. The MLP spends **184Q**. Compute U from the [commit population](../indicator/labels.csv) minus rejected FIFO writes. Compute Q from the query port before any threshold or issuer test. Counting only launches would miss most of the work. If comparing against a full four-step rebuild with the same lookup and Q queries, the incremental path saves arithmetic only when 12U is less than 16Q. It also shortens the query path.

## Where the storage goes

The [earlier gap tree](../indicator/hardware.csv) cost 27,046 bits or 3,381 bytes for the indicator alone. It had 103 nodes, a six-level pipeline, 17 forwarded features and eight retained triggers. The new tree has two outputs, more nodes and a deeper comparison pipeline. The table above charges both setup and output cycles when retaining triggers. Use the earlier figure for scale, since the hardware assumptions changed.

All new rows include 32 direct-mapped scalar entries of 327 bits, an eight-entry feedback FIFO of 1,634 bits including control, two 32-bit clocks, four pressure bytes and 96 load trackers of 49 bits. This is **16,898 bits** before adding temporal state, weights, staging or held triggers. Total bits also include the 39,887-bit compact engine, 4,128 bits for fixed steps and six width bits. Rounding happens once per total.

The selected TCN with lookup has the following breakdown.

| Component | Bits |
|---|---:|
| Scalar state, queue, clocks and load tracking | 16,898 |
| 70 extra bits per tag × 32 tags | 2,240 |
| Weights, biases, shifts, cold vectors and both lookup functions | 8,128 |
| Update pipeline including scalar forwarding | 1,310 |
| Query staging and partial sums | 642 |
| Two held triggers of 595 bits | 1,190 |
| **Indicator** | **30,408** |

Let D denote the number of two-tap layers, H = 2^D the history length, and C the channel count. Each slot retains one 21-bit packed step, a D−1 bit cursor, output rings of lengths 2, 4, …, H/2, and one final vector. The extra state is **21 + (D−1) + 8C(H−1)** bits per slot. A cold tag starts from the exact zero-padded activations, including trained biases. One shared copy of those constants costs 8CD bits.

| Steps | Channels | Extra bits per tag | Packed raw bits per tag | Update cycles | MACs per update | With lookup |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 70 | 64 | 3 | 40 | 12 |
| 4 | 4 | 118 | 64 | 3 | 96 | 40 |
| 8 | 2 | 135 | 128 | 4 | 48 | 20 |
| 8 | 4 | 247 | 128 | 4 | 128 | 72 |
| 16 | 2 | 264 | 256 | 5 | 56 | 28 |
| 16 | 4 | 504 | 256 | 5 | 160 | 104 |

The raw alternative shares four outcome masks and validity with the scalar state, leaving two four-bit time codes and one eight-bit line step per commit. Keeping all 16 steps adds 256 bits per tag or 1,024 bytes across 32 tags. At the same 16-step horizon, caching two-channel activations actually adds eight more bits per tag. Most of the selected design's storage reduction comes from using a shorter horizon.

## Publication and same-PC dependencies

The update pipeline computes one new result at every layer. The first layer uses two cycles. Each later layer has at most eight inputs and takes one cycle. The delay is D+1 from the FIFO service start, with one new update per cycle. A query reads the new scalar and vector together only when `ready < query_cycle`. The current commit can still supply its completion status through the existing scalar bypass. Matched scalar controls wait the same delay. A native scalar path can publish after one cycle.

Separate banks hold each layer's ring. A stage reads the older vector before it overwrites that position. A replacement token resets each bank as it passes through. Forward the newest in-flight write to the same slot into the next update, checking the full PC before reusing any state. Only the final published scalar and vector feed queries. This assumes one update read and write per bank per cycle, concurrent query reads of the published entry and a way to reset a row on replacement.

Per stage, reserve a 327-bit pending scalar write plus the slot index, cursor, reset and valid bits. Also reserve 8CD output bits, one 21-bit current step and C first-stage 32-bit partial sums. The lookup version replaces those partial sums with registers for the lookup terms and signed line-step products. The C++ replay models the visible publication order. These internal ports and forwarding paths are hardware assumptions.

The feedback FIFO keeps its slot until publication. Across 49,991,121 later commits, [one-cycle publication](../indicator/state.csv) drops 4,297,770 writes (8.60%). [Delays of three, four and five cycles](update.csv) drop 5,594,430 (11.19%), 6,509,459 (13.02%) and 7,542,016 (15.09%). At three cycles the FIFO admits 44,396,691 writes. A longer filter changes which past observations survive as well as how much history can be represented.

## Is a first-layer lookup worthwhile?

Direct evaluation uses 16C + 2C²(D−1) MACs per update. The lookup replaces seven products per tap and channel. Two signed line-step multiplies per channel remain. For INT8 weights each tap has a 32-row flag table with 18-bit signed sums per channel and two 13-row time tables with 15-bit signed contributions. Five terms can sum to ±80,645, so the flag sum needs 18 bits.

The two-channel implementation reads six banks in parallel, one wide word per bank, for 192 bits per update. The ROM holds 3,864 bits. Removing 224 bits of replaced weights and adding 188 bits of staging increases the indicator by 3,828 bits. This saves 28 multipliers at full update throughput. It still needs reduction adders, bias and requantization. The separate 257-byte sigmoid table provides both output bytes and assumes two reads. A fixed utility threshold could compare its logit directly.

**A strict 32-multiplier total changes the answer.** The main TCN schedule needs 32 query lanes plus 12 dedicated update lanes with lookup, or 40 without. The `split` columns reserve the 12 update lanes first. Of the 20 remaining lanes, two complete groups of eight serve the query. Decision latency rises to 15 cycles and II to 13. The measured early mean trigger spacing is 7.25 cycles. This static split cannot sustain the mean rate. Even II = 7 can lose triggers during bursts. A four-channel update alone exceeds 32 lanes at II = 1 with this mapping. A serialized 32-lane update engine has II = D+1 and would require a fresh FIFO replay.

The `pipe` columns instead fully unroll query groups. For the selected MLP and TCN this takes 208 query lanes, six decision cycles and II = 1. The TCN update path remains additional. The [first search](cost.md) describes the reduction, accumulator and scratch assumptions. These logical bit and cycle counts leave bank replication, routing, area, energy and timing closure open.

## Reading the shuffled control

The diagnostic permutes the valid suffix separately for each event, so a cached vector would refer to a different ordering. The physical estimate recomputes all ancestors per query and assumes the permutation is supplied free. With the lookup, both first-layer positions run together and require 12 wide reads. `matched_*` assigns this diagnostic the ordered TCN budget to isolate the effect of order in replay. Those columns describe a counterfactual comparison.

## Reproduce on Sacramento

```sh
source sim/env.sh
python analysis/test_neural_stream_cost.py
python analysis/neural_stream_cost.py
```

The script reads [fitted.csv](fitted.csv) and writes [stream_cost.csv](stream_cost.csv). Identify a fitted row by family and seed, since the shuffled model inherits the ordered model's search ID.
