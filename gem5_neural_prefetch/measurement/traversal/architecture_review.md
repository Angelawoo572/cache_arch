# Appendix · Can a predictor keep up with the event stream?

[ML discussion](ML_DISCUSSION.md) · [M6 Fast rates](../tables/m6_trigger_rate.csv) · [M9 measured event rates](paired/decision_rates.csv) · [M9 capacity scenarios](paired/decision_capacity.csv)

**Trigger choice and output encoding can change the hardware budget more than the choice of sequence model.** In the example below, a small GRU exceeds average capacity in 5 of 16 GAP windows when every origin-PC load and every L2 data fill triggers a decision. Restricting it to fills brings that count to zero but removes the chance to act on earlier roots. With the same MLP core, changing a 16-field mask to independent line scores across 16 pages raises the compute requirement from 256 to 8,320 multiply-accumulates (MACs) per event.

The event rates come from gem5. All network costs and capacity tests here are analytical estimates. No network has been trained or selected. The tests below ask which kinds of information survive the deadline and how to isolate their value.

## What prior prefetchers suggest testing

| Evidence | Control for this study |
|---|---|
| [ICP, §§III–IV](https://arxiv.org/html/2605.15645v1) tracks instruction dependencies and uses offset frequencies to extract fields from prefetched lines. | Compare a per-producer offset histogram, sequential scanning and learned field selection at the same width. Test explicit dependency tags separately. |
| [TransFetch](https://arxiv.org/abs/2205.02269) predicts an unordered delta bitmap. [Twilight, §III](https://www.cs.utexas.edu/~lin/papers/isca24.pdf) predicts the rank of a frequent successor. | Measure how many targets each output vocabulary can express, especially on new pages and first encounters. Use only the predictor’s own history and visible relation slots. Stride and SPP candidates stay private. |
| [Moirai’s artifact](https://github.com/comp-arch-research/Moirai_ISCA2026) includes a binary temporal CNN and a three-cycle ChampSim setting. | Charge for packing, XNOR, population counts, thresholds, activation history and selection. The simulator setting supplies no timing guarantee for our 4 GHz design. |
| [Augur, §§4 and 6](https://arxiv.org/html/2611.10929v2) combines reservoir regression with Markov prediction and adapts lookahead to observed service time and access rate. | Compare fixed distance with a bounded ratio of past fill latency to the same PC’s mean access interval. Report simulated delay sensitivity and RTL synthesis separately. Keep learned weights frozen online. |
| [Confidence-Gated Admission](https://arxiv.org/abs/2609.04040) applies a shared gate to different predictors. [GPS](https://arxiv.org/abs/2611.33859) learns phase policies from profiling. | Vary admission and address generation independently. Separate added addresses from earlier issuance and suppression of waste. Future phase IPC belongs only in supervision. |

## Which correlations would justify each mechanism?

| Model family | Hypothesis and test |
|---|---|
| [MLP](https://www.nature.com/articles/323533a0) | Current field position, relation confidence and pressure may interact nonlinearly. Give counters and a linear model the same explicit history summaries. Check the gain on unseen pages. |
| [Causal CNN and TCN](https://arxiv.org/abs/1803.01271) | Short delta motifs and periodic runs may depend on spacing. Compare per-PC time, interleaved time and field positions within a returned line. Dilation extends temporal reach. Only the field axis can use both directions once the data are readable. |
| [RNN](https://doi.org/10.1207/s15516709cog1402_1), [GRU](https://arxiv.org/abs/1406.1078), [LSTM](https://pubmed.ncbi.nlm.nih.gov/9377276/) | Recurrence can track phases. GRU gates control reset and update. LSTM keeps a separate cell. Vary reset frequency, truncate or shuffle history, and compare moving averages at several time scales. Measure stalls or stale reads when updates overlap. |
| [Transformer, self-attention and cross-attention](https://arxiv.org/abs/1706.03762) | Self-attention can retrieve predecessors at irregular distances. Cross-attention can query producer slots updated on a separate event stream. Compare tagged lookup with learned retrieval using age, role and validity. Select a slot and read its exact integer operand for address arithmetic. |
| [Sparse attention](https://arxiv.org/abs/2007.14062) and [linear attention](https://arxiv.org/abs/2006.16236) | Sparse lookup preserves individual records but can miss the right key. Measure index recall before scoring. Kernelized attention compresses history into a matrix. Increase the number of active PCs to expose interference, saturation and normalization error. |
| [Message-passing GNN](https://arxiv.org/abs/1704.01212) and [temporal graph networks](https://arxiv.org/abs/2006.10637) | Confirmed cross-PC edges may disambiguate fan-out or joins despite interleaving. Compare one and two rounds. Shuffle edges within PC and in-degree groups, preserving node features. Build only a bounded graph of past observations. |
| [Mamba](https://arxiv.org/abs/2312.00752), [Mamba-2](https://arxiv.org/abs/2405.21060), [Mamba-3](https://arxiv.org/abs/2603.15569) | Selective state updates may retain distant phase or periodic signals. Mamba-2 uses structured state space duality. Mamba-3 adds a new discretization, complex state and a multi-input, multi-output variant. Charge for projections, convolution, real arithmetic and state precision. Online updates still depend on earlier writes. |
| [RetNet](https://arxiv.org/abs/2307.08621), [DeltaNet](https://arxiv.org/abs/2406.06484), [Gated DeltaNet](https://arxiv.org/abs/2412.06464), [GDN-2](https://arxiv.org/abs/2605.22791) | Retention tracks several decay scales. Delta updates correct a retrieved association. Gating adds forgetting, and GDN-2 separates erasure from writing. Compare recovery after base changes, key collisions and returning phases against a versioned exact table. Time the dependent read, correction and write. |

**Recent hybrids offer three experiments.** [Kimi Linear](https://arxiv.org/abs/2510.26692) combines gated delta updates and latent attention. [Nemotron 3 Ultra](https://arxiv.org/abs/2606.15007) combines Mamba, Transformers and sparse experts. Test a slowly updated phase summary alongside a few exact producer slots, then remove each branch in turn. Count all stored weights, including inactive experts.

[HLA](https://arxiv.org/abs/2610.05842) mixes completed history chunks by query. [Sparse Delta Memory](https://arxiv.org/abs/2607.07386) reads and writes selected locations in explicit memory. For BFS, compare recency, root-indexed history and phase summaries, including directory traffic and slot conflicts. [Integral DeltaNet](https://arxiv.org/abs/2611.32063) combines fast associations with accumulated history. For SSSP, test two-rate counters first. Two equal-sized matrices double the matrix storage. These sequence-model papers motivate experiments. Their benchmark rankings offer no evidence of prefetch speedup.

## A common hardware budget

Each simplified block has width 8 and a linear 8→16 head scoring sixteen 32-bit fields in a 64 B line. The relation and field width are given. The predictor may abstain. Sixteen contexts share 8-bit weights. Persistent state uses 16-bit elements. A single engine supplies 32 MACs per cycle at the required precision, with independent 16 B/cycle state read and write ports and sufficient local weight bandwidth.

The estimate allocates whole cycles per event, allows ideal overlap of compute and state transfers, and leaves unused lanes idle. **C is a lower bound on resource occupancy under these assumptions.** Trigger-to-address latency also depends on data availability and serial operations.

```text
C = max(ceil(MAC / 32), ceil(read_bytes / 16), ceil(write_bytes / 16))
R_both = loads_at_origin_pcs_per_kilocycle + fast.l2_fills_per_kilocycle
R_fill = fast.l2_fills_per_kilocycle
overloaded_windows = count(C × R > 1000)
```

The final columns count overloaded windows out of 16 in the [M6 Fast data](../tables/m6_trigger_rate.csv), filtering for `arm=fast` and workloads beginning with `gap_`. The [measurement code](../../analysis/np_measure.py) identifies origin PCs retrospectively and counts all loads at those PCs. The combined scenario counts those loads and all L2 data fills independently. The fill scenario counts every L2 data fill. Neither scenario supplies the predictor with oracle PC labels.

| Simplified block including head | Weights | State B | Read / write B per event | MACs per event | C cycles | Both | Fills |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP, two 8→8 layers | 256 | 0 | 0 / 0 | 256 | 8 | 0 | 0 |
| CNN, width 3 | 320 | 512 | 32 / 16 | 320 | 10 | 2 | 0 |
| TCN, width 3, dilations 1 and 2 | 512 | 1,536 | 64 / 32 | 512 | 16 | 5 | 0 |
| Simple RNN | 256 | 256 | 16 / 16 | 256 | 8 | 0 | 0 |
| GRU | 512 | 256 | 16 / 16 | 512 | 16 | 5 | 0 |
| LSTM, four projections per input | 640 | 512 | 32 / 32 | 640 | 20 | 7 | 1 |
| Self-attention, 16 key/value pairs | 384 | 8,192 | 512 / 32 | 640 | 32 | 13 | 4 |
| Transformer, adds 8→32→8 feedforward block | 896 | 8,192 | 512 / 32 | 1,152 | 36 | 14 | 4 |
| Cross-attention, four slots | 384 | 2,048 | 128 / 32 | 448 | 14 | 4 | 0 |
| Sparse attention, read four of 16 slots | 384 | 8,192 | 128 / 32 | 448 | 14 | 4 | 0 |
| Kernelized linear attention | 384 | 2,304 | 144 / 144 | 520 | 17 | 5 | 0 |
| Selective state space model, real-valued core | 328 | 1,024 | 64 / 64 | 392 | 13 | 4 | 0 |
| Retention, one head with fixed decay | 384 | 2,048 | 128 / 128 | 512 | 16 | 5 | 0 |
| Delta update with scalar write gate | 392 | 2,048 | 128 / 128 | 584 | 19 | 7 | 1 |
| Gated delta update with added forget gate | 400 | 2,048 | 128 / 128 | 592 | 19 | 7 | 1 |
| GNN, update one of 16 nodes | 256 | 256 | 80 / 16 | 256 | 8 | 0 | 0 |
| Hybrid, sum GRU and four-slot cross-attention | 768 | 2,304 | 144 / 48 | 832 | 26 | 12 | 3 |

### How to reproduce the counts

- The head costs 128 weights and 128 MACs. With `d=8`, RNN, GRU and LSTM add one, three and four groups of `2d²` projections. Each TCN layer reads two old vectors and writes one. The two layers retain six vectors and cover seven events. The GNN sums four neighbors before applying separate self and neighbor projections.
- Each attention query pays for one new key/value pair and reads `m` old pairs. Projections add `4d²` weights and the operation takes `4d² + 2md` MACs before the head. Reading 16 pairs takes 32 cycles, while the MACs need 20. Doubling the read bandwidth to 32 B/cycle brings C to 20 and the combined overload count to seven. A wider port has its own cost.
- Beyond the four projections, kernelized attention adds `2d²+d` MACs and retains a normalization vector. Retention adds `2d²`. Delta retrieval, correction and readout add `3d²`, plus `d` for each scalar gate. A local register copy permits one state-array read and write per update.
- The illustrative real-valued state space core has four states per channel. Projecting input, write and read vectors, one decay and the output costs `8×(8+4+4+1)+8²=200` weights. Updating and reading state adds 64 MACs. A full Mamba block requires further components. Both hybrid branches run on every event and share the final head.
- Costs omit biases, elementwise gates, nonlinearities, normalization, reductions, sorting, tags, indices, graph maintenance, interlocks and pipeline registers. Quantization needs saturation and stepwise error checks. The table gives no synthesized timing, area or energy estimate.

### Why the trigger definition matters

In [M6 PR kron20 at +300M](../tables/m6_trigger_rate.csv), the combined rate is 118.3634 decisions per thousand cycles. A GRU with C=16 requires 189.4% of capacity. Fills alone require 84.9%. On CC urand20 at +40M the two rates are 109.0114 and 13.3817, so changing the trigger has a larger effect.

The [M9 capacity scenarios](paired/decision_capacity.csv) use the D64/H2/W4/B2 arm and a different event stream. They count sampled committed loads plus conventional prefetch fills processed by the traversal unit. With a 16-cycle initiation interval, triggering on every load plus these fills overloads all 16 windows. Sampling one load in four brings that count to four. Sampling one in sixteen brings it to zero. Even then, a 32-cycle interval consumes 91.9% of capacity in the busiest window. Bursts and same-slot updates can still cause delays. Earlier dropped fills are absent from this count.

## How much does the output vocabulary cost?

Hold the two-layer MLP core fixed at 128 MACs. A 4 KiB page contains 64 lines. Each head below has different reach.

| Output | Head weights | Total MACs | C cycles | M6 combined overload | Constraint |
|---|---:|---:|---:|---:|---|
| 16-field mask | 128 | 256 | 8 | 0/16 | One known relation and available fields |
| 64-line mask | 512 | 640 | 20 | 7/16 | One known page |
| 16 page scores and one shared 64-line mask | 640 | 768 | 24 | 9/16 | One selected page per event |
| Independent 64-line masks for 16 pages | 8,192 | 8,320 | 260 | 16/16 | Only pages already in the directory |

The shared mask assumes parallel page and line scoring. Conditioning on a selected page adds a dependent read. Preserve each page–line pairing to avoid spurious combinations. For a plan, bind the root, relation and field mask together. Charge separately for distance, depth, priority and stopping decisions.

**The number of outputs and the number of fields examined can differ.** The [M9 traversal unit](hardware.md) can start one field read per cycle. With 10 cycles to read and two to form an address, the fourth candidate can finish no earlier than cycle 15 after the first read starts. Reading all 16 fields this way takes at least 27 cycles through address formation. Selecting four outputs after scanning all fields still pays that scan cost. A parallel fill-data path needs its own buffering and ports.

## Evidence needed before selecting a network

1. Use the [same dynamic residual demands](paired/frontier_summary.csv) to measure reach versus added delay. Separate direct-only, field-only, joint and unreachable targets. Match [distinct targets per fill](paired/slots_summary.csv) and report both counts and stall weights.
2. Hold triggers and issue budgets fixed as features change. Compare PC, delta history, operand roles, returned values, confirmed edges and settled pressure feedback. Shuffle values and edges separately. Track cold pages, first successors and false positives on unseen inputs.
3. Freeze weights, update state only after each operation completes, and replay identical prefixes with different suffixes. Then charge each design its full latency in paired gem5 runs. Report gained, lost and net timely uses, IPC, DRAM traffic, translation, MSHR pressure and queueing, including regressions.
