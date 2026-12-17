# Which decisions benefit from a neural network?

[All system metrics](fixed_system.csv) · [Paired differences by window](neural_vs_rules.csv) · [Individual fits](neural_vs_rules_by_seed.csv) · [Comparison code](../../../analysis/paired_choices.py)

## Which comparison is this?

**D32** is the conventional table and bounded traversal engine from the original study. Its gem5 configuration is `m9_all_d32_h2_w4_b2`. It uses the Step, Line and Fill triggers, depth two, width four and a shared allowance of two packets per 16 cycles. **Rules** is a separate experimental control inside the proposed architecture. It keeps the local and producer paths and their latency, and substitutes decisions. It is not D32.

| Window | Fast vs NoPF | D32 vs Fast | Neural vs Fast | Neural vs D32 | Neural vs internal rules |
|---|---:|---:|---:|---:|---:|
| BFS Kron | +60.60% | +0.54% | +9.99% | +9.40% | −1.96% |
| BFS Urand | +12.72% | +0.77% | +15.31% | +14.43% | −1.95% |
| PageRank Kron | +70.19% | +42.07% | +40.23% | −1.30% | −0.29% |
| PageRank Urand | +17.00% | +41.06% | +50.29% | +6.54% | −0.11% |
| CC Kron | +13.97% | +32.63% | +59.39% | +20.18% | +0.01% |
| CC Urand | +79.39% | +21.67% | +45.41% | +19.50% | +0.63% |
| BC Kron | +5.18% | +104.69% | +76.22% | −13.91% | −3.70% |
| SSSP Kron | +40.81% | +61.50% | +67.43% | +3.68% | −0.39% |
| **All** | **+34.82%** | **+34.69%** | **+43.79%** | **+6.76%** | **−0.98%** |

Each column uses the denominator in its heading. With Fast IPC indexed to 100, NoPF scores 74.17, D32 scores 134.69, the neural system scores 143.79 and the internal rules score 145.21. [All denominators and normalized IPC](baselines.csv) · [Recompute from measured IPC](../../../analysis/fixed_baselines.py)

Every graph window benefits from adding the full system to Fast. CC Urand is particularly instructive. Fast already delivers a large gain over no prefetching. The neural supplement still helps, and leads the internal rules in each fit. The same input can have both easy streams and costly indirect accesses. Among these eight windows none demonstrates that Fast alone suffices.

## Freeze the address paths first

The reference is [`return_lead32_s4`](../routing/advance.json). Stride and SPP run continuously. The local MLP decides whether to invoke the spatial CNN. The root MLP considers the consumers sharing an index read. A and B can both get permission. A ranks eight distance bins and can send up to four local lines. B uses single-head cross-attention to identify a previous producer or abstain. Hardware checks the address transform against subsequent observations. For a verified scaled relation, B reads 32 producer strides ahead. A matching completion can reuse a previously published root grant. One returned field can supply two addresses. The output FIFO holds eight packets. Learned launches are spaced by four cycles and share the two-packet allowance per 16 cycles with Fast.

The tests below change which decision the hardware follows. A counts rule ranks nonempty bins by observed mass. This replaces both the CNN ranking and its learned rejection cutoff. The geometric B rule uses the smallest absolute base displacement, breaking ties by recency. Opening a gate lets all successfully scored opportunities through that gate. Eligibility, actual field returns, state updates, translation and queue limits still apply. These controls retain the original modeled compute reservations per invocation. Decisions can change future invocations and therefore total work. [Implementation](../../../sim/group_trials.py) · [Combined rule control](../../../sim/dual_trials.py)

## What changed at equal modeled cost?

![Paired changes in IPC and DRAM traffic](neural_vs_rules.png)

The measured CPU cycles also give a useful two-step comparison. The fixed neural system took 316.09M cycles across the eight windows. Opening both gates while keeping the CNN and attention took 312.85M. Changing the CNN and attention outputs as well took 312.40M. Of the first 3.24M cycles saved, 2.74M came from BC Kron. This decomposition depends on the order of substitutions. Elapsed cycles sum across windows while the reported IPC changes give every window equal weight.

The **neural system is the numerator** in every comparison below. A positive IPC change favors the neural choice. A negative traffic change means the neural choice transferred fewer bytes per instruction.

| Substitute in the reference | Neural IPC change ± SD | Neural DRAM change | Fits with higher neural IPC |
|---|---:|---:|---:|
| Rank A by bin count | +0.109% ± 0.065 | −2.35% | 5/5 |
| Rank B by geometry, keep its learned veto | −0.175% ± 0.103 | +0.32% | 0/5 |
| Use geometry and admit legal B matches | −0.429% ± 0.122 | −0.49% | 0/5 |
| Open the local permission | −0.035% ± 0.051 | −0.26% | 1/5 |
| Open the root permission | −0.639% ± 0.205 | −0.86% | 0/5 |
| Open both permissions | −0.802% ± 0.177 | −0.77% | 0/5 |
| Open both, count for A and use geometry for B | −0.980% ± 0.197 | −4.06% | 0/5 |

**A has the clearest positive comparison.** The CNN improved IPC and reduced traffic against counts in every suite-level fit. BFS Kron supplied most of the IPC gain (+1.13% with 5.19% less traffic). In BFS Urand the CNN saved 12.93% of traffic but cost 0.15% IPC. Removing the whole A path is a separate test. Keeping A improved suite IPC by 0.142% ± 0.231 and increased traffic by 2.46% against B alone. That comparison favored A in three of five fits.

**The root gate and the B selector have different effects.** In BC Kron, learning which producer to select improved IPC by 0.91% over accepting legal geometric matches, yet enforcing the root cutoff lost 5.33% against opening it. In CC Urand the root cutoff improved IPC by 1.01%. A single threshold has to accommodate both conditions. The current results do not establish that this learned cutoff beats simpler admission policies.

## Same data, conventional denominator

| System | IPC vs D32 ± SD | Accuracy | Timely coverage | Timeliness | DRAM vs D32 |
|---|---:|---:|---:|---:|---:|
| Fast | −25.75% | 41.71% | 8.65% | 95.70% | −3.49% |
| Conventional D32 | Reference | 61.14% | 60.83% | 84.67% | Reference |
| Fixed neural reference | +6.76% ± 0.21 | 49.68% | 56.46% | 76.68% | +21.97% |
| Broader neural root cutoff | +7.47% ± 0.19 | 49.58% | 56.66% | 76.40% | +22.63% |
| Open both permissions | +7.62% ± 0.07 | 49.45% | 56.70% | 76.38% | +22.91% |
| All three rule substitutions | +7.82% ± 0.00 | 48.13% | 56.83% | 76.11% | +27.13% |

Each of the three highlighted choices of fixed neural, broader cutoff and all rules beat D32 in the same six windows. The two losses were BC Kron and PageRank Kron. The broader cutoff keeps both MLPs in use. Against the combined rules, this change narrowed the neural IPC deficit to 0.321% and retained 3.54% lower traffic. The rule outputs produced identical elapsed cycles across the five fits. A separate [zero-MAC experiment](../producer/README.md) tests the cost of removing the computation.

### Scope and denominators

Eight later GAP windows cover BFS, CC and PageRank on Kron and Urand, plus BC and SSSP on Kron. Each restores a checkpoint, warms up for 5M instructions and measures 20M. The five neural fits use seeds 811, 1627, 3203, 6419 and 12829 on the same eight windows. Geometric means give each window equal weight for IPC and DRAM bytes per 1,000 instructions. We report the arithmetic mean and sample SD of paired changes across fits. These are training-seed variations on known inputs.

Accuracy and timeliness include both Fast and supplemental packets. Accuracy divides useful first uses by issues. Timeliness divides useful first uses by the sum of useful first uses and late merges. Timely coverage counts timely outcomes among the original NoPF L2 misses. Rates pool counts within a fit. The CSV also reports supplemental-only rates, gained and lost loads against Fast, and ROB pending cycles. [Definitions](../producer/methods.md#cross-study-ledger) · [Execution checks](methods.md)

Reproduce the comparison from the study directory after obtaining the grouped and decoder records.

```bash
python analysis/fixed_baselines.py
python analysis/decision_report.py --through dual
python analysis/paired_choices.py --suffix _dual
python analysis/paired_figure.py
```
