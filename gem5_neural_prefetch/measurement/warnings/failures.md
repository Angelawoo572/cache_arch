# Which demands does Fast B2 leave behind?

[Window counts](failure_windows.csv) · [Pooled counts](failure_summary.csv) · [Analysis](../../analysis/warning_failures.py)

**Stable breaks account for 2.32% of remaining stall weight.** The largest share comes from histories outside the short patterns below. Across all 16 GAP windows, 10,803,712 late or missed loads carry 533.27 million ROB-head cycles in Fast B2.

| Four-move pattern or history | Residual loads | Stall weight (million cycles) | Share of residual weight |
|---|---:|---:|---:|
| Irregular | 10,280,602 | 499.36 | 93.64% |
| Regular | 409,180 | 19.58 | 3.67% |
| Stable break | 83,166 | 12.36 | 2.32% |
| Alternating | 19,460 | 1.61 | 0.30% |
| Same line | 10,834 | 0.29 | 0.06% |
| Cold | 470 | 0.07 | 0.01% |

**The weight of a stride break varies substantially by kernel.** It represents 7.70% of the remaining stall weight in connected components and just 0.03% in PageRank. Fast already delivered 16,345 timely first uses on these breaks. S7 credits 6,086 of them to SPP and 10,259 to Stride. A change in the program-order stream alone would make a poor reason to suppress all conventional requests.

**Other PCs offer a second question for prediction.** An offline cross-PC relation explains addresses carrying 96.85% of the remaining stall weight, or 97.27% when restricted to the 11 windows with matching load-value hashes between configurations. The share reaches 99.95% within the irregular group. An experiment that only warns of a broken stable stride would leave most of this group unexamined. The timing question is how often the relevant input arrives early enough for an action.

S7 records no prior handoff on the starting physical line for 3,493,557 residuals, representing 50.53% of total residual stall weight. This fraction ranges from 22.95% in PageRank to 82.29% in BFS.

## Population and unit of analysis

The starting set contains the 12,928,522 committed loads with a demand L2 miss under NoPF across the 16 GAP windows. The corresponding execution with Stride and SPP shares a two-delivery cap per aligned 16 cycles. Each row describes the **same dynamic loads** as the [M9 score](../traversal/results/windows.csv). The code checks the work, physical addresses, committed PC / virtual address / size hashes, measured cycles, all four outcome counts and residual stall weight for every window.

Each load falls into one of four outcomes. Timely first use, late merge, repeat miss and other follow the [M9 definitions](../traversal/scoring.md). Residuals include the late and repeat-miss cases. Stall weight is the sum of observed Fast load delays beyond the ROB-head timestamp in cycles. This weight ranks expensive accesses. It does not estimate cycles recoverable by a new prefetcher.

## Access patterns

Within each window and PC, take every committed load in program order and convert its virtual address to a 64-byte line. Collapse consecutive references to the same line for the purpose of counting moves. When labeling a move, include the target itself. This is a description of the demand stream after execution. Native Stride can observe a different subsequence in a different order. Use the separate M10 Stride trace to study actual predictor state.

| Label | Definition |
|---|---|
| Same line | This load repeats the preceding line of this PC. |
| Cold | Fewer than four line changes including this load, excluding same-line repeats. |
| Regular | Last four signed line changes are A, A, A, A. |
| Stable break | A, A, A, B with B different from A. |
| Alternating | A, B, A, B with A different from B. |
| Irregular | Other four-move histories. This includes longer, potentially predictable patterns. |

The four-move motif is the shortest window that shows two full repetitions of an alternating pair. It specifies a diagnostic and supplies no model parameter or feature. Counts and measured stalls are pooled across windows for each kernel and again for all kernels.

## Additional evidence

**Prefetch source.** For each timely outcome, match Fast S7 first-use events with a timely reason to the same Fast consumer sequence and starting physical line. The four columns ending in `_timely` distinguish Stride alone, SPP alone, both and no tracked match. A split load can consume a second line that this match omits. A timely SPP match demonstrates coverage under the combined policy. It does not establish what Stride alone would have done.

**No earlier handoff.** Among residuals with a demand issue observed within the window, `no_prior_handoff` counts those with no recorded Fast delivery for the starting physical line strictly before issue. Warm in-flight and filled survivors count as prior evidence. A prefetch for a prior use of the same line counts even if already evicted. Requests can be filtered, queued or sent too late. Absence of earlier delivery alone cannot distinguish these cases. `issue_unobserved` counts residuals outside this comparison.

**Cross-PC relationships.** `cross_pc_residual` and `cross_pc_stall` intersect each row's residuals with [M9's offline NoPF dependence slices](../traversal/results/mechanisms.csv) that exactly reproduce an address from a value loaded at a different PC. The code checks this intersection against M9 by window. This is a structural diagnostic with a full-window fit. NoPF values may differ from Fast values. `value_hash_match` records that comparison for each window. Neither future observations nor the fitted relationships are inputs to an online predictor.

## Reproduce on Sacramento

From `gem5_neural_prefetch/`, using the retained and verified M9 captures, run the following in a shell with a fresh output directory.

```sh
source sim/env.sh
OPENBLAS_NUM_THREADS=1 nice -n 19 python analysis/warning_failures.py --workers 3 --out raw/m10/failures/recheck
python analysis/test_warning_failures.py
```
