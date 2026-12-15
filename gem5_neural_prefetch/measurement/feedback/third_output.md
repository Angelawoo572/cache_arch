# Can the indicator absorb the confidence test?

The four frozen hidden activations are a poor fit for this particular question. On 4,055,672 later admitted commits, 162,858 had a timely match among the eight offsets learned in the original address study. The overall positive rate was 4.02%. An extra linear output on the frozen indicator ranked these opportunities below the depth-six tree. Retain the tree as the stronger confidence control.

| Later commits | AP | Precision | Recall | Permits |
|---|---:|---:|---:|---:|
| Original depth-six tree | 0.1699 | 12.51% | 95.96% | 1,249,599 |
| Extra output, five-fit mean | 0.0339 | 4.82% | 41.46% | 1,551,544 |
| Tree outside PageRank | 0.1862 | 16.19% | 97.93% | 965,049 |
| Extra output outside PageRank | 0.0683 | 5.99% | 41.49% | 936,108 |

A permit lets the address predictor propose a line. A positive means **any** dictionary offset could reach an uncovered line by its original deadline. The eventual address and its rescheduled handoff can change the match. The [classifier metrics](third_metrics.csv) therefore precede issuer replay. AP groups ties in byte scores. Each percentage averages per-fit ratios. The new output's AP standard deviation is 0.00165 and its recall standard deviation is 50.99 percentage points. Permits range from 43,179 to 3,704,046. The tree is deterministic. A [separate converged logistic fit](third_convergence.csv) gives 0.0334 real-valued AP and 0.0342 integer AP on the same later set. Training the same four-activation linear classifier for longer alone appears unlikely to fix this ranking.

## What stays frozen

[Replay](../../analysis/third_output.cc) reuses the original integer model with the original state updates, two outputs and lookup table intact. It taps the four hidden bytes of admitted commits. The head receives no raw address, future demand or tree feature. Only four projection coefficients and a bias are fitted offline. On a second replay, the C++ projection matched all five exported byte streams. The [audit](third_audit.csv) checks all 249,101,620 original score bytes across 124,550,810 events against the saved streams and published hashes. The confidence decision is a separate mask. No file in the frozen bundle changes.

The [training code](../../analysis/third_output.py) uses the same dictionary, same 128,000 original early prefix examples including negatives and same chronological guard as the [earlier tree](../address/methods.md). Targets are calculated once against the original recorded-service slots. This keeps classification fixed when the issuer changes. Adam minimizes binary cross entropy on these examples. The [18 settings](third_settings.csv) cover three rates, three checkpoints and two weight precisions with [five seeds each](third_search.csv). Highest mean AP on the early suffix selected learning rate 0.015, three epochs and INT8. [Calibration](third_calibration.csv) sweeps attainable cutoffs per fit and uses the original tree's criterion, retained net stall ticks minus the fraction of proposals. At calibration only, a skipped reservation stays empty under the legacy schedule to isolate the confidence comparison. In the rescheduled runs a refusal releases its slot. The address predictor ranker and confidence output share the seed identifier. The frozen indicator itself always uses seed 811.

[Weights](third_weights.txt) are stored as seed, signed requantization shift, integer bias, inclusive score cutoff and four signed coefficients. The projection adds four MACs to 92, plus 80 bits for four INT8 weights, a 32-bit bias, shift and cutoff. The output can use one of the four output groups on the original 32-lane array, leaving end-layer group count unchanged. This estimate assumes sigmoid read bandwidth or a comparator on the equivalent pre-sigmoid score. Extra pipeline registers and physical layout are unpriced. The 125-node tree uses 254 bytes in the earlier complete 16-bit heap layout, plus its comparators and registers. The tree has access to eight scalar inputs, including byte step, which the fixed hidden vector need not retain.

## Reproduction

Use the same Sacramento study environment and saved traces as the original address experiment. These steps create private replay files under `raw/feedback`, never an updated indicator image.

~~~sh
python analysis/third_output_extract.py --jobs 8
python analysis/third_output.py --jobs 8
python analysis/third_output_extract.py --verify-heads --jobs 8
python analysis/third_output_probe.py
~~~

Each `third_<seed>.u8` mask and `tree.u8` contains one 0/1 byte per original admitted commit in `rows.bin` order.
