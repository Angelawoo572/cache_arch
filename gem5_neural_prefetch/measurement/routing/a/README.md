# Can A learn which line will complete a load in time?

**Changing the target helped the MLP. Ordered history still did little for A.** A three-tap convolution across *distance bins* recovered about as many loads as the MLP with 26 versus 76 MACs. It covered more first gaps but issued more proposals. The existing count rule had the largest pooled gain.

![Timing, total net and first gaps](timing.png)

## Change the question A learns

The previous label shared credit among commits that could reach any line in a bin. The issuer can send only the first line absent from its four recent lines. For example, if the +5 to +8 bin would emit +5, an opportunity at +8 should give it zero credit. We also want the proposed line to complete a load the existing producer and fill paths would leave incomplete.

The [label builder](../../../analysis/lead_a_targets.cc) evaluates that exact line against the frozen previous actions. For every bin it counts eligible demands whose only remaining fragment is that line. It compares both the old slot and a projected ready cycle with the recorded service deadline. The ready cycle charges the earlier selected profile for each bank, including contention with the frozen gate. All candidates on a bank see the same training labels. This is an opportunity estimate. Several different triggers may still target the same load. The dense replay rebooks each proposal using the tested model's own cost and credits each complete demand once.

We tested four versions of that count. **Whole** uses the old deadline-qualified slot. **Timely** additionally requires the projected computation to finish in time. **Slack** averages timely counts at that handoff and one extra inference latency later. **Onset** balances the timely counts of first gaps and all other gaps. An onset follows a healthy committed load at the same PC. In the selected training fold, the 34,167 onset opportunities outweighed 2,790 other opportunities. Balancing therefore *reduced* each onset's weight to 0.0817. This ratio is recomputed after excluding each held algorithm.

For target vector \(u\), the abstention class gets the constant \(c=\mathrm{mean}_{train}(\max_k u_k)\) on **every** example. The loss is weighted cross-entropy over \([u_1,\ldots,u_B,c]\). At the population optimum the score difference for bin \(k\) versus idle estimates \(\log(E[u_k\mid x]/c)\). The exported integer model proposes its highest scoring bin only when the margin reaches the early cutoff.

## Architectures and selection

- The [early TCN search](screen_mean.csv) compared the previous compact and full banks, four or eight snapshots, base or expanded timing inputs, four targets and three checkpoints. Five seeds gave 480 quantized checkpoints. The rate of 0.015 came from the previous TCN search. A [separate sensitivity check](sensitivity_mean.csv) varied all three earlier rates without reopening selection. Six finalists with three margin policies gave [90 dense early trials](choice.csv). The prior proposal cap, scaled to the early suffix, applied throughout.
- The winner uses four ordered snapshots, four channels, a four-unit hidden layer and the onset objective. Current inputs are eight distance counts, useful fraction and byte step. Earlier snapshots add gap and late flags. The tagged bank remembers 16 anchors per PC entry. Only returned observations update it. Temporal updates use the existing causal cache with delayed publication. Both the current-input MLP and shuffled TCN retrain against the same target. The prior [state and timing details](../../plan/a/README.md) apply.
- After inspecting the temporal comparison, we added an **exploratory spatial convolution**. Its [separate early search](conv_choice.csv) compared 1, 3 and 5 taps, two objectives, two input sets and three checkpoints. Parameters and cutoffs used only early data. The later windows had already informed the choice to try this family. Treat it as a follow-up comparison on reused traces.

The [selected spatial filter](conv.csv) learns one score function shared by all eight bins, with zero padding at the ends. Its INT8 coefficients across the five seeds were 19–20 for the preceding bin, 7–8 for the current bin and 0–1 for the next bin. A peak in bin \(k\) can therefore raise the score of \(k+1\) more than its own score. This is a learned tendency toward a longer lead. The separate idle score reads useful fraction and byte step. There is no hidden MLP or temporal buffer in this variant.

## Later windows

| A policy | Net ± seed SD | Net onset | Without PageRank | Proposals | Windows ≥ global list |
|---|---:|---:|---:|---:|---:|
| Count rule | 38,736 | 21,455 | 31,163 | 996,999 | 5/8 |
| Previous TCN | 25,810 ± 2,564 | 14,719 | 28,374 | 889,774 | 4/8 |
| Previous MLP | 29,502 ± 3,191 | 17,414 | 30,003 | 938,464 | 4/8 |
| New TCN | 27,867 ± 1,653 | 14,929 | 30,041 | 876,026 | 3/8 |
| Shuffled, matched timing | 28,165 ± 1,506 | 15,247 | 30,260 | 875,160 | 3/8 |
| Current linear readout | 29,944 ± 488 | 15,755 | 29,234 | 905,960 | 3/8 |
| Current MLP | 32,471 ± 726 | 17,104 | 30,887 | 944,841 | 3/8 |
| Distance convolution | 32,131 ± 395 | 18,688 | 31,313 | 1,047,493 | 4/8 |

The new TCN minus the same shape retrained with the old label is +1,014 ± 838. Against the shuffled version it is −299 ± 694. The spatial filter minus the MLP is −340 ± 741 overall and +1,584 ± 751 on onsets, with 102,652 more proposals. In leave-one-algorithm-out refits, the spatial filter scores +33,662, the MLP +32,501 and the TCN +28,423. The spatial advantage over the MLP there is +1,160 ± 3,229. Each refit excludes the algorithm from weights and cutoff calibration. The upstream gate and architecture remain fixed. Seed SD measures initialization sensitivity on these windows.

On [matched held-out snapshots](matched_mean.csv), the spatial filter chose a useful line on 23.85% of positive examples, versus 21.56% for the MLP and 20.81% for the ordered TCN. The MLP had stronger opportunity ranking, with AP 0.231 versus 0.135 for the spatial filter. These scores use 3,129 exact timely positives out of 65,536 sampled commits on the full bank.

The TCN's net is concentrated in BFS Urand (+22,286) and eroded by PageRank Kron (−6,202). None of the new policies passes the previous six-of-eight requirement. This is fixed-trace replay relative to the earlier preset, with the original commit opportunities and producer/fill actions. It does not measure IPC.

## Timing explains much of the gap

| Variant | Logical model | Total A | MACs per event | Issue cycles | Extra latency |
|---|---:|---:|---:|---:|---:|
| Selected TCN | 310 B | 9,069 B | 92 read + 128 update | 9 | 13 cycles |
| Current MLP | 132 B | 8,043 B | 76 | 5 | 9 cycles |
| Distance convolution | 12 B | 7,923 B | 26 | 3 | 6 cycles |

All use the 7,911-byte bank. The TCN adds 768 bytes of temporal state and 80 bytes of queued writes. The spatial filter stores three taps, two context weights, one 32-bit bias, one shift and a two-byte cutoff. Its functional replay expands the shared kernel into a dense matrix. The stated cost assumes four independent eight-wide MAC groups with static local wiring. Charging the expanded dense schedule instead lowers +32,131 to +26,321. These logical estimates exclude wiring, register files, synthesis overhead and shared issuer resources.

Charging the TCN schedule to the MLP lowers its net from +32,471 to +27,529, close to the TCN's +27,867. The same delay lowers the count rule from +38,736 to +20,453. Its producer/fill losses rise from 82 to 15,589. Queue effects can outweigh differences in address prediction.

[Per-window data](windows.csv) · [All controls](summary.csv) · [Paired differences](paired.csv) · [Timing controls](timing.csv) · [Training balance](balance.csv) · [Five seed fits](seeds.csv)

## Reproduce on Sacramento

Run from the study root with the existing [logged address and feedback data](../../plan/a/README.md#reproduction). Only the small per-sample label files and intermediate images go to `raw/routing/a`.

```sh
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
nice -n 12 python analysis/lead_a_data.py --jobs 6
nice -n 12 python analysis/lead_a_fit.py --jobs 6
nice -n 12 python analysis/lead_a_select.py --jobs 6
nice -n 12 python analysis/lead_a_controls.py --jobs 6
nice -n 12 python analysis/lead_a_audit.py --jobs 5
nice -n 12 python analysis/lead_a_conv.py --jobs 6
nice -n 12 python analysis/lead_a_summary.py
nice -n 12 python analysis/lead_a_plot.py
nice -n 12 python -m unittest discover -s analysis -p 'test_lead_a*.py'
```

The summary checks the old TCN, MLP, compact and count-rule replays against the published per-window, per-seed numbers. The tests cover deadline equality, missing fragments, loss weights, filter expansion, image costs, held folds and the early winner.
