# Does ordered history help A choose a distance?

**The load's distance counts matter most.** Eight prior events raised average precision for finding any useful bin from 0.357 to 0.461. Shuffling those events before retraining reached 0.470. On positive examples, the selected TCN picked a useful bin 26.2% of the time, compared with 27.0% from the current inputs alone. In the dense replay the count rule did better than either network on this bank.

![Matched opportunity ranking and net additional loads](distance.png)

These results isolate A on the frozen commit opportunities. They use the original producer and fill actions, a new reservation calendar and a fixed trace. A change in queue timing can move another path's request. The joint experiment has its own scheduling model. None of the numbers here measure IPC.

## What A does

At each admitted load commit, a tagged table looks up the consumer PC. It keeps 16 anchors per entry in the selected layout. An anchor records a prior line and trigger, the scheduled handoff, proposed distance and reward. A gap can update a matching anchor only after the load commits, the data returns and the update publishes. Its line must fall ahead of the anchor, its demand must be within 1,024 cycles of the trigger, and service must have fit after the handoff. An abstention can still supply distance evidence using its ready time. It earns no reward. Every fourth matching observation halves the saturating counts. The PC indexes storage and never enters the neural network.

The eight forward bins cover lines +1 through +32 in groups of four. Current inputs are the peak-normalized counts, recent useful fraction and byte step. Prior snapshots also include the earlier load's gap and late bits. A two-tap causal convolution uses dilations 1, 2 and 4, with four channels at each layer. The readout joins the last published four outputs to today's ten inputs, applies four clipped hidden units and scores eight bins plus abstention. It uses one new convolution per layer per accepted update. A pending write at the lookup cycle stays invisible. Eviction clears the history and cancels pending writes for that slot.

The best bin competes against abstention through an integer logit margin. If it passes its early cutoff, A offers the first line in that bin absent from the last four reserved lines. A rejected proposal releases its reservation. A delayed one requests a later slot. Only state changes online. These runs do not retrain weights or regenerate a new demand trace.

## Selection and measurements

The label divides each timely fragment's credit among eligible commits within a split, then sums by distance bin. Zero positive mass gives the abstention target. Eight early windows contribute 8,192 sampled commits per window per split. Training ends a full prediction horizon before the early boundary. Logged examples use the same frozen prior actions and an eight-cycle minimum publication delay. Dense replay replaces both with the proposed policy and actual modeled delays.

The [first screen](screen.csv) crossed four distance-bank layouts, 2/4/8 previous commits, 2/4 channels and a linear or four-unit readout. [Refinement](refine.csv) varied timing inputs, rates 0.002/0.006/0.015 and checkpoints 3/6/10. The screens produced 1,110 quantized checkpoints across five seeds, including repeated settings. On logged examples the screening score is recovered shared credit divided by best-bin credit, less the fraction emitted. [Dense early validation](choice.csv) tested ten finalists, three cutoff policies and all five seeds. It maximized net timely loads under the earlier proposal cap scaled to that suffix. The winner used rate 0.015 and epoch 6, with each seed's margin cutoff taken from its early upper quartile. This calibration imposes no later send ratio.

All reported predictions use integer arithmetic. The main search uses floating-point Adam with quantized checkpoints. The QAT control uses an integer forward pass in every training batch and straight-through gradients. The residual control removes early fragments covered by an optimistic two-hop estimate, leaving 21,325 of 23,893 positive training events. The masks affect labels only. They are a proxy for overlap with B and assume no contention.

| Later result | Gained | Lost | Net ± seed SD | Net outside PageRank | Proposals | Windows ≥ global |
|---|---:|---:|---:|---:|---:|---:|
| Count rule on the selected bank | 38,865 | 129 | 38,736 | 31,163 | 996,999 | 5/8 |
| Current inputs only | 35,964 | 6,462 | 29,502 ± 3,191 | 30,003 | 938,464 | 4/8 |
| Selected causal TCN | 35,074 | 9,264 | 25,810 ± 2,564 | 28,374 | 889,774 | 4/8 |
| Shuffled, matched time | 35,586 | 9,742 | 25,844 ± 2,429 | 28,959 | 892,086 | 4/8 |
| Quantization-aware training | 35,821 | 10,032 | 25,789 ± 1,573 | 29,204 | 897,830 | 4/8 |
| Residual labels | 36,803 | 9,787 | 27,016 ± 2,024 | 30,217 | 832,316 | 4/8 |
| Shortest-bank finalist | 30,927 | 585 | 30,342 ± 5,039 | 23,468 | 462,909 | 3/8 |
| Held algorithm, selected layout | 35,288 | 4,852 | 30,437 ± 4,523 | 27,961 | 738,118 | 3/8 |

Gains and losses count full loads against the original preset. A whole load requires every missing fragment. The global list is the separate per-window benchmark. None of these rows clears the earlier requirement of 30,000 net, at most 1.5 million proposals and six passing windows. The held-algorithm row pools refits that excluded the evaluated algorithm from training and cutoff calibration. The layout and upstream gate remain fixed from pooled work. Seed SD measures initialization sensitivity on these traces.

- The [paired difference](paired.csv) between ordered and shuffled TCN is −34 ± 2,780 loads. Removing the distance counts drops the mean to −190. Removing reward or byte step yields +24,400 or +24,517. Adding service and interval together yields +24,626. The evidence for retaining ordered convolution is weak.
- [PageRank on Kron](by_window.csv) loses 6,199 net while PageRank on Urand gains 3,635. The selected TCN gains 19,579 in BFS on Urand alone. The total hides this concentration.
- [Scheduling sensitivity](dense_later_summary.csv) is large. Holding each abandoned reservation until its result arrives changes +25,810 to −48,836. Charging the shuffled network for reordering and rebuilding its full history changes +25,844 to +4,830. The matched shuffle isolates order. It is an optimistic cost control.

## Cost on 32 shared MAC lanes

| Variant | State incl. taps and pending writes | Model | Read + update MACs | Issue cycles | Added latency |
|---|---:|---:|---:|---:|---:|
| Current only | 7,911 B | 132 B | 76 + 0 | 5 | 9 cycles |
| Selected TCN | 9,271 B | 359 B | 92 + 160 | 10 | 14 cycles |
| Shortest bank | 3,071 B | 138 B | 40 + 48 | 6 | 8 cycles |
| Rebuilt shuffled TCN | 11,191 B | 359 B | 92 + 480 | 20 | 24 cycles |

The selected total is 9,630 logical bytes, including 1,280 for temporal state and 80 for pending writes. The base table includes the prior 166-bit recent-line filter and 240-bit byte-step sidecar. Model storage covers INT8 weights, 32-bit biases, layer shifts and cutoff. These estimates exclude synthesis overhead, MAC datapath, work buffers, interconnect and translation. The distance bank assumes enough bandwidth to compare its anchors on publication. The selected replay drops 22,811 compute requests out of 4,055,672 opportunities and another 3,588 state writes. Mean trigger-to-issue delay on issued lines is 42.8 cycles.

[Every later result](standalone.csv) · [Matched held-out scores](matched_summary.csv) · [Per-window details](by_window.csv) · [Hardware and cutoff per seed](selected.csv) · [Early residual masks](residual_targets.csv)

## Reproduction

Run from the study root on Sacramento with the frozen address and feedback records in place. The residual command also needs the early `raw/plan/<window>/supplement.u8` masks from the plan trace. Use one BLAS thread per worker.

```sh
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
nice -n 12 python analysis/stream_a_data.py --jobs 6
nice -n 12 python analysis/stream_a_fit.py --jobs 6
nice -n 12 python analysis/stream_a_select.py --jobs 6
nice -n 12 python analysis/stream_a_residual.py --jobs 6
nice -n 12 python analysis/stream_a_controls.py --residual --jobs 6
nice -n 12 python analysis/stream_a_controls.py --jobs 6
nice -n 12 python analysis/stream_a_diagnostics.py --jobs 6
nice -n 12 python analysis/stream_a_transfer.py --jobs 6
nice -n 12 python analysis/stream_a_qat.py --jobs 6
nice -n 12 python analysis/stream_a_compare.py
nice -n 12 python analysis/stream_a_figure.py
nice -n 12 python -m unittest discover -s analysis -p 'test_stream_a*.py'
```

The tests compare 11,200 incremental C++ queries with explicit Python recomputation, including cold starts, delayed publications, queue overflow, unavailable work and slot replacement. They also check the weighted gradient, saved image dimensions, fold coverage and early winner.
