# A neural gate for local and linked loads

The gate can avoid a large fraction of work, but the saved work has a cost. On the eight later windows, the old gate admitted 979,300 local queries and 795,438 linked queries. The new gate admitted about 230,301 and 306,930. It also passed up about 2,830 local targets and 5,168 linked targets the old gate could have reached. These are differences in opportunity counts. The address generators still have to find the right line and gem5 has to deliver it on time.

**The largest transfer problem is B on PageRank.** A fresh decision from the full fit retained 20,614 of 23,940 linked opportunities there. Training and calibrating without PageRank retained 12,725, even though that fit admitted more B queries on PageRank. The gate loses discrimination on a new access pattern. It would be misleading to attribute this loss to queue contention alone.

![Five-seed model, input, timing and transfer comparisons](gate.png)

## What the gate sees

Stride and SPP continue to run. Every retired load updates [a small table](../../../analysis/brain_c.hh) indexed by a hash of its PC. A matching tag is required. The PC, raw pointer value and future issue time never enter the MLP. Model weights are frozen. Updates enter an eight-entry queue with one write per cycle and three cycles of delay. A read sees only writes that finished before its cycle. If a load used a tagged ML line, the live state records evidence of a need even if the resulting hit obscures the original gap.

The selected network takes 12 inputs and uses one clipped ReLU layer with eight units. The input order is also in the [weight image](models/full_811.txt).

| Source | Inputs |
| --- | --- |
| This load | A usable edge exists, current evidence of need, service cycles |
| Local history | Smoothed interval, time since last gap, recent gap and Stride counts, absolute line step, repeated-step run length |
| Proposed link | Absolute byte stride of the producer, distance in producer steps, recent gap count of the consumer |

Time and magnitude encodings use a bounded logarithm. History counters summarize the last eight published outcomes. Interval and service updates retain the existing quarter-step smoothing. The larger input sets also consider late and SPP feedback, widths, page position, relation type and additional consumer timing. They are measured controls. The twelve-input model retains no direct SPP count.

Six signed integer logits share the hidden layer. The first three score A, B and the additional value of permitting both. The last three classify the next gap as absent, near or farther away within 1,024 cycles. The boundary is a percentile of positive training samples. It is 49 cycles for the reference seed. The live code uses the class to shorten a cached decision's lifetime to a quarter for near gaps and a half for farther gaps when adaptive reuse is enabled.

A and B must independently clear calibrated thresholds. B also requires a published relation. When both qualify, the joint score can suppress A while leaving B available. This is a priority rule. The model can express all four outcomes, but **it did not learn to use both paths together reliably**. Only 28 early calibration events had two distinct positive targets. Across five later runs, just one event passed both action thresholds, and removing the joint cutoff changed neither path's reach. The timing head is diagnostic in fresh or fixed-lifetime runs.

## How the supervision works

[Collection](../../../analysis/brain_c_data.cc) uses the existing Fast-only load logs. Continuous state updates run on the entire history. After the enable point, one complete 1,024-cycle block in sixteen contributes samples. The logger skips events whose lookahead would straddle the existing early train/calibration split or the end of a trace. Only the training prefixes supply gradient updates. The later windows supply the final report.

The input vector is built before the label scan. An independent causal pointer matcher and the earlier typed detector provide logged B relations. The pointer matcher takes priority. The script rotates root distances of 1, 2, 4, 8, 16, 32, 64 and 128 steps across sampled blocks so the gate learns that a relationship can be useful at one distance and too late at another. The trained attention detector supplies these relations during the real run. Changing detectors can shift the gate's input distribution.

* **Timing** uses the earliest positive issue lead of a whole-load Fast gap at the current or linked PC among commits in the next 1,024 cycles.
* **A** considers a later whole-load gap at this PC from one through 32 lines ahead. Its issue time must allow 19 cycles of policy and issue work plus the target's observed service. This tests the spatial range before A picks a particular line.
* **B** looks up the first later demand at the projected producer address. Its returned word supplies a label-only stand-in for a root response. The typed mapping must reproduce the consumer's exact line. The issue lead must cover 27 cycles plus the two observed services.
* **Both** requires different A and B target load IDs. The labeler keeps the first qualifying target per path in commit order. Within each split and path, repeated opportunities for one target share one unit of positive training weight.

The 19- and 27-cycle schedules are reference budgets. The [later table](later.csv) subtracts 1, 4, 8, 16 and 32 additional cycles from the slack of the recorded matches. A 32-cycle delay reduces the fresh full fit's mean retained targets from 12,948 to 12,495 on A and from 26,089 to 23,293 on B. The scan does not substitute another target after a deadline is missed. A target whose demand word was never observed, or whose commit falls outside the observation horizon, can be missed. The logger cannot recover the contents of an arbitrary speculative read. This makes the A range test and the exact B test different forms of evidence. Their target counts should stay separate.

## Choosing the network

The training sample takes 4,096 uniform rows per window, up to 1,024 positive rows from each path and every joint positive, then removes duplicates. The [training code](../../../analysis/brain_c_fit.py) uses class-balanced binary losses for the two actions and a square-root adjustment on the sparse joint loss. Timing uses a three-way softmax loss. Adam fits the weights offline. Post-training quantization gives signed eight-bit weights, integer biases, a rounded shift and clipped hidden activations. Thresholds and reported scores use the integer model.

For each gate, we scan its distinct calibration logits and maximize the fraction of distinct reachable targets minus the fraction of eligible events admitted. A is eligible on all logged loads. B is eligible on loads with a logged edge. The original frozen MLP bounds each path's active count on that same calibration sample. Its comparison gate uses risk at least 32 and utility at least 1 for A, and producer risk at least 32 for B. This reuses the old weights on the new events. The published original C/P/F schedule has a different denominator.

The mean of the two path scores ranks candidates. Within one seed standard deviation of the best mean we prefer fewer MACs. This heuristic describes variation between fits. It does not establish statistical significance. No activation fraction is prescribed. All rankings here are before joint system contention.

| Five-seed early comparison | Mean score | A AP | B AP |
| --- | ---: | ---: | ---: |
| 12 inputs, 2 hidden | 0.376 | 0.189 | 0.049 |
| 12 inputs, 4 hidden | 0.545 | 0.268 | 0.080 |
| **12 inputs, 8 hidden** | **0.626** | 0.350 | **0.126** |
| 20 inputs, 8 hidden | 0.572 | 0.366 | 0.085 |
| 32 inputs, 8 hidden | 0.597 | **0.429** | 0.094 |

The [screen](sweep.csv) covered 18 configurations with five seeds. It varied input sets, hidden width, shared versus binary supervision, timing quantile, learning rate and epochs. The [matched refits](probes.csv) repeat the loss, timing and optimizer checks on the selected shape and mask each input individually with the initialization held fixed. The selected training run used 12 epochs, a learning rate of 0.01 and the median timing split. Using the lower quartile gave a nearly identical score of 0.6258 versus 0.6260. The timing boundary is weakly identified.

**Root distance carries the strongest signal in this logger.** Zeroing it reduced the score to 0.471 and B average precision to 0.051. Removing the interval reduced the score to 0.584 and removing Stride history to 0.593. Removing the current need bit gave 0.627. Replacing shared credit with binary labels gave 0.571. The dependence on root distance deserves scrutiny for a live detector that selects its own distances.

## Later transfer

The following comparison uses a fresh decision per event so cache lifetime cannot explain differences between models. Counts are per seed, summed over eight later windows. The variation is the sample standard deviation across five seeds. The original frozen image has only its published seed. In each held-out fit we remove that algorithm from gradient updates and threshold calibration. The architecture is shared across folds and was selected on the pooled early set.

| Gate | A admitted | A retained of 17,157 | B admitted | B retained of 31,277 |
| --- | ---: | ---: | ---: | ---: |
| Old frozen MLP | 979,300 | 15,778 | 795,438 | 31,257 |
| Full fit | 230,301 | 12,948 ± 52 | 306,930 | 26,089 ± 538 |
| Algorithm held out | 339,961 | 12,902 ± 498 | 374,051 | 17,677 ± 5,549 |

BFS contributes 11,329 of the full fit's 12,948 A targets. On B, removing PageRank from the report leaves 5,475 of 7,337 targets for the full fit and 4,952 for held-out models. CC falls from 442 to 174 of 941. BFS rises from 534 to 629 of 741. The transfer cost is uneven. Average precision, averaged equally over windows and seeds for the full fit, is 0.799 for a gap, 0.345 for a near gap, 0.135 for A and 0.072 for B given a link.

[Per-window counts](later.csv) include a second omitted-program result using that fold's own proxy reuse setting. Use the rows named `omitted_fresh` for the table above.

## Timing and storage

The [first reuse estimate](reuse.csv) allows every fresh request to start immediately. A matching pending cached request blocks reuse until publication. The full model therefore chose a fresh decision. In a second [isolated queue experiment](pressure.csv) we charge the two-cycle lookup, keep at most eight outstanding scores, allow repeated requests until publication, start lifetime at the original event and subtract queue delay from target slack. The table uses the same 623,894 early calibration events.

| 32 lanes | Score evaluations | Dropped | Timely A of 6,142 | Timely B of 6,220 |
| --- | ---: | ---: | ---: | ---: |
| Fresh | 386,353 | 237,541 | 4,626 | 2,795 |
| Fixed 64 cycles | 314,093 | 117,053 | 4,998 | 4,212 |
| Fixed 256 cycles | 233,347 | 68,139 | 5,057 | 4,683 |
| Fixed 1,024 cycles | 166,911 | 29,373 | 5,160 | 5,043 |
| Adaptive up to 1,024 | 183,465 | 34,715 | 5,128 | 4,865 |

Fixed 1,024 cycles also retained the most targets in the isolated 8- and 16-lane comparisons. These sampled blocks begin cold for reuse, use compressed tags and exclude contention with address generation and relation discovery. The live scheduler uses full tags and shared resources. The trace experiment motivates testing reuse there.

Each evaluation performs 144 MACs. At 32 MACs per cycle the two layers occupy 3 and 2 array cycles, followed by three pipeline cycles for a modeled latency of eight. The packed image uses 144 weight bytes, 56 bias bytes, 8 input-selection bytes, 12 threshold bytes and one shift byte. The state table uses 32 × 258 bits. Eight 223-bit queued writes plus 39 control bits bring the history to 10,079 bits. Including the 221-byte image gives **1,481 bytes** before the system decision cache, lookup queue, shared array and interconnect. This is a bit budget. It excludes SRAM layout and physical timing.

Across the [30 exported fits](models.csv), 503,155 calibration rows matched the deployed C++ signed utility logits, decisions, timing class and reuse lifetime. [State tests](../../../analysis/test_brain_c.cc) check strict publication order, tagged rescue, replacement and write overflow. [The image tests](../../../analysis/test_brain_c.py) round-trip every exported weight file.

## Reproduce on Sacramento

Run from the study root with the existing M11 loads, frozen bundle and M12 sample records. The CPU run uses NumPy and the existing project environment.

```sh
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 12 python analysis/brain_c_data.py --jobs 6
nice -n 12 python analysis/brain_c_train.py --jobs 6
nice -n 12 python analysis/brain_c_probes.py --jobs 6
nice -n 12 python analysis/brain_c_pressure.py
nice -n 12 python analysis/brain_c_eval.py --jobs 6
nice -n 12 python analysis/test_brain_c.py
nice -n 12 python analysis/brain_c_plot.py
```
