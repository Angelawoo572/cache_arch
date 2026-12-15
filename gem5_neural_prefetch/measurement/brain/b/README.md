# B learns a relation, then applies it to a returned value

The later-window replay finds 1.44 million potentially timely target matches for the typed path. A geometric matcher finds almost exactly as many. Restricting the attention model to direct pointers leaves about 20 thousand. **Most of the opportunity comes from representing scaled addresses.** How much of that survives translation, bandwidth limits and interference is a separate question for the live runs.

![Typed plans and input ablations](relations.png)

## What happens on one load

1. At consumer commit, read earlier committed loads. A nearby eight-byte pointer may propose a displacement within 63 bytes. For a free base, require the same producer PC and width at the same dynamic separation on the previous consumer occurrence. Its value must have changed, and a transform must predict the exact change in the consumer byte address. The seven functions are `v << s` for shifts 0 through 3, and `(v >> k) << (k - 3)` for bitmap groups of 64, 32 and 8 bits. Keep the first consistent form at each separation and infer the base by subtraction. This supplies a finite set of candidates without a static PC list.
2. The current consumer supplies a query. Each candidate supplies a key. Project both and compare the dot products with a learned null key. The largest score wins if its margin over null reaches the calibrated threshold. A winning record transports the actual producer identity, operand width, base and transform. For example, a value that advances by three while the consumer address advances by twelve suggests a four-byte scale. The next changed value must confirm the relation before it can issue.
3. A producer-indexed table accumulates support when both the root address and the observed value differ from the last supporting pair. A competing transform decrements existing support before replacement. Publication occurs strictly after its ready cycle. One unambiguous match to a published relation can refresh the entry without another projection. Busy compute lanes can drop a new observation while a previous edge remains readable. Weights stay frozen.
4. At a later producer commit, B returns a published edge and a signed estimate of the producer step. A stride disagreement reduces the stream counter. A zero step or an unsupported stream suppresses a new root. C can authorize that root at `current VA + step × lead`. When the actual cache data returns, extract the specified field and apply `base + transform(value)`. The same published table can provide the next edge. The live simulator controls admission, translation, duplicate checks, issue and queueing.

The learned part selects a plausible **producer and transform** or abstains. It cannot synthesize a transform outside the seven forms. Value equality and address equality alone cannot prove an architectural dependency. An equal-stride coincidence, a changing dynamic separation, a branch or an irregular producer stream can defeat this design.

## Inputs and labels

| Query from consumer | Key from candidate |
| --- | --- |
| Constant, width, byte offset | Constant, producer width, signed transform |
| Observed service, current Fast gap | Direct-pointer flag, producer stride counter |
| Consumer stride counter, valid previous pair, log address change | Separation in loads, producer service, age in cycles |

PCs address the tables. Neither PC numbers nor raw data values enter the projections. The 32-entry history ring retains current and earlier pairs. The current producer must be within 1,024 cycles. The earlier consumer must be within 16 committed loads. A 32-row four-way table stores stream state and a 16-row four-way table stores published edges. Both candidate and commit order are causal.

[`typed_b_sample.cc`](../../../analysis/typed_b_sample.cc) forms samples before joining future labels. For each candidate, the labeler checks later distinct roots with a changed value, over the next 64 committed loads or 1,024 cycles, whichever ends first. An exact repetition requires the same consumer, separation, width and byte address under the learned transform. We compare three training targets. **Stable** counts exact repetitions. **Useful** counts exact repetitions on a Fast gap. **Joint** sums those counts. Each score is divided by its eligible trials, then normalized across candidates. A row without a positive target goes to null. The loss is cross-entropy over the valid keys and null. This is a future test of a relation. Choosing the nearest past address as the training answer would make the geometric baseline circular.

The packed streams use the existing Fast feedback bits. The delayed labeler never crosses the train/calibration boundary. The first 75% of sampled trigger positions in each early window set the training interval. The reservoir keeps up to 8,000 candidate-bearing loads per split per window. The first training seed screens 162 configurations with histories 4, 8 or 16, dimensions 2 or 4, three labels, three learning rates and three stopping points. Each model selects its null threshold on the remaining early data. F1 uses a common denominator of frames with any useful positive among all 16 possible lags. A correct prediction must choose a useful key.

| Best result within each constraint | Calibration F1 |
| --- | ---: |
| History 4 | 0.89912 |
| History 8 | 0.90309 |
| History 16 | 0.89997 |
| Stable target | 0.89309 |
| Joint target | 0.89324 |
| Useful target, dimension 2 | 0.90237 |
| Useful target, dimension 4 | 0.90309 |

The selected model uses eight lags, four dimensions, the useful label, learning rate 0.015 and ten epochs. It scores **0.8093 ± 0.0021** on the later reservoir across five training seeds. The paired two-dimensional model retains the same lag limit, target and lead settings. Its own early calibration selected the same rate and stopping point. Its later F1 is **0.8145** with half as many projection MACs. This small difference deserves a live comparison. There is little evidence that learned ranking resolves ambiguity. For seed 811, 1,173 accepted ambiguous frames have a correct key, the same count as taking the first valid key on the same admissions.

### Which inputs matter?

[Feature removal](features.csv) fits the same architecture again with each group masked during training, calibration and testing. The columns below give mean later F1 over the same five seeds. Masking transform features hides the shift and direct-pointer bit from the key. The address generator still supports all seven forms.

| Removed inputs | Later F1 |
| --- | ---: |
| None | 0.80931 |
| Width and offset | 0.81526 |
| Service times and producer age | 0.80709 |
| Current consumer gap | 0.80943 |
| Stride counters | 0.81187 |
| Prior pair and address difference | 0.81247 |
| Transform and direct-pointer bit | 0.76261 |
| Separation in loads | 0.80694 |
| Entire query context | 0.77581 |
| Entire key context | 0.74166 |

The strongest individual signal is the type of mapping. Several other features fail to improve generalization in this experiment. The width and offset ablation is a candidate for a future smaller model. We left the previously selected live image frozen to avoid tuning on later data.

## How far ahead to issue

The dense calibration sweep uses the first seed on the early suffixes with up to 1,024 cycles of preceding history. It takes support 2, 4, 8 or 16 and tries powers of two from 1 to 128 **producer occurrences**, independently by form. The criterion is the sum of potentially timely gap matches. Ties across support settings favor higher support. An unobserved form takes the pooled distance.

| Transform | Selected lead | Early matches at support 2 | Alternative |
| --- | ---: | ---: | --- |
| Unscaled, including direct pointers | 8 | 71,507 | 22,819 at 4 |
| Scaled by 2, 4 or 8 | 32 | 198,433 | 196,770 at 64 |
| Bitmap | 2 | 26 | 11 at 1 or 4 |

Support 2 gives 269,966 matches against 269,861 for support 4. The narrow margin and scarce bitmap examples make these weakly identified choices.

[`typed_b_eval.cc`](../../../analysis/typed_b_eval.cc) runs the same integer learner as gem5. Only the evaluator looks forward. It verifies the projected root address and width at the specified future occurrence, takes that logged word as a stand-in for a returned value, then searches the following 16 loads for a matching consumer line. The root and consumer must fall within 1,024 cycles. A timely target must be a Fast gap with an issue time allowing 27 cycles of handoff plus both logged services. This fixed delay follows the C labeler's one-hop timing convention. Discovery uses a separate 32-lane budget with up to eight cycles of waiting. The full simulator replaces those assumptions with a shared scheduler and actual cache responses.

A target counts once per form and distance in each replay. Sums across forms can count the same target more than once. A plan counts whenever an eligible edge is read. These proxy counts precede Indicator gating, duplicate checks, traffic and queue limits. The replay does not capture pollution or IPC. Its timing and fixed-occurrence matching can err in either direction.

## Later windows

| Method | Potentially timely | Without PageRank | Plans before gating |
| --- | ---: | ---: | ---: |
| Typed attention | 1,443,726 ± 48 | 335,423 | 14,432,708 |
| Smallest absolute base | 1,443,626 | 335,320 | 14,778,296 |
| Same rule charged for ranking | 1,443,623 | 335,317 | 14,761,661 |
| Direct-pointer attention | 20,244 ± 52 | 20,244 | 1,805,306 |
| Omitted algorithm, transferred lead | 524,784 ± 26 | 52,918 | 14,470,795 |
| Omitted weights, shared lead | 1,443,570 ± 152 | 335,267 | 14,470,795 |

The learned rows show five-seed means. Uncertainty is the sample standard deviation across initializations. Both deterministic rules minimize absolute inferred base and resolve ties by nearest earlier producer. They see the same typed proposals as the full model. The charged version reserves the same arithmetic cost per rank operation. The pointer restriction uses the full weights on a reduced candidate set.

**Lead selection is the main transfer failure in this replay.** Leaving out PageRank moves the scaled lead from 32 to 16. Leaving out SSSP moves it to 64. With seed 811 the two PageRank windows drop from 1,108,303 matches to 471,866 under omission. Restoring the shared distances almost restores the aggregate, including outside PageRank. The shared-lead diagnostic uses calibration from the held program. Fold weights and null thresholds omit that algorithm. Fold lead selection removes its rows from the shared architecture's first-seed dense screen. This evaluates transfer conditional on a common model search and common screening weights. It does not provide independent model selection per fold.

## Timing and storage

The two projection matrices and null vector occupy 68 signed bytes at dimension four and 34 at dimension two. The integer scorer scales by 32, rounds each projection with `(sum + 16) >> 5` and accumulates dot products before thresholding. One rank costs `9 × dimension × (candidate count + 1)` MACs. The selected rank needs 72–324 MACs and 3–11 issue rounds at 32 lanes, followed by one result cycle and four cycles for verification. A cached edge uses the independent two-cycle read path. Exact matching still needs up to eight candidate comparisons over seven shift forms. Those comparisons have real hardware cost outside the MAC count.

A packed implementation with 64-bit addresses and PC tags uses 944 bytes for recent loads, 732 for stream contexts, 760 for published edges and 380 for delayed updates. Adding 68 weight bytes and 12 configuration bytes gives 2,896 bytes. Allowing eight complete candidate snapshots in flight adds up to 2,760 bytes. This estimate excludes shared arithmetic registers and port circuitry. A timing model cannot establish a physical clock frequency.

## Evidence and commands

The [screen](screen.csv), [support and lead sweep](lead.csv), [selected settings](selected.csv), [calibration](calibration.csv), [later integer checks](heldout.csv), [narrow check](narrow.csv), [per-window replay](later.csv), [shared leads](common.csv) and [aggregate](aggregate.csv) preserve the measurements. In `later.csv`, MACs and update counts repeat once per transform. Sum them only from form zero. The aggregation script already does this.

Run on Sacramento from the study root with the project environment active. The model tests compare every C++ integer margin and accepted index against NumPy, including the null outcome.

```sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 12 python3 -B analysis/typed_b_data.py
nice -n 12 python3 -B analysis/typed_b_fit.py
nice -n 12 python3 -B analysis/typed_b_eval.py
nice -n 12 python3 -B analysis/test_typed_b.py
nice -n 12 python3 -B analysis/typed_b_narrow.py
nice -n 12 python3 -B analysis/typed_b_diagnostics.py
```
