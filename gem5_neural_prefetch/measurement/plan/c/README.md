# Neural indicator for plans

Predicting a gap is much easier than finding an action that can help. Of the 262,144 early development offers, **82.05%** preceded a gap and **4.59%** earned positive credit. [Risk alone](heads.csv) admitted 53.83% of offers and retained 77.62% of credit. Utility alone admitted 16.70% and retained 81.44%. Using both cuts admitted 17.91% and retained 83.70%.

The best early classifier was a 16 → 16 → 2 MLP. Its 16 inputs combine three plan-type bits, recent gap and late counts, timely Stride and SPP counts, interval and service time, confidence, evidence strength, distance, pending requests for the same line and consumer, queue pressure and estimated lead. A uses the recent useful fraction and peak bin strength. B uses relation confidence and support. [Feature assembly](../../../analysis/plan_features.hh) gives the exact scaling.

| Early candidate | MACs | Bits | MAC cycles | Result cycles | Objective |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 → 4 → 2 | 40 | 549 | 2 | 4 | 0.5849 |
| [16 → 4 → 2](compact.csv) | 72 | 805 | 3 | 5 | 0.6375 |
| [24 → 4 → 2](small.csv) | 104 | 1,061 | 4 | 6 | 0.6476 |
| 16 → 8 → 2 | 144 | 1,509 | 5 | 7 | 0.6496 |
| 24 → 8 → 2 | 208 | 2,021 | 7 | 9 | 0.6529 |
| [16 → 16 → 2](selected.csv) | 288 | 2,917 | 10 | 12 | 0.6579 |

Each row maximizes retained credit minus admission rate at that compute budget. Limiting the search to three or four MAC cycles costs at most 0.021 of the validation score and saves six or seven cycles. The [joint replay](../) tests whether those cycles matter under contention.

## Transfer to later windows

The positive rate for A drops from 18.19% in the training prefixes to 0.85% in development. The two PageRank windows and BFS urand together account for much of this change. Root proposals move from 11.18% to 9.74%, and child proposals from 16.70% to 16.26%. The [later counts](later_samples.csv) include every logged offer, so busy windows weigh more than in the equal-size early samples.

The 6,941,555 later offers include 130,019 positive examples (1.87%). Utility AP falls from 0.2950 on development data to 0.0325 ± 0.0061. Risk AP stays high at 0.9300. The selected scorer retains 31.20% of credit overall and 31.46% outside PageRank. These are decisions on fixed offers. The issuer can change which follow-up actions actually exist.

| Frozen policy | Utility AP | Admitted | Retained credit, mean ± SD |
| --- | ---: | ---: | ---: |
| Plan type and confidence | 0.0350 | 28.93% | 39.04 ± 0.35% |
| Risk cut alone | — | 57.03% | 50.69 ± 23.17% |
| Utility cut alone | 0.0325 | 15.75% | 25.11 ± 10.61% |
| Both cuts, 16 → 16 → 2 | 0.0325 | 16.29% | 31.20 ± 10.21% |
| Both cuts, 16 → 4 → 2 | 0.0285 | 17.79% | 32.14 ± 19.97% |
| Both cuts, 24 → 4 → 2 | 0.0262 | 14.86% | 23.89 ± 3.96% |
| Omit tested algorithm, 16 → 16 → 2 | — | 8.29% | 12.52 ± 7.56% |

The scorer struggles most with B root fetches. Utility AP for root proposals is 0.0247 against a 0.0253 positive rate. Child AP reaches 0.0630 against 0.0522. Omitting CC cuts retained credit on CC kron from 76.16% to 2.80%, accounting for most of the overall transfer loss. The [per-seed results](later.csv) show how variable this is.

In the [matched controls](summary.csv), removing plan descriptors lowers the full model’s mean objective from 0.2226 to 0.0544. Removing feedback gives 0.1372. Removing timing gives 0.1887. These differences are sensitive to initialization. We kept the early choice frozen.

## What the scorer learns

Each A line, B root and B child gets its own decision from the same frozen MLP. It can accept multiple actions. Features use published feedback and current queue state. The network sees neither raw PCs nor addresses.

- **Risk** learns a consumer gap in the next 1,024 cycles by binary cross-entropy.
- **Utility** learns signed credit divided by the training RMS via half squared error. [The logger](../../../analysis/plan_teach.cc) proposes A’s strongest bin and B’s early-selected counter distance. A successful fragment shares one unit across timely matches. Each child passes its share to its root within the same split. A second issue calendar measures displaced P/F opportunities over the next 32 cycles and deducts that loss. Both root and child can earn credit, so the sum cannot measure distinct loads.
- **Calibration** sweeps all effective inclusive cutoff pairs per seed, without a prescribed admission rate. Retention equals admitted signed credit divided by total positive credit. −512 opens a head. A utility cutoff of 512 disables sending. Positive credit defines a hit for utility AP, with tied integer scores grouped together.

## Chronology and controls

1. Uniformly sample up to 32,768 offers per early window and [time split](samples.csv). Fit the [three input sets](policy.json) at hidden widths 4, 8 and 16 with Adam, batch size 512, learning rates 0.002, 0.006 and 0.015 and checkpoints at 3, 6 and 10 epochs. Five seeds give [405 evaluations](fits.csv).
2. Within one standard error of the [peak mean score](search.csv), prefer fewer MAC cycles, then fewer bits, then the higher score.
3. [Refit controls](controls.csv) with gains alone or with just plan type and confidence. For each feature omission, mask one group during training and zero its weights for inference. Compare to the full 24-input model at the same width, rate and epoch.
4. [Refit the readout and cuts](omit.csv) excluding each algorithm’s early windows. Test only on that algorithm’s later windows. Compute AP within each fitted model and pool thresholded decisions for retained credit. The architecture and logged offers are shared, so this tests readout transfer alone.

## Hardware accounting

An int8 feature vector feeds an int8 projection with 32-bit accumulation, shift and a clipped ReLU. Two projections produce signed Q5 scores clipped to [−512, 511]. Each shift rounds to nearest with ties to even. We charge 8 bits per connection, 32 per bias, two 8-bit shifts, two 10-bit cutoffs and one disable bit. This assumes fixed input wiring. The text checkpoints hold decimal values for the simulator.

The 32-lane datapath computes four eight-element dot products per cycle. The hidden layer uses `ceil(inputs / 8) × ceil(hidden / 4)` cycles. Both heads together take `ceil(hidden / 8)` cycles. We add one cycle to read the vector and one for the final decision. These latencies exclude waiting for the shared datapath. A single in-flight evaluation can hold the input and hidden vectors plus four 32-bit accumulators in 48 B for the selected model, 36 B for the 16 → 4 → 2 model, or 44 B for the 24 → 4 → 2 model. These are storage estimates before adding the shared history, pending tags, queue and pipeline registers.

## Reproduce

After generating the plan logs, run from `gem5_neural_prefetch` on Sacramento.

```bash
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
nice -n 12 python -m unittest discover -s analysis -p 'test_route_model.py'
nice -n 12 python analysis/route_train.py --jobs 5
nice -n 12 python analysis/route_frontier.py --jobs 4
nice -n 12 python analysis/route_eval.py --jobs 4
```

[Training](../../../analysis/route_train.py) checks each integer image against the [C++ scorer](../../../analysis/route_mlp.hh) on its full development sample plus 2,048 boundary and random inputs. All 31,733,760 score pairs matched exactly across 135 exports. [Later evaluation](../../../analysis/route_eval.py) uses the C++ scores and records [stream digests](streams.csv).
