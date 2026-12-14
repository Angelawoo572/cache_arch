# How the flat comparison works

[Findings](README.md) · [Previous indicator study](../README.md) · [Frozen parameters](../frozen/indicator.json) · [Five-seed summary](summary.csv)

The earlier [broad search](../search.csv) included flat history in a single-seed diagnostic. Its highest-scoring flat models had additional raw features, different targets and much larger query costs. They had not gone through the five-seed dual-head replay. This comparison uses the same dual-head objective, state, scalar inputs, quantization and calibration method throughout.

## Candidates

The scalar MLP reads three trigger indicators and 18 event or history features. Recency, outcome counts and time averages already carry information from prior events. It receives no sequence vector. A flat MLP concatenates the last H published observations to the 21 scalars, ordered oldest to newest. Each observation adds validity, a joint Fast gap bit, late, timely Stride, timely SPP, log interval, log service and signed line step. This is one dense hidden layer. It uses no convolution and no recurrent weights.

Each model starts a window cold, reads a tagged state before admitting a new commit and consumes the same commit bypass. The three-cycle publication delay, eight-entry FIFO and 32 tags stay fixed across lengths. There is no convolution delay to add as H grows. The flat path uses Q3.5 for both branches to match the scalar MLP. The original exploratory search used a different scale. The [hardware estimate](cost.csv) reuses four masks and valid length, charges two four-bit times and one eight-bit line step per history slot and assumes enough input bandwidth. Reusing the scalar last-sample fields could trim the newest step. These estimates have no RTL validation.

The [screen](search.csv) covers 324 quantized settings and [five seeds each](search_seeds.csv). It considers one, two, four, eight and sixteen steps with the full scalar branch, plus a four-step version with the prior reduced scalar inputs. The 4, 8 and 16-step comparisons hold the scalar network's hidden width, optimizer, training length and INT8 precision fixed. We also include the best flat configuration inside the previous throughput limit so that even a short and narrow network can compete. Its screening score averages fixed-service and recorded-service action AP on early suffixes. The best feasible flat candidate used one step and four units. Its early result prompted one additional scalar control at that width, matched on the remaining settings. See the [screening and training code](../../../analysis/flat_train.py).

## Fit and choose

1. Use the [previous chronological split](../methods.md) with a full 1,024-cycle exclusion at the boundary. The search uses 128,000 prefix examples. Final fits use 359,989 prefix examples. Labels remain shared timely credit and future gap risk. Every tested seed gets its own weights and thresholds.
2. Verify the refitted scalar MLP against every previous weight byte and both AP tests. Score all 124,550,810 anchors with frozen integer weights. Compare C++ scores against direct Python evaluation at all 1,440,000 sampled positions. The [early](early_audit.csv) and [later](later_audit.csv) checks found zero mismatches across 86,400,000 score bytes.
3. [Calibrate](calibration.csv) on early suffixes using the previous one-query-per-cycle and 16-cycle decision control. Collect [inclusive utility and risk thresholds](thresholds.csv) as before. The primary gate requires both tests to pass. Activation rate is an outcome.
4. Keep the 32-lane multiplier budget and the measured early mean trigger spacing of 7.248 cycles. Evaluate the [early replay](early.csv) using each design's own decision delay and query interval. Among candidates inside the spacing limit, [select](selection.csv) the one reaching the largest share of ROB-head stall ticks with ideal line choice after reservations. Average both service screens and all five seeds equally. Break ties by fewer reservations, then fewer indicator bits. This step accounts for lost query opportunities during bursts. It differs from ranking the early examples by AP alone.
5. Compare [later predictions](later.csv) and [omitted-algorithm fits](unseen.csv) on the same 960,000 later samples. The transfer test removes all graphs of the held-out algorithm during weight fitting. The architecture is shared across folds. The same traces have informed earlier design decisions. This test measures transfer within the study.
6. [Replay later windows](windows.csv) under matched timing and again with each model's 32-lane schedule. Use both fixed and recorded service with the same frozen cutoffs. The ideal picker can inspect future line identities after admission. The fixed picker uses the existing deterministic rules. For each replay, the unfiltered control uses that replay's timing. Check the pure MLP against all 320 original matched and hardware window rows, excluding cross-tabs against the tree. Both address policies share the same reservations.
7. Keep the original reference seed from [design.json](../design.json) for the selected model. There is no search over later scores or seeds to pick one lucky fit. The fixed run has one set of weights and one pair of thresholds. The mean over five training seeds is a study result.

## Reproduction

After the [original trace and state preparation](../methods.md), run from the study directory on Sacramento. The following commands repeat the comparison and leave the checked-in frozen weights and replay cache untouched.

~~~sh
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
c++ -std=c++17 -O3 -march=native analysis/neural_infer.cc -o raw/neural/flat_infer
c++ -std=c++17 -O3 -march=native analysis/neural_issuer.cc -o raw/neural/issuer
c++ -std=c++17 -O3 -march=native analysis/frozen_schedule.cc -o raw/neural/frozen_schedule
python analysis/flat_train.py --jobs 12
python analysis/flat_cost.py
python analysis/flat_replay.py --jobs 8
python analysis/flat_report.py --write
~~~

[Export](../../../analysis/flat_freeze.py) is separate from inference. The exporter writes a new candidate directory and refuses to overwrite an existing snapshot. The [runner](../../../analysis/frozen_indicator.py) never imports the trainer. It uses the checked-in manifest and weights, recompiles the pinned integer path on replay and compares the new streams with the published fingerprints. Re-running a sweep cannot silently replace the selected indicator.

On either machine, `python3 analysis/flat_report.py --no-pr` reads the checked-in tables. `python3 analysis/flat_charts.py` rebuilds the plots with NumPy and Matplotlib.
