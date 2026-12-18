# Do denser histories improve self attention?

**No mean improvement across the six matched shapes.** At width 4 with four tokens, dense history reaches 7.6 more timely targets for 30.8 extra proposals on average. Its proxy F1 trails sparse history by 0.155 percentage points even if all earlier projections are ready. Charging 15 extra cycles reduces dense F1 from 88.819% to 85.453% after recalibration.

There is a small order signal at width 4 and eight tokens. Ordered dense history beats the retrained permutation control for four of five fits, by 0.198 ± 0.196 points on average. It still trails sparse history. The effect varies with shape and initialization.

## Five paired seeds, five development tails

The tails are held out of gradient training and used for calibration. These are offline target counts and proxy F1 scores. They give no estimate of IPC or transfer to new programs. T counts the current event. The last two columns subtract the retrained permutation score from the chronological score for the same seed, in percentage points. All ± entries are sample standard deviations over seeds.

| Width | T | Sparse F1 % | Dense F1 % | Dense F1 % with projection | Sparse order Δ | Dense order Δ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4 | 88.635 ± 0.161 | 88.047 ± 0.764 | 85.050 ± 0.443 | +0.014 ± 0.076 | −0.066 ± 0.218 |
| 2 | 8 | 87.716 ± 0.293 | 85.950 ± 1.760 | 83.913 ± 1.608 | +0.023 ± 0.120 | −0.467 ± 1.373 |
| 2 | 16 | 86.114 ± 0.159 | 85.499 ± 0.792 | 84.656 ± 0.475 | −0.023 ± 0.050 | −0.098 ± 0.127 |
| 4 | 4 | 88.974 ± 0.266 | 88.819 ± 0.213 | 85.453 ± 0.312 | +0.004 ± 0.249 | +0.260 ± 0.527 |
| 4 | 8 | 86.581 ± 0.312 | 86.348 ± 0.208 | 86.153 ± 0.187 | −0.003 ± 0.049 | +0.198 ± 0.196 |
| 4 | 16 | 86.732 ± 0.290 | 86.073 ± 0.358 | 84.763 ± 0.282 | −0.001 ± 0.090 | +0.077 ± 0.262 |

The arrows show cached → on-demand projection for dense history. The dense target counts use the cutoffs recalibrated at each latency. A higher proxy F1 can correspond to fewer timely targets if the chosen cutoff also reduces requests.

| Width | T | Scorer cycles | Rank-zero ceiling | Sparse targets | Dense targets |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4 | 33 → 45 | 3,702 → 3,509 | 3,469.2 | 3,405.2 → 3,155.2 |
| 2 | 8 | 41 → 69 | 3,681 → 3,461 | 3,386.6 | 3,249.2 → 3,058.0 |
| 2 | 16 | 57 → 117 | 3,496 → 3,263 | 3,184.6 | 3,089.0 → 2,998.2 |
| 4 | 4 | 37 → 52 | 3,696 → 3,498 | 3,474.2 | 3,481.8 → 3,112.2 |
| 4 | 8 | 45 → 80 | 3,509 → 3,455 | 3,225.6 | 3,214.4 → 3,199.6 |
| 4 | 16 | 63 → 138 | 3,470 → 3,141 | 3,223.2 | 3,187.6 → 2,933.8 |

## What changed

* Both histories end at the same callback. Current x, candidate rows, validity mask, association geometry and outcome labels are identical. Sparse history contains the previous T−1 table hits. Dense history contains the previous T−1 distinct-line visits. A visit begins at the first retirement on a different line, strictly before the callback. A later return to the same line starts a new visit. The state restarts at each split boundary.
* A dense visit uses 16 nibbles. They encode current and preceding PC folds, PC repeats at lags one and two, log line distance, direction, same page, pointer evidence from the preceding visit's first three returned values, prior and current log service, two log retirement gaps, prior log distance, prior direction, prior pointer evidence and repeated stride. The encoder can compute them at retirement. The dense versus sparse comparison changes both the time scale and the token fields.
* All variants use [single-head self attention](networks.md), identical 32-hit batches, the final 16 supervision positions, five paired seeds and the saved timely training schedule. For each source, the control retrains with a fresh permutation of whole history tokens in each training window. The query stays last. Evaluation always uses chronological data. Local order cues inside tokens survive permutation. The comparison tests the value of consistent order across tokens given those cues.
* [Windowed Q6 inference](../../../analysis/tline_dense.cc) reproduces all five saved sparse calibration results. [Training and scoring](../../../analysis/tline_dense.py) use the same credit convention as [the fit](../../../analysis/tline_fit.py). The proxy is twice unique timely marginal target IDs divided by grants plus a common 3,756-target reference. The rank-zero ceiling gives every candidate first issue priority. The ranked ceiling charges its actual rank. Neither ceiling assumes the scorer can identify every eligible target.

## Cost assumptions

A cached dense history would need projections at 308,608 visits for 5,512 queries on these tails. Each additional token costs 36 MACs at width 2 or 80 at width 4. The equal-latency case assumes all keys and values are ready, ignoring projection conflicts and energy. An uncached history retains 8(T−1) bytes of packed feature vectors, then pays four or five extra cycles per row to encode the source, produce its key and apply the two nonlinearities. The estimate serializes those stages with 32 MAC lanes and eight nonlinear lanes. It omits metadata, feature extraction and memory contention.

[Per-fit rows](dense.csv) include both charged estimates. Weights and training labels stay unchanged. `charged_fixed_*` keeps the original degree and cutoff. Other `charged_*` fields recalibrate degree and cutoff at the longer latency. Costs represent hypothetical execution schedules. These offline fits do not select a deployment model.

```sh
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/timeline-torch:$PWD/analysis:$PWD/sim"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
g++ -O3 -std=c++17 analysis/tline_dense.cc -o raw/brain/timeline/dense
python -B analysis/tline_dense.py
```
