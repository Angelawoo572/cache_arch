# How much history affects A's decisions?

**The long reuse in these development tails comes primarily from retrieved addresses.** With the MLP scorer, suppressing proposals from old associations loses 3,061.2 of 3,525.0 timely targets. The walk alone accounts for 2,968.8 of that loss. Recent neural state also matters for some frozen scorers, especially cross attention. The evidence for useful neural state older than 64 hits is weak.

## Change only the neural state

Each row averages five paired fits on 5,512 table hits across five chronological development tails. These tails were held out of gradient training and used for calibration. Counts are offline estimates of distinct residual loads reachable in time. IPC and contention require live gem5 runs.

| Encoder | Full, mean ± sample SD | Current only, Δ | Last 4, Δ | Last 16, Δ | Last 64, Δ ± SD | Same ordered decisions with current only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Self | 3,469.2 ± 66.2 | +49.8 | 0 | 0 | 0 ± 0 | 5,291.0 |
| Two heads | 3,262.4 ± 37.8 | +12.6 | +10.0 | 0 | 0 ± 0 | 5,197.4 |
| Cross | 3,001.4 ± 9.7 | −1,457.2 | −1.0 | 0 | 0 ± 0 | 4,621.8 |
| GRU | 3,288.6 ± 235.5 | +240.4 | −11.6 | −10.0 | −8.4 ± 38.4 | 4,260.2 |
| LSTM | 3,243.0 ± 101.8 | −258.0 | +38.2 | +41.2 | +16.0 ± 34.7 | 4,357.0 |
| TCN | 3,499.4 ± 24.6 | −96.8 | 0 | 0 | 0 ± 0 | 4,987.0 |
| TGNN | 3,290.2 ± 116.6 | −375.8 | −64.6 | −0.4 | 0 ± 0 | 4,992.4 |
| MLP | 3,525.0 ± 14.9 | 0 | 0 | 0 | 0 ± 0 | 5,512.0 |

Every Δ subtracts the same fit's full result. Resetting GRU gains 240.4 targets but grants 1,902.6 more proposals and reduces the calibration objective by 11.40 percentage points. Cross attention sees an empty memory on every current-only read. With three prior hits plus the present one, the mean loss falls to 0.16 points. A reset tests reliance on state under fixed calibration. It does not establish what a retrained short model could achieve.

## Change only access to old addresses

The separate `drop_old` intervention keeps all features, updates and scores intact and suppresses proposals after scoring when the association age exceeds 65,536 retired loads. Age starts when a completed successor sequence is offered for insertion. All 786 walk hits have age 98,292.

| Input | Old / all hits | MLP full | MLP after suppression |
| --- | ---: | ---: | ---: |
| walk_train | 786 / 786 | 2,968.8 | 0 |
| bucket_train | 32 / 705 | 554.6 | 463.6 |
| branch_train | 60 / 1,049 | 1.6 | 0.2 |
| key_train4 | 0 / 1,429 | 0 | 0 |
| key_train2 | 1 / 1,543 | 0 | 0 |

## Replay protocol

The [integer replay](../../../analysis/tline_horizon.cc) starts each tail from zero. For each truncated score it resets and replays the last N hits including the current one. Recorded source features, links and candidates stay fixed. [Scoring](../../../analysis/tline_horizon.py) verifies each frozen model's hash, degree, threshold and timing against [selection](selected.csv) and [plans](plans.csv). All 40 full runs reproduce their original proposal, target and objective totals.

[Detailed results](horizons.csv) count equal ordered grants per event, including two empty decisions, and equal four-logit vectors separately. A timely target needs lead ≥ service + 4 + model cycles + zero-based rank. Gained and lost IDs are deduplicated within input. The objective is twice the unique timely count divided by proposals plus the reference count. The reference uses service + 21 cycles for every model, so it need not bound a faster model. Pooled rows sum counts within each seed before computing differences and sample standard deviations.

```sh
source sim/env.sh
export PYTHONPATH="$PWD/analysis:$PWD/sim"
g++ -std=c++17 -O3 analysis/tline_horizon.cc -o raw/brain/timeline/horizon
python -B analysis/tline_horizon.py
```
