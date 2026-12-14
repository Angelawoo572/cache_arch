# Does the TCN use the order of past commits?

[Window and seed scores](order.csv) · [Per-fit hardware estimates](order_cost.csv) · [Refit driver](../../analysis/neural_order.py) · [Permutation](../../analysis/neural_train.py) · [Streaming cost assumptions](stream_cost.md)

**Eight steps show a small gain from order. Sixteen do not.** At eight steps the ordered TCN gains 0.00312 utility AP over the shuffled model. Four of five paired seeds and five of eight windows improve. At 16 steps the ordered model loses 0.00547 utility AP. The matched tree has higher mean utility and gap AP at all three lengths.

## What stays matched

We reuse the original four-step fits. For eight and 16 steps we retrain the tree, scalar MLP, ordered TCN and shuffled TCN on the same 359,989 early prefix events, with five seeds per model. Each later evaluation uses the same 960,000 positions across eight windows. A second evaluation keeps the 638,197 commits where the current access has no Fast gap. This asks whether a predictor can see trouble before an observed failure.

The temporal models have two channels per layer and two taps. The MLP and temporal models use eight hidden units, INT8 weights, learning rate 0.006 and ten epochs. The two outputs target action credit and future gap risk. The tree permits ten levels. These settings come from the [early selection](winners.json). No longer model gets a new hyperparameter search on the later windows.

The shuffled model trains and tests with the same rule. For each event, permute **whole valid steps** in the last H positions using an event-indexed Fisher–Yates shuffle. Keep left padding in place. This preserves each step's fields, the set of observations, the scalar inputs and the labels. The scalar inputs still contain recency information. The comparison asks how much extra information is in the explicit ordering.

H = 4, 8 and 16 correspond to two, three and four layers. The scalar inputs and temporal state become visible together after three, four and five cycles respectively. The scalar controls use the corresponding delay. Changing H also changes how many FIFO writes survive. The within-H comparison isolates order more directly than comparing scores across H.

## Later results

Average precision (AP) uses tied byte scores. Utility is the mean of the action head's AP under fixed 128-cycle service and recorded service. Gap AP uses the second head. Give each seed and window equal weight. The columns excluding PageRank average the other six windows. Healthy columns restrict each of the eight windows to the healthy commits defined above.

| H | Model | Fixed AP | Recorded AP | Utility | Gap AP | Utility excl. PR | Gap excl. PR | Healthy utility | Healthy gap |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | Tree | 0.30241 | 0.26875 | 0.28558 | 0.79433 | 0.28671 | 0.72715 | 0.20783 | 0.74449 |
| 4 | MLP | 0.27837 | 0.25042 | 0.26440 | 0.76324 | 0.26565 | 0.68633 | 0.18187 | 0.72336 |
| 4 | TCN | 0.28801 | 0.25953 | 0.27377 | 0.77268 | 0.27731 | 0.69886 | 0.19206 | 0.70720 |
| 4 | Shuffled | 0.29053 | 0.26214 | 0.27633 | 0.78197 | 0.28008 | 0.71122 | 0.19142 | 0.72353 |
| 8 | Tree | 0.30906 | 0.27544 | 0.29225 | 0.79135 | 0.29389 | 0.72322 | 0.21269 | 0.74323 |
| 8 | MLP | 0.27524 | 0.24569 | 0.26047 | 0.76463 | 0.26870 | 0.68809 | 0.18293 | 0.70224 |
| 8 | TCN | 0.29261 | 0.26378 | 0.27820 | 0.76930 | 0.28650 | 0.69453 | 0.19556 | 0.70468 |
| 8 | Shuffled | 0.28952 | 0.26063 | 0.27507 | 0.76210 | 0.28123 | 0.68487 | 0.19238 | 0.70841 |
| 16 | Tree | 0.30038 | 0.26711 | 0.28375 | 0.79261 | 0.28237 | 0.72490 | 0.19712 | 0.74669 |
| 16 | MLP | 0.28288 | 0.25507 | 0.26897 | 0.76978 | 0.26903 | 0.69495 | 0.18761 | 0.70976 |
| 16 | TCN | 0.27645 | 0.24841 | 0.26243 | 0.73699 | 0.26178 | 0.65145 | 0.18470 | 0.70201 |
| 16 | Shuffled | 0.28159 | 0.25421 | 0.26790 | 0.77240 | 0.26599 | 0.69852 | 0.18122 | 0.70769 |

The four-step TCN beats the MLP by 0.00938 utility AP. Shuffling the sequence also beats the MLP. Additional historical observations can help without a reliable gain from preserving their order. On healthy commits, ordered utility is slightly above shuffled utility at all three lengths, while gap AP is consistently lower.

## Where does ordering matter?

Each cell subtracts the shuffled model from the ordered TCN, averaged across the five matched seeds. Differences use unrounded scores.

| Later window | H4 utility | H4 gap | H8 utility | H8 gap | H16 utility | H16 gap |
|---|---:|---:|---:|---:|---:|---:|
| BC kron20 | -0.00001 | +0.00184 | +0.00301 | -0.00205 | -0.00482 | +0.00184 |
| BFS kron20 | +0.01215 | -0.00733 | +0.00844 | -0.01247 | -0.01154 | -0.02326 |
| BFS urand20 | -0.03051 | +0.01708 | +0.01308 | +0.10673 | +0.00887 | -0.27058 |
| CC kron20 | -0.00157 | -0.04880 | -0.00572 | -0.01403 | -0.00689 | +0.01811 |
| CC urand20 | -0.00205 | -0.03514 | +0.00570 | -0.01976 | -0.00059 | -0.00826 |
| PR kron20 | -0.00805 | -0.00011 | -0.00393 | -0.00022 | -0.02373 | -0.00049 |
| PR urand20 | +0.00416 | -0.00006 | -0.00268 | -0.00021 | +0.00524 | -0.00035 |
| SSSP kron20 | +0.00539 | -0.00182 | +0.00709 | -0.00044 | -0.01030 | -0.00026 |

BFS on urand20 accounts for the entire positive eight-step gap difference. Its +0.10673 is the only positive value in that column. Excluding that window changes the eight-step gap difference from +0.00719 to −0.00702. The same window accounts for most of the 16-step regression. Excluding it leaves −0.00181, compared with −0.03541 over all eight windows. This is a sensitivity check. The main result retains every window.

The five seed-level differences in eight-step utility range from −0.00704 to +0.00835. At 16 steps, only one seed improves utility and none improves gap AP. One seed ties on both metrics. Every seed uses the same test data, so this spread measures sensitivity to training randomness.

## Hardware implications

The table uses first-layer lookup where applicable, 32 query lanes and a separate update pipeline. The rightmost column reserves update multipliers from a **combined** 32-lane budget. II is the number of cycles between accepted queries. A trigger reads the cached output of an ordered TCN. The shuffled control has to recompute the temporal layers using the event's permutation. It assumes the permutation is supplied without cost.

| H | Model | Update cycles | Update MACs | Query MACs | Decision cycles | Query II | Indicator bits | II with 32 total lanes |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | Tree | 3 | 0 | 0 | 12 | 1 | 54,796 | 1 |
| 4 | MLP | 3 | 0 | 184 | 9 | 7 | 22,562 | 7 |
| 4 | TCN | 3 | 12 | 200 | 9 | 7 | 30,408 | 13 |
| 4 | Shuffled | 3 | 0 | 216 | 12 | 10 | 29,602 | 10 |
| 8 | Tree | 4 | 0 | 0 | 12 | 1 | 54,712 | 1 |
| 8 | MLP | 4 | 0 | 184 | 9 | 7 | 22,562 | 7 |
| 8 | TCN | 4 | 20 | 200 | 9 | 7 | 32,995 | 26 |
| 8 | Shuffled | 4 | 0 | 240 | 15 | 13 | 32,802 | 13 |
| 16 | Tree | 5 | 0 | 0 | 12 | 1 | 54,040 | 1 |
| 16 | MLP | 5 | 0 | 184 | 9 | 7 | 22,562 | 7 |
| 16 | TCN | 5 | 28 | 200 | 9 | 7 | 37,632 | 52 |
| 16 | Shuffled | 5 | 0 | 288 | 21 | 19 | 39,066 | 19 |

The ordered TCN keeps its 200-MAC query at every length. Moving from four to 16 steps raises work per published update from 12 to 28 MACs and adds 7,224 indicator bits. Under the combined multiplier cap, II increases from 13 to 52 cycles. The observed early mean spacing is 7.25 cycles per eligible trigger. The longer histories make this throughput problem worse.

These are sampled prediction results with estimated hardware costs. The additional [eight-step](h8_windows.csv) and [sixteen-step](h16_windows.csv) replays measure scheduled coverage at matched timing. See the [discussion](README.md) for results.

## Reproduce on Sacramento

After the four-step fits and streaming costs are available, run the following commands in the study directory.

```sh
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 15 python analysis/neural_order.py --jobs 6
```

In both CSVs, `span` identifies the matched experiment. A scalar model has `history = 0` even when paired with a 16-step TCN.
