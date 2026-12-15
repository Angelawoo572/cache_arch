# How much does encoder timing cost?

All five networks use the same per-PC counters, reward rate, byte step and service time. The common bank has eight nonoverlapping four-line bins, 16 saved commits and decay setting 4. Each network outputs eight distance scores and one abstention score.

| Address policy after the frozen Indicator | Cycles / II | Proposals | Gained | Lost | Net ± seed SD | Net with free compute |
|---|---:|---:|---:|---:|---:|---:|
| Highest counter, threshold 0 | 2 / – | 996,999 | 38,865 | 129 | 38,736 | 38,916 |
| MLP, 8 hidden units | 10 / 7 | 913,637 | 35,270 | 8,404 | 26,866 ± 1,690 | 36,769 |
| MLP, 8 + 8 hidden units | 13 / 9 | 922,746 | 35,239 | 11,676 | 23,563 ± 2,011 | 37,030 |
| Same with a residual connection | 13 / 9 | 931,788 | 34,966 | 12,337 | 22,630 ± 2,458 | 36,843 |
| CNN, 3-bin filter, 2 channels, 8 hidden units | 19 / 15 | 892,005 | 34,270 | 23,240 | 11,030 ± 2,426 | 37,122 |
| TCN, 8 prior snapshots, 4 channels, 4 hidden units | 26 / 20 | 791,965 | 33,083 | 33,425 | −341 ± 8,338 | 35,627 |

Values are rounded totals over eight later windows, averaged over five seeds for each network. The rule is deterministic. Cycles and initiation interval (II) are modeled before queuing. The Indicator has priority on the shared MAC lanes. A late proposal can rebook. Net counts timely loads gained minus lost relative to the original fixed schedule.

**Calibration.** For each seed, the best distance score minus the abstention score was thresholded at the 90th, 75th or 63rd percentile on 65,536 early development snapshots. Ties pass. Each network selected the 75th percentile by mean net on the eight early suffixes under the scaled traffic cap. The rule selected zero among nine thresholds, so one row covers both rule controls. Actual proposals vary with state, recent-line suppression and compute availability. This comparison shares a budget and bank, with different traffic counts.

**Timing diagnostic.** The last column removes only A’s compute delay and throughput limit. All 208 window and policy pairs retain their cutoffs, Indicator, issuer and service deadlines. Changed handoffs can change future feedback and proposals. Network losses fall to 64–66 loads when compute is free. The large timed spread is largely a scheduling effect. The free-compute comparison gives no evidence of a net advantage over the counter rule at these operating points.

Run `python analysis/distance_match.py --jobs 8` followed by `python analysis/distance_match.py --ideal --jobs 8` after encoder export and the shared replay build. The two runs write [development selection](matched_choice.csv), [timed totals](matched_summary.csv), [diagnostic totals](matched_ideal_summary.csv) and per-window records. Development queue counters include warm-up.
