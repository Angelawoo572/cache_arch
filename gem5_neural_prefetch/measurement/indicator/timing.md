# How much time is left before the next gap?

[Timing results](timing.csv) · [Per-window results](timing_windows.csv) · [Forecast code](../../analysis/indicator_timing.py) · [M11 costs](../triggers/methods.md)

**Timing helps rank opportunities. The first gap is often the wrong target for deciding whether to run A or B.** Across 480,000 sampled events in the eight later windows, 150,930 had a future Fast gap at the selected consumer PC. Of the 50,697 that had time to serve that gap, 41,103 (81.1%) had no timely address from the compact routes. In the other direction, 7,002 of the 16,596 events with a timely action in this cohort (42.2%) failed the first-gap timing screen. This mismatch persists even using the recorded issue and service times.

| Tap | Queries with a gap | Median lead, cycles | Median service, cycles | Passed timing | Passed with no action | Failed with an action |
|---|---:|---:|---:|---:|---:|---:|
| Consumer commit | 79,390 | 89 | 204 | 29,162 | 22,907 | 3,885 |
| Producer return | 67,227 | 23 | 80 | 19,673 | 16,537 | 2,255 |
| Typed fill | 4,313 | 141 | 57 | 1,862 | 1,659 | 862 |

The median return-to-issue interval is already one cycle shorter than the 24-cycle path to handoff, before service. A producer return can still help a later load. At fills the median lead exceeds median service, yet only 43.2% clear their paired deadline. Separate medians hide how the two times vary together.

## Which signals help?

Errors are mean absolute errors in cycles. Average precision (AP) ranks whether the first gap has sufficient time. The positive rate in this cohort is 33.6%.

| Probe | Lead error | Service error | Margin error | Later phase AP | Held-out algorithm AP |
|---|---:|---:|---:|---:|---:|
| Tap median | 177.3 | 154.6 | 241.8 | 0.355 | 0.400 |
| Tap latest | 177.3 | 165.9 | 283.8 | 0.377 | 0.314 |
| Clock | 155.4 | 139.3 | 230.9 | 0.565 | 0.501 |
| Without clock | 156.5 | 144.3 | 237.2 | 0.536 | — |
| Without PC | 152.0 | 143.4 | 232.6 | 0.562 | — |
| All | 151.7 | 143.1 | 233.9 | 0.574 | 0.508 |
| Fixed service | 151.7 | 152.5 | 215.6 | 0.575 | 0.558 |
| Direct | — | — | — | 0.609 | 0.444 |

The three error columns use the later-phase split. Removing the clocks lowers AP by 0.039, versus 0.012 for removing explicit PC tags. The clock inputs alone produce the smallest service error. Improving service error over a fixed 128 cycles barely changes the pooled ranking and increases margin error. A zero cutoff on the full regressed margin retrieves just 8,776 of 50,697 timing positives (17.3%). A direct deadline classifier outperforms the full regressed margin in each later window, but pooled AP drops to 0.444 when transferring to unseen algorithms. Transfer scores combine separately fitted folds, so calibration differences across folds can also affect their pooled order.

The evidence supports testing time history inside the indicator. A hard first-gap cutoff would discard useful later actions even with perfect timing. An exact latency predictor would need to justify its area and delay through additional timely addresses. These regression trees are offline diagnostics and carry no hardware or IPC claim.

## What the timing label means

A query names a consumer PC visible now. At commit it is the current PC. At producer return and at a typed fill it is the first linked consumer in the published detector's slot order. For each query, [the offline label pass](../../analysis/indicator_anchors.cc) finds the first **strictly later issue** of a Fast gap at that PC within 1,024 cycles. Other PCs and later gaps can still be valuable. The first gap may be impossible to address from the query.

We sampled 60,000 eligible events without replacement per window before inspecting labels (seed 811). An event needs a known stream and a complete horizon inside its measured window. An untyped conventional fill has no associated stream, so it cannot enter this comparison. `queries` counts eligible samples and `gaps` counts queries followed by such an issue. We condition timing errors and rankings on those positive queries only. Several queries can point to one demand. These are event-level diagnostics, with no address or issue-queue credit.

The two regression targets are lead from the tap to issue, and observed demand service from issue to data return. The signed margin is lead minus service minus the other M11 costs. The remaining costs are 23 cycles at commit, 24 at return and 34 at fill. These include a 16-cycle decision and a three-cycle translation. A nonnegative margin passes the timing screen. We round lead and service up separately to cycles. The column `borderline` counts observations within one cycle of the threshold. The recorded demand's service provides a proxy for a hypothetical request. Only completed historical service times are visible to a predictor.

## Diagnostic controls

Each probe fits the eight earlier phases and scores the eight later ones. For algorithm transfer, each test algorithm and all its graphs are absent from fitting. Sample sizes are identical across predictors. The pooled metrics weight sampled events equally. They need not match pooled load counts.

- **Tap median** uses training medians separately for commit, return and fill. **Tap latest** substitutes the latest resolved gap's service at the consumer PC, retaining the training median on a cold lookup.
- **Clock** uses the tap, ages since the previous consumer commit and gap, smoothed and latest intervals and service times, latest gap service, current visible service and the service-to-interval ratio. **Without clock** removes those nine timing inputs. **Without PC** removes both explicit PC tags, retaining tagged historical state.
- **All** uses all 32 inputs from the 32-entry state. **Fixed service** retains its lead estimate but substitutes 128 cycles for service. Two independent histogram gradient boosting regressors estimate lead and service using absolute error. The number of rounds is 24, with up to seven leaves, 128 bins and a learning rate of 0.12.
- **Direct** fits a single binary classifier of nonnegative margin with all features and the same tree limits. The column `direct_ap` repeats that one control across regressors. `slack_ap` ranks by predicted lead minus predicted service and the tap's other costs. Both measure average precision within the same positive-gap cohort. A constant score has average precision equal to class prevalence.

`feasible_no_action` counts queries whose first gap clears the timing screen but for which no compact-path fragment passes the separately measured service screen. `infeasible_with_action` counts the converse. An actionable fragment can correspond to a different later issue or another linked consumer. A timing-only gate can therefore make mistakes even with perfect delay estimates.

To reproduce inside the Sacramento study directory, after generating dense anchors, labels and 32-entry features, run `python analysis/indicator_timing.py --jobs 3 --queries 60000` in the same environment as the other M12 probes. The source, [synthetic checks](../../analysis/test_indicator_timing.py) and exported tables preserve the decision rules and denominators.
