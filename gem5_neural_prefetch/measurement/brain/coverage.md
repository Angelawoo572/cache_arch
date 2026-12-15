# Which committed loads gained or lost a timely prefetch?

**The primary comparison uses a new, instrumented Fast run of the same window.** Fast and every evaluated arm share the same outcome detector. The archived M9 Fast capture is an independent audit of this detector.

The unit is one committed load. The log records its instruction PC, virtual byte address and one outcome byte. A split load is one observation. A late prefetch fill takes priority, followed by a repeated lower-level demand miss, a marked L1 or L2 first use, and finally all other outcomes. A cache hit by itself supplies no evidence of a timely first use.

[`brain_outcomes.hh`](../../sim/np_ext/brain_outcomes.hh) collects these facts for the live arm. The measurement stream has no connection to prediction. [`brain_coverage.py`](../../analysis/brain_coverage.py) reconstructs the archived Fast reference with the original inclusive M9 scorer and checks the counts against [the archived rows](../traversal/results/windows.csv). The script verifies the source stream SHA-256, address hash and total load count before caching one reference byte per load. For every evaluated arm, each ordinal must have the very same PC and virtual address as the archived stream. An incomplete or divergent stream fails the comparison.

## Reading the tables

- `coverage.csv` contains one row per window, arm and seed. The `reference` column is `live_fast` for all measured alternatives and `archived_fast` for the Fast audit row. The unprefixed outcome columns refer to the fixed cohort that missed L2 with prefetching disabled. Bit 5 in [the packed load stream](../../analysis/trigger_extract.py) identifies this cohort. The `all_` columns use all committed loads, including hits. Both cohorts use the same paired Fast comparison.
- `coverage_audit.csv` repeats only the Fast rows. For each window, `all_changed` is the count of all load outcomes that differ between the newly instrumented Fast and the archive. `changed` limits the comparison to the original miss cohort.
- `coverage_transitions.csv` shows every Fast-to-observed transition by cohort. The `changed` field in the window and PC reports counts all off-diagonal transitions, including changes between late and miss that leave net timely coverage unchanged.
- `coverage_pc.csv` contains the union of the ten leading PCs by gains, losses and remaining residuals in each cohort per run. Ties follow increasing PC. Rank columns identify the lists. This table can omit the long tail, so use the window table for totals.

A **gain** occurs when Fast has any non-timely outcome and the evaluated arm has a timely use. A **loss** reverses that transition. Net equals gains minus losses, which is also the change in the timely count. Residuals comprise late merges and repeat misses. The columns `gained_from_residual` and `gained_from_other` separate recoveries from the two possible sources. Residual coverage divides only the first of these by the original Fast residual count. `residual_persistent` and `residual_new` partition the remaining residuals. If the denominator is zero the fraction is blank.

A gain measures the change to the entire prefetching system. The new path can also change which Stride and SPP requests succeed. Neither the source identity of a particular gain nor its IPC impact follows from the transition alone.

## Reproduction on Sacramento

Use the project environment and run from the study root. The first command can run before simulation. The last command reads `measurement/brain/full.csv` after the measured runs finish, requires one logged Fast run per included window, groups runs by window and writes the report tables at each window boundary.

```sh
nice -n 12 python3 -B analysis/brain_coverage.py --prepare
nice -n 12 python3 -B analysis/test_brain_coverage.py
nice -n 12 python3 -B analysis/brain_coverage.py
```

The tests exercise all transitions against the original scorer, then compare identical live runs that both disagree with the archive. This checks that the primary result stays paired with the live reference. Mismatched PCs, virtual addresses, lengths, cohort bits, missing Fast runs and invalid classes are rejected.
