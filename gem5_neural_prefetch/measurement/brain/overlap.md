# Where do the two supplements to Fast help each other?

D32 leaves **2,628,646** of the original L2 misses late or still missing across the eight later windows. Of these, 951,994 merge with an in-flight prefetch and 1,676,652 miss again. Without PageRank, 734,983 remain. The paired analysis asks which of those exact load instances become timely with the joint neural system, and which residuals of the neural system are timely with D32.

## Reading the results

Start with `overlap_summary.csv` and select `scope=all` or `scope=no_pr`. Within each seed we pool the transition counts across the selected windows before computing fractions. The table reports means across seeds. Columns ending in `_sd` give sample standard deviations. A zero denominator leaves the corresponding rate blank.

| Question | Numerator | Denominator |
| --- | --- | --- |
| Where does joint recover a D32 gap? | `joint_rescues` | `d32_residual` |
| Where does D32 recover a joint gap? | `d32_rescues` | `joint_residual` |
| Which repeat misses of joint are timely with D32? | `d32_from_miss` | `joint_miss` |
| How much of the cohort is timely in at least one run? | `union_timely` | `loads` |

The fractions are `joint_rescue_share`, `d32_rescue_share`, `d32_miss_share` and `union_share`, respectively. Each rescue splits into `from_late` and `from_miss`. An ordinary hit or other unclassified outcome stays outside the residual denominator. A load can therefore count as `joint_only` without being a rescue, for instance when D32 records an ordinary hit. The `both_residual` field counts loads late or missing under both systems.

Three cohorts answer different questions. **Original** fixes the population to the 7,895,041 committed loads that missed L2 with prefetching disabled. **Fast residual** restricts this set to loads late or missing in the instrumented Fast run. This isolates gaps left by Stride and SPP. **All loads** also includes the accesses that originally hit. The cohort values in the CSV files are `original`, `fast_residual` and `all_loads`.

`overlap.csv` preserves counts for every window and seed. `overlap_pc.csv` lists the union of the ten largest PCs by rescues in either direction and by residuals common to both runs. Ranking uses mean counts across seeds in the original cohort, with ties broken by increasing PC.

**The two runs share Stride and SPP but issue different requests.** The union counts each load once if either system delivered a timely prefetch. It gives the empirical opportunity for a perfect per-load choice between these recorded outcomes. Running both supplements together could change contention, pollution and even the feedback history. The union cannot predict combined IPC or identify which engine supplied an individual hit.

## Pairing and reproduction

[`brain_overlap.py`](../../analysis/brain_overlap.py) reconstructs each archived D32 outcome using the inclusive M9 scorer. [The audit](overlap_audit.csv) checks the 5M warmup and 20M measurement, exact cycle count and IPC against [the new D32 controls](control.csv), the packed trace SHA-256, committed address hash, load count and all four outcome totals. For every ordinal, the late-or-missing label inside the original cohort must reproduce bit 4 of the M11 flags. Bit 5 defines the original cohort. Live Fast and joint logs must agree on every PC and virtual byte address with the packed trace. These checks precede any credit assignment.

All eight archived D32 simulations matched the new controls exactly in cycles and IPC. The bit-4 check found zero discrepancies across 49,991,121 committed loads. Pairing the reconstructed D32 labels with archived Fast also reproduced the M9 gains, losses, rescues and persistent residual counts in all eight windows.

Run on Sacramento from the study root with the project environment active. The serial preparation step only needs to run once. The final command reads the combined `full.csv` after the logged trials finish.

```sh
nice -n 12 python3 -B analysis/brain_overlap.py --self-test
nice -n 12 python3 -B analysis/brain_overlap.py --prepare
nice -n 12 python3 -B analysis/brain_overlap.py
```
