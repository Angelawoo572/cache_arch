# Far checkpoints and parallel walks for path C

[Results](README.md) · [By path](paths.csv) · [By input](inputs.csv) · [By group](groups.csv) · [Every run](runs.csv) · [Byte ledger](hardware.csv)

**Status.** [`runs.csv`](runs.csv) holds 411 gem5 runs of the simulator image `far8.opt`, built from the code of this commit and made on Tacoma on 19 December 2026. The result tables use the 385 runs on evaluation inputs. Since this stage the selected plan is the arm `far8_512_640_32_31_1_nt`: the plan of the [timeline stage](../timeline/priority_plans.csv) with `farPath 512 640 32 31 8` added and `timelineA` and `walkPriority` removed.

## One plan word

```
farPath <rows> <first> <gap> <walk> <lines>
```

The word follows `memoField` and needs the relay. The main arm is `farPath 512 640 32 31 8`: 512 rows, the first remembered line 640 visits ahead, 32 visits between remembered lines, a walk of 31 hops from each line, and eight lines per row. A tile is `lines × gap` visits, here 256. A new checkpoint starts one tile after the last one. An existing checkpoint is recorded again on every pass.

[`far_live.py`](../../../sim/far_live.py) builds each arm from the [selected plan](../timeline/priority_plans.csv) of one fit.

| Arm | Change to the selected plan |
|---|---|
| `base` | None. Must repeat the committed cycles. |
| `far8_<rows>_<first>_<gap>_<walk>_<d>` | Adds `farPath` with eight lines per row. `d` is the relay's depth on a demand miss, 1 as selected or 0. |
| `far_<rows>_<first>_<gap>_<walk>_<d>` | The same with four lines per row. |
| suffix `_nt` | Also removes `timelineA` and `walkPriority`. |

## What changed in the source

| File | Change |
|---|---|
| [`checkpoint.hh`](../../../analysis/checkpoint.hh) | New. The checkpoint table, the four rows being recorded and the geometry. |
| [`relay.hh`](../../../analysis/relay.hh) | 32 watches instead of 8, the upper 24 for far walks only. A far watch waits 8,192 cycles instead of 1,024. One watch per line. |
| [`chase_path.hh`](../../../sim/np_ext/chase_path.hh) | A checkpoint hit issues its lines. A returned line continues its walk. A walk passes a line that is cached or on its way. |
| [`m9_engine.hh`](../../../sim/np_ext/m9_engine.hh) | Tells the path when a request with a walk was not sent, and reads one field of a cached line for a walk through the existing field port. |
| [`np_m9.cc`](../../../sim/np_ext/np_m9.cc) | Exports six counters of unsent requests. |

The engine calls back only when a plan has `farPath`. The extra watches and the longer wait apply to far walks only.

## Is a plan without the word unchanged?

1. **Event replay on the host.** `SPLIT_BASE=fb1f349 python -B -m unittest sim/tests/test_split.py` builds the replay driver of the [split stage](../split/methods.md) against this code and against the split commit. All 24 cases issue the same requests at the same cycles.
2. **The selected plan on the new image.** `far_live.py check` runs `base` on seven inputs at fit 811. All seven repeat the committed cycles.
3. **A plan with the word, where no checkpoint is hit.** On 30 evaluation inputs the main arm hit no checkpoint, and all 150 runs have the committed cycle counts. The same holds for four development inputs.

## How was the geometry chosen?

Development used `walk_train`, a list of 49,152 nodes, at fit 811. It went through eight simulator images, `far.opt` to `far8.opt`. [`runs.csv`](runs.csv) names the image of each row in the column `gem5`. The tables and this page use rows of `far8.opt` only.

| `walk_train`, fit 811, final image | Cycles |
|---|---:|
| Selected plan | 134,748,980 |
| 256 rows, first line at 448 | 13,932,025 |
| 256 rows, first line at 640 | 11,398,022 |
| 256 rows, first line at 768 | 11,860,467 |
| 512 rows, first line at 640 | 11,055,668 |
| 256 rows, first at 640, relay not armed on demand misses | 11,346,757 |
| 256 rows, first at 640, without the timeline | 11,458,596 |

* **Lines, gap and lead** were chosen on this input. Eight lines 32 visits apart were chosen over four lines 64 apart on an earlier image. The [results page](README.md) repeats that comparison on the evaluation lists with the final image. 640 was the best lead tried with the final image.
* **Rows** were set to 512 so that the table reaches 131,072 nodes, the largest repeated list of the evaluation set. This uses the sizes of the evaluation inputs. It does not use their results.
* **Two evaluation lists were seen early.** `walk64` and `walk128` were run at fit 811 with the first three images, six rows in all. Every later decision used `walk_train`.

The other four development inputs hit no checkpoint. With the main arm `bucket_train`, `branch_train`, `key_train4` and `key_train2` repeat the cycles of the selected plan. Without the timeline they lose 1.39%, 0.01%, 0.70% and 1.16%.

## Evaluation

| Runs | Inputs | Fits | Arms |
|---:|---|---|---|
| 175 | 35 evaluation inputs | Five | Main arm |
| 175 | 35 evaluation inputs | Five | Main arm without the timeline |
| 35 | Seven list inputs | 811 | 256 rows, 1,024 rows, four lines, first line at 448, relay not armed on demand misses |

The reference arms are the committed runs of the [split stage](../split/live.csv): `both` is the committed system and `tree` is the same system without C. They were made with `split.opt`. Check 2 ties the two images together.

## Reading the tables

* [`runs.csv`](runs.csv) has one row per gem5 run with its counters. `gem5` is the simulator image.
* [`inputs.csv`](inputs.csv) and [`groups.csv`](groups.csv) come from [`far_results.py`](../../../analysis/far_results.py). An IPC effect takes the geometric mean over inputs within a fit, then over fits. Counts are means per fit. `in_service_l2_max` is the maximum.
* [`paths.csv`](paths.csv) splits the IPC of the selected plan into three steps: B added to Fast, A added to Fast and B, and C added to all three. The first two steps use the arms `neither` and `tree` of the split stage, which have no C.
* A group row needs all 35 inputs on the same fits. The sensitivity arms have input rows only.
* `ipc_vs_committed_pct` compares with `both` and `ipc_vs_a_only_pct` with `tree`.
* A column that starts with `committed_` is the value of the committed run.

## Storage

[`hardware.csv`](hardware.csv) counts bits as the [relay stage](../relay/methods.md) does and rounds each row up to bytes.

| Item | Bits | Bytes |
|---|---|---:|
| Checkpoint row | 48 address of the first load, 16 PC tag, 32 stamp, 4 count, 2 stability, 8 × 18 line offsets = 246 | 31 |
| Row being recorded | A row, 9 slot, 13 visits seen, 2 flags = 270 | 34 |
| Watch | As in the relay stage, plus one far bit | 23 |
| Recorder state | Three recent words, last line, field count, tile counter, one flag = 255 | 32 |
| Job records | Far bit and walk flag in 96 jobs, eight decisions and eight outputs = 224 | 28 |

The walk count of a hop fits the relay's existing depth field. Hash logic, the comparators of a row and the wiring of the field port are outside the count. Nothing was synthesized.

## Running on Tacoma

Use the checkout, checkpoints and reference manifests of the [split stage](../split/methods.md). The paths are relative to the study directory.

```sh
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/timeline-torch:$PWD/analysis:$PWD/sim"
export NP_LOG_ROB=1 NP_LOG_OUTCOMES=1 NP_HOLD_BUILD=1
export QUERY_CONTROL_BIN="$CACHE_ROOT/.runtime/brain/wide.opt"

SPLIT_BASE=fb1f349 python -B -m unittest sim/tests/test_split.py
bash sim/build_gem5.sh 6
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/far8.opt"
cp "$GEM5_ROOT/build/X86/gem5.opt" "$GEM5_BIN"

# Seven short inputs first. Stop if the selected plan differs.
python -B sim/far_live.py check --jobs 7
S=811,1627,3203,6419,12829
L=walk_small,walk64,walk_test,unseen_walk,walk128,list,cold_test
python -B sim/far_live.py run --inputs test --arms far8_512_640_32_31_1 --seeds $S --jobs 36
python -B sim/far_live.py run --inputs $L --jobs 36 \
    --arms far8_256_640_32_31_1,far8_1024_640_32_31_1,far_512_640_64_63_1,far8_512_640_32_31_0,far8_512_448_32_31_1
python -B sim/far_live.py run --inputs test --arms far8_512_640_32_31_1_nt --seeds $S --jobs 36
python -B analysis/far_results.py
```

Run one `far_live.py` at a time. Each one rewrites `runs.csv` when it ends.
