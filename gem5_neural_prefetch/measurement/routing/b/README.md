# Does B need Delta memory?

**Use cross-attention and the displacement vote for B.** Adding Delta reduced unique timely root targets on all five seeds. The largest effect came from changing which producer commits got through. Replacing the vote with a contextual transform also hurt when the admitted events were identical.

[Four-way comparison](summary.csv) · [Per-seed changes](seeds.csv) · [PC pairs and effect sizes](effects.csv) · [Per-window resource use](cost.csv) · [Reproduction](../../../analysis/delta_check.py)

## Separate address choice from compute cost

The [earlier study](../../plan/b/README.md) trained a cross-attention model and swept the update rate and support. This follow-up keeps those choices, including the support threshold of two. The consumer query attends to recent operands and learns from verified integer displacements. An accepted update always maintains a majority vote. A separate 4 × 4 matrix can instead predict a phase-dependent displacement. Removing that matrix leaves relation discovery and online vote updates intact.

We replay each model with both schedules. The frozen Indicator holds first priority on the 32 lanes in both cases. As each accepted update becomes visible, a shadow table sees exactly the same producer, operand, consumer, phase and displacement. It mirrors evictions and cannot change the schedule. Thus each pair of rows below differs only in the displacement read from the table.

| Charged discovery work | Displacement | Distinct gap consumers | Timely root fragments |
|---|---|---:|---:|
| Attention | Vote | 179,283 | 74,534 |
| Attention | Delta at no extra cost | 177,892 | 73,121 |
| Attention + Delta | Vote | 176,427 | 71,532 |
| Attention + Delta | Delta | 174,950 | 70,729 |

The first and fourth rows reproduce all stored producer decisions byte for byte. The two middle rows are counterfactual controls. The 160 schedule runs cover eight later windows, five seeds and two training sets. The second set refits all attention weights and thresholds with the tested algorithm omitted. Architecture and support settings are shared. The original Indicator's query reservations stay fixed throughout this diagnostic. This test does not model the new routing decision itself.

For **direct** prediction, test the current returned word plus displacement against the first matching consumer before the next producer within 16 commits and 1,024 cycles. A correct gap counts once per consumer ordinal even if multiple producers match. No timing requirement applies in that column.

For **root** prediction, use the [training prefix's distance](../../plan/logging_prefix.csv) of eight observed strides, reconstruct the returned word from the validated immutable graph image and apply the displacement. Match the first eligible demand fragment within 1,024 cycles. Require the discovery delay, the same 25-cycle logging allowance as [the original labels](../../../analysis/plan_targets.py) and the producer service estimate to fit before the service-adjusted deadline. Count each fragment once. This is a test of potential reach before issuer conflicts, routing, traffic caps and cache-state changes. It cannot measure whole-load gain or IPC.

## Why the two schedules differ

At fixed attention timing, Delta gains 468 distinct timely root targets and loses 1,881. At fixed Delta timing it gains 506 and loses 1,309. The transform alone hurts on both schedules. Looking across schedules, 2,781,599 producer ordinals have the same consumer tag in both. Attention produces another 355,878 opportunities, and the heavier schedule produces another 226,875. These sets differ because discovery contends with frozen queries and earlier discovery work. A matching ordinal and consumer tag do not guarantee identical stride histories.

To separate the effects, change the transform first and then the schedule. Repeat in the opposite order and average both decompositions within each seed. This splits the interaction evenly. Each row below counts distinct targets within its own scope.

| Later windows | Transform effect ± SD | Schedule effect ± SD | Total change ± SD |
|---|---:|---:|---:|
| Direct, all | −1,434 ± 30 | −2,899 ± 80 | −4,333 ± 102 |
| Timely roots, all | −1,108 ± 194 | −2,697 ± 2,042 | −3,805 ± 2,230 |
| Timely roots, matched | −787 ± 69 | +80 ± 240 | −707 ± 297 |
| Timely roots, omit algorithm | −865 ± 153 | −136 ± 420 | −1,001 ± 425 |

These are paired five-seed means and sample standard deviations. Delta lost between 435 and 6,237 timely root targets across the five full-training seeds. The schedule effect varies sharply by seed and becomes small in the omission test. The negative transform effect is more consistent.

The fixed vote falls by just 8 ± 51 fragments on the matching subset when charged Delta's schedule, compared with 3,002 ± 1,842 on all opportunities. Most of that schedule loss therefore comes from the changing set of opportunities. Subtracting the two rows directly would double-count targets reachable from both sets.

## Which relations change?

At the attention schedule, changing only the displacement rule changes the future target line on just 14 of 593,818 readable roots for the original BFS pair. It changes 97 of 668,415 for the original CC pair. The two nearby producers show much larger effects.

| Producer → consumer | Timely roots with vote | Timely roots with Delta and its cost | Transform change | Schedule change |
|---|---:|---:|---:|---:|
| BFS `0x4042b4 → 0x4042be` | 31,355 | 30,919 | +0.5 | −436.1 |
| BFS `0x4042b0 → 0x4042be` | 28,653 | 23,949 | −1,255.6 | −3,448.4 |
| CC `0x4047ac → 0x4047cb` | 23,573 | 23,302 | −2.5 | −268.3 |
| CC `0x4047a8 → 0x4047cb` | 21,270 | 20,474 | −865.0 | +69.6 |

The vote already describes the two original pointer loads. On the nearby CC pair, switching to Delta at fixed attention timing improves current exact address matches from 5,549 to 9,422 but drops distinct timely root targets from 21,270 to 20,311. Matching the current operand more often does not establish a better future displacement.

These PC pairs are retrospective breakdowns. The predictor receives no program-specific allowlist. A demand can be reached from multiple rows, so use the pooled row for totals. The [raw pair counts](breakdown.csv) also report transforms and cache-line changes by trigger before deduplication.

Across the two schedules the average work rises from 644.81 to 764.92 million MAC-equivalents, and occupied cycles rise from 22.00 to 29.87 million. Dropped queries rise from 1.10 to 1.15 million and dropped producer jobs from 4.33 to 4.53 million. These are analytical resource counts. The Delta update itself uses signed additions and shifts, charged against the same lanes. Removing its 16 matrices saves 512 bytes before other fields or control logic.

## Reproduction

Run from the study root on Sacramento with the original [shared-priority discovery streams](../../../analysis/plan_shared.py), frozen queries and immutable graph inputs in place. The first command after the environment setup adds only the missing early geometric control and later attention-only program exclusions. It leaves existing streams in place. The second regenerates the four-way comparisons without writing extra trace streams.

~~~sh
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nice -n 15 python analysis/delta_check_streams.py
nice -n 15 python analysis/delta_check.py
nice -n 15 python -m unittest discover -s analysis -p 'test_delta_check*.py'
c++ -std=c++17 -O2 -Wall -Wextra -Werror analysis/test_delta_check.cc -o raw/plan/test_delta_check
raw/plan/test_delta_check
~~~

The four rows of the comparison table correspond to bits 0–3 of [the pooled mask counts](mask.csv) and [the PC-pair masks](root_pair.csv). In those files, shared = 1 restricts the count to common ordinals and consumer tags, while shared = 0 uses the full stream. In [the offer counts](pair.csv), shared = 0 refers to the complementary unmatched offers.
