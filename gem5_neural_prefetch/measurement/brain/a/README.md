# How many lines should A propose?

**The best early choice allows four lines.** On the eight later records it recovered 64,364 timely loads and lost 519 relative to the previous preset. The mean net was **+63,846 ± 1,240** across five seeds. Limiting the same model to its first line brought that down to +32,381. It took 727,023 additional proposals to recover those 31,465 additional loads.

The effect is concentrated in BFS Urand, which contributes +46,008. Without PageRank the total is +56,897. The model meets the earlier targets for net and number of proposals. It matches or beats the old global offset list on **five of eight windows**, one short of the required six. The shortfalls are BC Kron, BFS Kron and SSSP Kron.

![Set size, ordering and the cost in line proposals](sets.png)

## What A learns

For each load PC, the tagged history keeps sixteen earlier anchor lines and their handoff times. A returned gap updates counts for older anchors that could have reached it in time. Eight byte counters decay by half every four observations. For the selected bank the bins cover lines +1 through +4, +5 through +8 and so on up to +32. The [shared state code](../../../analysis/distance_core.hh) normalizes them by the maximum count. It also supplies recent useful fraction, signed byte step and log service time.

A single five-tap convolution scans distance, with zeros outside the eight bins. The three context features add a common offset to every score. **Distance counts set the order. Context changes how many ranks clear the threshold.** Seed 811 learned taps `44 28 28 3 10`, from two bins behind the candidate to two ahead. A peak therefore raises the score two bins farther out even more than its own. Each qualifying bin offers the first legal line absent from the four recent lines. Replay updates this filter when the calendar accepts a reservation. Live inference updates it at actual handoff. Ties favor the nearer bin. An empty result releases the issue slots.

The [label builder](../../../analysis/lead_a_targets.cc) checks the exact executable line against the logged past policy. Credit requires that this line complete the last missing fragment after the earlier producer/fill paths, with enough time left under the reference six-cycle clock. Balancing the total credit for first and recurring gaps within the training fold was one of the two candidate targets. Each bin has an independent logistic loss. With reward *r*, logit *z* and training mean reward per bin *p*, its loss is *r* log(1 + exp(−*z*)) + *p* log(1 + exp(*z*)). Several bins can win at once. The bias folds into the calibrated cutoff. The [live head](../../../analysis/bitmap_a.hh) uses signed byte coefficients, integer accumulation and no exponential.

## How the decision was made

1. The [screen](screen.csv) trained 270 models on early prefixes. We crossed bin widths 2, 4 and 8, kernel sizes 1, 3 and 5, three input sets, two labels and five seeds. Inputs were counts alone, counts with useful fraction and step, or all three context inputs. The bank depth and decay come from the previous feedback study. The learning rate of 0.015 comes from the [previous spatial filter](../../routing/a/conv.csv). We tested epochs 3, 6 and 10, degrees 1, 2 and 4, and three threshold budgets on quantized scores. The full budget scales the earlier 1.5M proposal limit by the early admitted-commit count. Smaller budgets use half and three quarters of that rate.
2. For each degree, the highest mean sampled timely credit at full budget advanced to [dense calibration](calibration.csv) at all three cutoffs. The [replay](../../../analysis/bitmap_a_replay.cc) charges each model's compute delay and issues a ranked set through the original finite calendar. The first issued line owns the stamp's single reward bit. All lines participate in deduplication and deadline accounting. Several commits can target the same load in training. The dense ledger counts each complete load once.
3. Across 974,701 early suffix opportunities, the best one, two and four line configurations averaged +10,748, +18,968 and +21,769 net loads respectively. The [winner](selected.csv) uses all inputs, the balanced label and ten epochs. Its five images were frozen before later scoring. The [algorithm exclusions](omit.csv) repeat training and cutoff calibration without the target algorithm. They retain the shared architecture and upstream gate. Their +85,496 net required 1,947,377 proposals, beyond the budget.

## Is the network doing useful work?

| Later comparison | Net ± seed SD | Proposals | Windows ≥ global |
|---|---:|---:|---:|
| Fast count rule | 38,736 | 996,999 | 5 |
| Same rule at CNN timing | 31,781 | 996,874 | 5 |
| Four-line counts at matched early volume | 51,479 | 1,274,184 | 6 |
| Same four-line rule at CNN timing | 44,656 | 1,273,886 | 6 |
| Four-line counts at best feasible early net | 57,128 | 1,455,718 | 6 |
| One-line finalist | 31,354 ± 950 | 632,094 | 5 |
| Two-line finalist | 60,758 ± 142 | 1,607,444 | 6 |
| Four-line finalist | 63,846 ± 1,240 | 1,376,756 | 5 |
| Four-line model clamped to one | 32,381 ± 204 | 649,733 | 5 |
| CNN decides set size, counts order the bins | 61,919 ± 1,096 | 1,400,340 | 6 |

**Can a rule do this on its own?** A [second control](rule_calibration.csv) orders the four strongest normalized counts and suppresses bins below a shared threshold. We swept nine thresholds on early data after the CNN had been frozen. At 112/127 the rule proposed 291,719 lines on the early suffix, close to the CNN's 299,447. At 96/127 the rule had the highest early net under the same cap. On later windows the CNN added 6,718 ± 1,240 over this stronger rule with 78,962 fewer proposals. The rule passed the six-window test and the CNN missed it. Its native schedule charges two cycles for the first winner and one per additional rank. The matched schedule reserves the CNN's three issue cycles and nine-cycle delay.

The [paired difference](paired.csv) from learned ordering is +1,927 ± 148 loads with 23,584 fewer proposals. This is smaller than the effect of allowing extra lines. The count-order control asks the CNN for a size on its own evolving feedback state, then replaces the ranking. Subsequent deduplication and credit can diverge.

The [input and label checks](sensitivity_summary.csv) retrained one change at a time with the deployment schedule. Removing byte step **increased** net by 7,955 ± 1,299 at roughly the same traffic. Removing service changed net by +331 ± 745. Removing useful fraction added 1,163 ± 586 with 95,784 more proposals. Counts alone gained 11,006 but exceeded the proposal cap. Replacing the balanced label with plain timely credit lost 27,584 ± 1,289 and added 472,384 proposals. Both smaller learning rates changed the mean by under 60 loads. These are later diagnostics. The selected image stays fixed.

## Hardware and limits

The filter stores five spatial weights, three context weights and a 32-bit cutoff in 12 B. It issues nine independent dots in three rounds on four eight-wide groups, totaling 43 MACs. Three more cycles cover the first result and one extra pipelined reduction per additional rank gives nine cycles before issuer delay. The 32-entry distance table alone takes 7,860 B. The [whole-system accounting](../storage.md) treats previous addresses, feedback queues and shared resources separately.

These are fixed-trace opportunities relative to the earlier preset. The old gate, admitted commits, service times and producer/fill paths stay fixed. The live path observes its own misses and tagged timely uses, can sample passive anchors, applies a new Indicator and shares an issuer with Fast and B. Only a closed-loop comparison measures IPC. See the [system protocol](../protocol.md).

[Later rows](later.csv) · [Windows](windows.csv) · [Summary](summary.csv) · [Original criteria](criteria.csv) · [Earlier single-line controls](../../routing/a/README.md)

## Reproduce on Sacramento

Run from the study root with the previous address and feedback records present.

```sh
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 12 python3 -B analysis/bitmap_a_data.py
nice -n 12 python3 -B analysis/bitmap_a_fit.py --jobs 5
nice -n 12 python3 -B analysis/bitmap_a_select.py qualify --jobs 2
nice -n 12 python3 -B analysis/bitmap_a_select.py transfer --jobs 4
nice -n 12 python3 -B analysis/bitmap_a_select.py report --jobs 2
nice -n 12 python3 -B analysis/bitmap_a_checks.py --jobs 2
nice -n 12 python3 -B analysis/bitmap_a_rule.py
nice -n 12 python3 -B analysis/test_bitmap_a.py
nice -n 12 python3 -B analysis/bitmap_a_report.py
```
